"""Build a portable, checked archive of the paired servo adaptation experiment."""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from zipfile import ZIP_DEFLATED, ZipFile

from tools import archive_ascent as ar
from tools.archive_timing import validate_timing
from tools import export_adaptation as export

RUNS = export.RUNS
BASES = {"base_s1": "timed_s1", "base_s2": "timed_s2"}
MATRIX = "c69dbc89e659a9d832a3c3fa2212b1c3bd867c8961cd057e85a8a7f950dda49a"
README = """# G1 伺服扰动适应试验

解压后在本目录运行 python smoke.py --verify，按 SHA256SUMS 核验文件。
安装 NumPy 和 ONNX Runtime 后运行 python smoke.py，可比较四个模型的 CPU
样例动作。用 python smoke.py --model robust_s1 可只选一个模型。可追加
--input obs.npy 传入有限的 float32 [1,997] 观测。输出为 29 维原始动作。
该检查仅验证离线推理、元数据和文件完整性，不能证明闭环性能或实机可用性。

s1 和 s2 从上一轮 timed_s1 和 timed_s2 的权重出发，分别使用种子 6329 和
9721。每一对都训练 64 轮，128 个环境、每轮 24 步、两个 PPO epoch。两组均
使用 2 ms 时序和支撑奖励。control 使用标称伺服，robust 在训练时随机改变
间隙、摩擦和响应带宽。扰动范围是仿真假设，不能作为实物参数的测量值。

各 train 子目录包含训练配置、逐轮日志、时序分布 timing.json、伺服分布
servo.json 以及 trainer.pt。断点包含双网络、优化器、学习率、更新数及随机状态。
续训需本机匹配的训练仓库、环境、GPU、冻结底座和对应的初始感知 actor、critic。
按 training_scan.json 恢复配置和本机初始权重路径，选择新的输出目录，将
--resume 指向对应的 trainer.pt，--iters 设为大于 64 的累计目标。
仿真环境与采样历史将重置。

test 对应原 eval 目录。summary.json 保留六个策略各 48 场主评估和 4 场
单独统计的 wait 回放。base_s1、base_s2 是训练前的参照。矩阵、轨迹哈希和
分组配对结果可在 test 下查看。包中只提供四套新模型及对应元数据。场景、逐帧
轨迹、参考模型和导出记录中的盲控模型均留在原环境。external 表示外部依赖。
index.json 保留路径规范化前的训练配置和评估摘要哈希。
"""


def validate_servo(data, config):
  n = config["iters"] * config["rollout_steps"] * config["num_envs"]
  counts = data["counts"]
  mode = config["servo"]
  peaks = data["maxima"]
  values = [peaks[k] for k in ("play_rad", "friction_nm", "filtered_delta_nm")]
  hist = data["code_counts"]
  # Independent decoding of the 64 possible episode draws, eight per block.
  if len(hist) != 64 or any(type(v) is not int or v < 0 for v in hist):
    raise ValueError("Invalid servo code histogram")
  sampled = [sum(hist[:16]), sum(hist[16:24]), sum(hist[24:32]), sum(hist[32:40]), sum(hist[40:])]
  grid = dict(play_mrad=[1., 3.], friction_fraction=[.00125, .00375], tau_ms=[2., 6.])
  if (data["schema"] != 1 or data["mode"] != mode or mode not in ("nominal", "randomized")
      or data["profiles"] != ["nominal", "play", "friction", "bandwidth", "combined"]
      or counts != sampled or data["grid"] != grid or data["seed"] != config["seed"] + 971003
      or data["policy_samples"] != n or data["physics_ticks"] != 10*n or data["joint_ticks"] != 290*n
      or len(counts) != 5 or any(type(v) is not int or v < 0 for v in counts) or sum(counts) != n
      or any(not math.isfinite(v) or v < 0 for v in values)
      or values[0] > .003001 or values[1] > .00375*139 + 1e-5
      or (mode == "nominal" and (hist[0] != n or any(values)))
      or (mode == "randomized" and (not all(counts) or not all(values)))):
    raise ValueError("Invalid training servo report")


def copy_run(root, source, stage, name, model):
  run = root / "train" / name
  initial = export.origin(source, name)
  actor = export.verify(run, initial, name)
  dest = stage / "train" / name
  dest.mkdir(parents=True)
  for key in ("trainer.pt", "updates.jsonl", "timing.json", "servo.json"):
    shutil.copyfile(run / key, dest / key)
  config = json.loads((run / "training_scan.json").read_bytes())
  validate_timing(json.loads((dest / "timing.json").read_bytes()), config)
  validate_servo(json.loads((dest / "servo.json").read_bytes()), config)
  config["init_perceptive"] = "external/" + initial.name
  ar.dump(dest / "training_scan.json", config)
  folder = stage / "models" / name
  folder.mkdir(parents=True)
  for key in ("perceptive.onnx", "manifest.json"):
    shutil.copyfile(root / "models" / name / key, folder / key)
  digest, error = export.validate_export(folder, actor)
  meta = stage / "test" / name / "meta.txt"
  meta.parent.mkdir()
  shutil.copyfile(root / "eval" / name / "meta.txt", meta)
  if digest != model["sha256"] or model["meta_sha256"] != ar.sha(meta):
    raise ValueError(f"Evaluation used a different export or control metadata for {name}")
  return dict(onnx=model["path"], sha256=digest, trainer=f"train/{name}/trainer.pt",
              meta=f"test/{name}/meta.txt", actor_vs_ort_max_abs=error,
              source_config_sha256=ar.sha(run / "training_scan.json"))


def evaluation(root, source, stage):
  from tools import eval_adaptation as ev
  raw, test = root / "eval", stage / "test"
  test.mkdir()
  matrix = test / "matrix.json"
  shutil.copyfile(raw / "matrix.json", matrix)
  report = json.loads((raw / "summary.json").read_bytes())
  protocol = json.loads(matrix.read_bytes())["protocol"]
  cases = protocol["cases"]
  def portable(items):
    return [dict(c, flags=[x.replace("\\", "/") for x in c["flags"]]) for c in items]
  models, rows = report["models"], report["episodes"]
  if (not report["complete"] or not report["matrix_sha256"] == ar.sha(matrix) == MATRIX
      or portable(cases) != portable(ev.matrix())
      or protocol["primary"] != list(ev.MAIN) or protocol["supplementary"] != ["wait"]
      or any(protocol["hashes"][k] != v for k, v in ev.PINNED.items())
      or len(cases) != 52 or sum(c["profile"] == "wait" for c in cases) != 4
      or set(models) != set(RUNS) | set(BASES) or {r["actor"] for r in rows} != set(models)):
    raise ValueError("Incomplete or incompatible evaluation")
  stats, paired = ev.aggregate(rows, cases)
  if stats != report["stats"] or paired != report["paired"]:
    raise ValueError("Evaluation scores or paired results differ")
  for name, model in models.items():
    if ar.sha(raw / name / "meta.txt") != model["meta_sha256"]:
      raise ValueError(f"Changed metadata for {name}")
    if name in BASES:
      if ar.sha(source / "models" / BASES[name] / "perceptive.onnx") != model["sha256"]:
        raise ValueError(f"Unexpected starting policy {name}")
      model["path"] = f"external/{BASES[name]}/perceptive.onnx"
    else:
      model["path"] = f"models/{name}/perceptive.onnx"
    model["relative_path"] = "../" + model["path"]
  by_case = {c["case"]: c for c in cases}
  for r in rows:
    stem = f"{r['actor']}/{r['case']}"
    if (any(r[k] != v for k, v in by_case[r["case"]].items())
        or r["csv"] != stem + ".csv" or r["servo_file"] != stem + ".servo.json"
        or ar.sha(raw / r["csv"]) != r["csv_sha256"]
        or ar.sha(raw / r["servo_file"]) != r["servo_sha256"]
        or json.loads((raw / r["servo_file"]).read_bytes()) != r["servo"]):
      raise ValueError(f"Changed evaluation evidence for {stem}")
    ev.servo_stress.check_servo(r["servo"], ev.ACTIVE.get(r["profile"], "baseline"), r["ticks"], r["stop"])
  ar.dump(test / "summary.json", report)
  return models


def archive(root, source, output):
  checksum = output.with_name(output.name + ".sha256")
  if any(p.exists() or p.is_symlink() for p in (output, checksum)):
    raise FileExistsError("Use a fresh output file")
  output.parent.mkdir(parents=True, exist_ok=True)
  with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
    stage, path = Path(tmp) / "data", Path(tmp) / "adaptation.zip"
    stage.mkdir()
    results = evaluation(root, source, stage)
    index = {name: copy_run(root, source, stage, name, results[name]) for name in RUNS}
    ar.dump(stage / "index.json", dict(models=index, source_summary_sha256=ar.sha(root / "eval/summary.json")))
    (stage / "smoke.py").write_text(ar.SMOKE, encoding="utf-8", newline="\n")
    (stage / "README.md").write_text(README, encoding="utf-8", newline="\n")
    hashes = {p.relative_to(stage).as_posix(): ar.sha(p) for p in sorted(stage.rglob("*")) if p.is_file()}
    checks = stage / "SHA256SUMS"
    checks.write_text("".join(f"{v}  {k}\n" for k, v in hashes.items()), encoding="utf-8", newline="\n")
    hashes[checks.name] = ar.sha(checks)
    subprocess.run([sys.executable, "-B", stage / "smoke.py"], check=True)
    with ZipFile(path, "x", ZIP_DEFLATED, compresslevel=3) as z:
      for key in hashes:
        z.write(stage / key, key)
    with ZipFile(path) as z:
      if sorted(z.namelist()) != sorted(hashes):
        raise ValueError("Wrong archive inventory")
      for key, value in hashes.items():
        with z.open(key) as f:
          if ar.digest(f) != value:
            raise ValueError(f"Checksum mismatch for {key}")
    h = ar.sha(path)
    path.rename(output)
    with checksum.open("x", encoding="utf-8", newline="\n") as f:
      f.write(f"{h}  {output.name}\n")
  print("Verified", output, h)


if __name__ == "__main__":
  os.environ["CUDA_VISIBLE_DEVICES"] = ""
  import torch
  torch.set_num_threads(1)
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--root", type=Path, default=Path("runs/g1_adaptation"))
  parser.add_argument("--source", type=Path, help="Prior alignment experiment root")
  parser.add_argument("--output", type=Path)
  args = parser.parse_args()
  archive(args.root, args.source or args.root.parent / "g1_alignment", args.output or args.root / "G1-Adaptation.zip")
