"""Verify and back up the four 2 ms timing runs. Run python -m tools.archive_timing."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from zipfile import ZIP_DEFLATED, ZipFile

if not __package__:
  sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tools import archive_ascent as ar
from tools import eval_alignment, export_alignment

RUNS = export_alignment.RUNS
README = """# G1 传感与执行时序试验

解压后运行 python smoke.py --verify 校验文件。安装 NumPy 和 ONNX Runtime 后，
运行 python smoke.py 比较四组 CPU 样例动作，或运行 python smoke.py --model timed_s1
选择单组。可追加 --input obs.npy 读取一个有限的 float32 [1,997] 观测。
样例输出为 29 维原始动作，不连接设备。仿真通过情况请看 test/summary.json。

control 使用整策略拍执行延迟，timed 使用 2 ms 采样和执行延迟。s1、s2 分别从
上一轮各自的第 128 轮权重出发，每组训练 64 轮。train 下各组的 trainer.pt
含 actor、critic、两个优化器、学习率、累计轮数和随机状态。timing.json 的
直方图按本体采样延迟和执行延迟排列，列和行的分辨率均为 2 ms。样本数按环境累计。

续训需本机匹配的训练仓库、GPU 配置、依赖、冻结底座及对应的初始 actor 和 critic。
按 training_scan.json 的配置指定本机初始目录和新的输出目录，以 --resume 指向
本组 trainer.pt，--iters 设为大于 64 的累计目标。仿真环境和采样历史会重置。

test 目录对应原 eval 目录。每个模型评估 60 场，包含 44 场直梯、8 场平地和
8 场双沟。baseline_s1 和 baseline_s2 仅作比较。external 代表包外依赖。
仅收录四个新模型的 ONNX 和元数据，未收录逐帧 CSV、物理场景或历史模型。
index.json 保留路径规范化前的配置及评估摘要哈希。压力条件是仿真假设。
"""


def validate_timing(data, config):
  samples = config["iters"] * config["rollout_steps"] * config["num_envs"]
  bins = data["sample_counts_by_sensor_and_action"]
  ticks = list(range(0, 13, 2))
  expected = ([0], [0, 20]) if config["transport"] == "step" else (ticks, ticks)
  if ((config["sensor_delay_ms"], config["action_delay_ms"]) != expected or data["cell_ms"] != 2
      or data["policy_samples"] != samples or data["physics_ticks"] != 10 * samples
      or not 0 <= data["first_step_observation_max_error"] <= 2e-5
      or len(bins) != 7 or any(len(row) != 11 for row in bins)
      or any(type(v) is not int or v < 0 or v and (2*i not in expected[0] or 2*j not in expected[1])
             for i, row in enumerate(bins) for j, v in enumerate(row))
      or sum(map(sum, bins)) != samples):
    raise ValueError("Invalid training timing evidence")


def copy_run(root, source, stage, name, model):
  pair, _, _ = RUNS[name]
  run, dest = root / "train" / name, stage / "train" / name
  origin = source / "train" / f"ascent_{pair}_long"
  actor = export_alignment.verify(run, origin, name)
  dest.mkdir(parents=True)
  for key in ("trainer.pt", "updates.jsonl", "timing.json"):
    shutil.copyfile(run / key, dest / key)
  config = json.loads((run / "training_scan.json").read_bytes())
  validate_timing(json.loads((dest / "timing.json").read_bytes()), config)
  fixed = {k: v for k, v in config.items() if k not in ("iters", "init_perceptive", "start_update", "resume_sha256")}
  ar.checkpoint(dest / "trainer.pt", fixed, 64, actor)
  config["init_perceptive"] = f"external/ascent_{pair}_long"
  ar.dump(dest / "training_scan.json", config)
  folder = stage / "models" / name
  folder.mkdir(parents=True)
  for key in ("perceptive.onnx", "manifest.json"):
    shutil.copyfile(root / "models" / name / key, folder / key)
  meta = stage / "test" / name / "meta.txt"
  meta.parent.mkdir()
  shutil.copyfile(root / "eval" / name / "meta.txt", meta)
  manifest = json.loads((folder / "manifest.json").read_bytes())
  export = manifest["models"]["perceptive"]
  if (export["input_dim"] != 997 or not manifest["control_metadata"]["full_precision"]
      or export["checkpoint_sha256"] != ar.sha(actor)
      or not model["sha256"] == export["sha256"] == ar.sha(folder / "perceptive.onnx")
      or model["meta_sha256"] != ar.sha(meta)):
    raise ValueError(f"Export or test mismatch for {name}")
  return dict(onnx=model["path"], sha256=model["sha256"], trainer=f"train/{name}/trainer.pt",
              meta=f"test/{name}/meta.txt", source_config_sha256=ar.sha(run / "training_scan.json"))


def evaluation(root, stage):
  test = stage / "test"
  test.mkdir()
  matrix = test / "matrix.json"
  shutil.copyfile(root / "eval/matrix.json", matrix)
  report = json.loads((root / "eval/summary.json").read_bytes())
  cases = json.loads(matrix.read_bytes())["protocol"]["cases"]
  models = report["models"]
  if (not report["complete"] or report["matrix_sha256"] != ar.sha(matrix) or cases != eval_alignment.matrix()
      or set(models) != set(RUNS) | {"baseline_s1", "baseline_s2"}
      or {r["actor"] for r in report["episodes"]} != set(models)):
    raise ValueError("Incomplete or incompatible evaluation")
  stats, paired = eval_alignment.aggregate(report["episodes"], cases)
  if stats != report["stats"] or paired != report["paired"]:
    raise ValueError("Evaluation counts or paired cases differ")
  for name, info in models.items():
    folder = "models" if name in RUNS else "external"
    info["path"] = f"{folder}/{name}/perceptive.onnx"
    info["relative_path"] = "../" + info["path"]
  ar.dump(test / "summary.json", report)
  return models


def archive(root, source, output):
  checksum = output.with_name(output.name + ".sha256")
  if any(p.exists() or p.is_symlink() for p in (output, checksum)):
    raise FileExistsError("Use a fresh output file")
  output.parent.mkdir(parents=True, exist_ok=True)
  with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
    stage, path = Path(tmp) / "data", Path(tmp) / "alignment.zip"
    stage.mkdir()
    results = evaluation(root, stage)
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
  parser.add_argument("--root", type=Path, default=Path("runs/g1_alignment"))
  parser.add_argument("--source", type=Path, help="Prior ascent experiment root")
  parser.add_argument("--output", type=Path)
  args = parser.parse_args()
  archive(args.root, args.source or args.root.parent / "g1_ascent", args.output or args.root / "G1-Alignment.zip")
