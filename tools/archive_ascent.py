"""Archive the matched 64+64 update ascent trials. No simulator or GPU required."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
from zipfile import ZIP_DEFLATED, ZipFile

RUNS = {"control_s1": ("course", 6719), "ascent_s1": ("support", 6719),
        "control_s2": ("course", 8723), "ascent_s2": ("support", 8723)}
FINALS = {name + "_long" for name in RUNS}
MODELS = set(RUNS) | FINALS

README = """# G1 台阶试验备份

解压到新目录后，从解压目录运行 python smoke.py --verify 逐文件核对 SHA-256。
预装 NumPy 和 ONNX Runtime 后，运行 python smoke.py 比较 8 个模型的 CPU 输出。
使用 python smoke.py --model ascent_s1 选择第 64 轮，使用 python smoke.py --model
ascent_s1_long 选择第 128 轮。可追加 --input obs.npy
读取一个有限的 float32 [1,997] 观测。默认使用静止历史和模拟台阶扫描，输出
29 维原始动作。该步骤只检查离线推理，不连接设备，也不验证闭环运动表现。

control 使用常规课程，ascent 加入支撑奖励。s1 与 s2 分别使用种子 6719 和
8723。train 下两段日志对应更新 1–64 和 65–128。每个 _long 目录含最后一次
actor 和 trainer.pt。后者包含双网络、两组优化器与学习率、随机数状态、配置
和累计更新数。第一段 trainer.pt 未收录，打包时已核对其与续训配置的哈希。

续训需本机具有相同版本的训练仓库、依赖、GPU 设备配置、冻结底座权重及最初的
感知 actor 和 critic。用各组原配置重新指定初始目录，传入 --resume 指向
train 下对应 _long/trainer.pt，设置新的输出目录，--iters 指定大于 128 的
累计更新目标。仿真环境和采样历史会重置，无法逐帧延续上一局。

models 含四组第 64 和第 128 轮感知模型和原导出记录。test 中保留固定矩阵、
逐场结果和八份元数据。外部文件名、原始导出记录中的盲控条目和评估命令只供追溯。
external 是本机外部依赖的占位目录。场景文件、逐帧 CSV 和其他候选模型未打包。
index.json 记录相对路径和规范化机器路径前的配置与评估摘要哈希。
"""

# This small entry point travels with the archive and never imports torch.
SMOKE = r'''"""Verify the unpacked files and run one synthetic observation on CPU."""
import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def verify():
  lines = (ROOT / "SHA256SUMS").read_text(encoding="utf-8").splitlines()
  seen = set()
  for line in lines:
    expected, name = line.split("  ", 1)
    path = (ROOT / name).resolve()
    if not path.is_relative_to(ROOT) or name in seen or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
      raise ValueError(f"Checksum mismatch for {name}")
    seen.add(name)
  if not {"index.json", "smoke.py", "test/summary.json", "test/matrix.json"} <= seen:
    raise ValueError("Incomplete SHA256SUMS")
  print(f"Verified {len(seen)} files")


def run(model, source):
  import numpy as np
  import onnxruntime as ort
  models = json.loads((ROOT / "index.json").read_bytes())["models"]
  if model != "all" and model not in models:
    raise ValueError("Unknown model")
  if source is None:
    obs = np.zeros((1, 997), dtype=np.float32)
    obs[0, 2:30:3] = -1
    obs[0, 930:934] = [.55, 0, 0, .73]
    obs[0, 934:].reshape(7, 9)[:, 5:] = .08
  else:
    obs = np.load(source, allow_pickle=False)
  if not isinstance(obs, np.ndarray) or obs.dtype != np.float32 or obs.shape != (1, 997) or not np.isfinite(obs).all():
    raise ValueError("Expected one finite float32 [1,997] observation")
  opts = ort.SessionOptions()
  opts.intra_op_num_threads = opts.inter_op_num_threads = 1
  for name in models if model == "all" else (model,):
    if not name.isidentifier():
      raise ValueError("Invalid model name")
    session = ort.InferenceSession(str(ROOT / "models" / name / "perceptive.onnx"), opts,
                                   providers=["CPUExecutionProvider"])
    x, = session.get_inputs()
    y, = session.get_outputs()
    if (x.name != "obs" or x.shape != [1, 997] or y.name != "actions" or y.shape != [1, 29]
        or x.type != "tensor(float)" or x.type != y.type):
      raise ValueError("Expected float32 obs[1,997] to actions[1,29]")
    meta = session.get_modelmeta().custom_metadata_map
    keys = ("joint_names", "default_joint_pos", "action_scale", "joint_stiffness", "joint_damping")
    if (ROOT / "test" / name / "meta.txt").read_text().splitlines() != [f"{k}={meta[k]}" for k in keys]:
      raise ValueError("Control metadata differs from model")
    values = np.array([meta[k].split(",") for k in keys[1:]], dtype=np.float32)
    joints = meta["joint_names"].split(",")
    if len(joints) != 29 or len(set(joints)) != 29 or values.shape != (4, 29) or not np.isfinite(values).all():
      raise ValueError("Invalid joint metadata")
    actions, = session.run(["actions"], {"obs": obs})
    if actions.shape != (1, 29) or not np.isfinite(actions).all():
      raise ValueError("Invalid actions")
    print(json.dumps({"model": name, "actions": actions[0].tolist()}))


if __name__ == "__main__":
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument("--model", default="all")
  p.add_argument("--input", type=Path)
  p.add_argument("--verify", action="store_true")
  args = p.parse_args()
  verify()
  if not args.verify:
    run(args.model, args.input)
'''


def digest(stream):
  h = hashlib.sha256()
  for block in iter(lambda: stream.read(1024 * 1024), b""):
    h.update(block)
  return h.hexdigest()


def sha(path):
  with path.open("rb") as stream:
    return digest(stream)


def dump(path, obj):
  text = json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
  if re.search(r"/(?:home|mnt|tmp|Users)/|[A-Za-z]:[\\/]+Users[\\/]", text):
    raise ValueError(f"Machine path leaked into {path.name}")
  path.write_text(text, encoding="utf-8", newline="\n")


def checkpoint(path, config, update, weights=None):
  import torch
  state = torch.load(path, map_location="cpu", weights_only=True)
  if (state["format"] != "g1.ppo" or state["version"] != 1 or state["update"] != update
      or state["config"] != config or not {"python", "numpy", "torch_cpu", "torch_cuda"} <= state["rng"].keys()):
    raise ValueError(f"Incompatible trainer state at update {update}")
  for key in ("actor", "critic"):
    opt = state[key + "_opt"]
    if not state[key] or not opt["state"] or not opt["param_groups"] or any(
        "lr" not in g or not g["params"] for g in opt["param_groups"]):
      raise ValueError(f"Missing {key} optimizer state")
  if weights is not None:
    actor = torch.load(weights, map_location="cpu", weights_only=True)
    if actor.keys() != state["actor"].keys() or any(not torch.equal(t, state["actor"][k]) for k, t in actor.items()):
      raise ValueError("Final actor differs from trainer")


def training(root, dest, name):
  variant, seed = RUNS[name]
  previous = None
  records = []
  for start, tag in ((0, name), (64, name + "_long")):
    source, target = root / "train" / tag, dest / "train" / tag
    target.mkdir(parents=True)
    path = source / "training_scan.json"
    config = json.loads(path.read_bytes())
    if (config["start_update"] != start or config["iters"] != start + 64
        or config["resume_sha256"] != previous):
      raise ValueError(f"Broken resume chain for {tag}")
    config["init_perceptive"] = "external/perceptive_g1"
    dump(target / "training_scan.json", config)
    fixed = {k: v for k, v in config.items() if k not in ("start_update", "iters", "resume_sha256", "init_perceptive")}
    expected = dict(ascent=variant, seed=seed, num_envs=128, rollout_steps=24, ppo_epochs=2,
                    scan_lr=6e-5, physics_hz=500, control_hz=50)
    if any(fixed[k] != v for k, v in expected.items()) or (start and original != fixed):
      raise ValueError(f"Training configuration mismatch for {tag}")
    original = fixed
    updates = target / "updates.jsonl"
    shutil.copyfile(source / updates.name, updates)
    rows = [json.loads(row) for row in updates.read_text(encoding="utf-8").splitlines()]
    if [r["update"] for r in rows] != list(range(start + 1, start + 65)):
      raise ValueError(f"Missing or duplicated updates in {tag}")
    json.dumps(rows, allow_nan=False)
    trainer, actor = source / "trainer.pt", source / "actor_perceptive.pt"
    if start:
      actor = target / "actor_perceptive.pt"
      shutil.copyfile(source / actor.name, actor)
      trainer = Path(shutil.copyfile(trainer, target / trainer.name))
    previous = sha(trainer)
    checkpoint(trainer, fixed, start + 64, actor)
    records.append(dict(path=f"train/{tag}", source_config_sha256=sha(path), trainer_sha256=previous,
                        actor_sha256=sha(actor)))
  return original, records


def evaluation(root, dest):
  source = root / "test"
  target = dest / "test"
  target.mkdir()
  path = target / "matrix.json"
  shutil.copyfile(source / path.name, path)
  data = json.loads((source / "summary.json").read_bytes())
  if not data["complete"] or data["matrix_sha256"] != sha(path) or not MODELS <= data["models"].keys():
    raise ValueError("Incomplete evaluation or matrix mismatch")
  cases = {c["case"]: c for c in json.loads(path.read_bytes())["protocol"]["cases"]}
  if len(cases) != 48:
    raise ValueError("Expected the fixed 48-case protocol")
  remaining = {(name, key) for name in data["models"] for key in cases}
  for name, item in data["models"].items():
    if not re.fullmatch("[A-Za-z0-9_-]+", name):
      raise ValueError("Invalid model identifier")
    item["path"] = f"models/{name}/perceptive.onnx" if name in MODELS else f"external/{name}/perceptive.onnx"
  for row in data["episodes"]:
    name, key = row["actor"], row["case"]
    if (name, key) not in remaining or any(row[k] != v for k, v in cases[key].items()):
      raise ValueError("Duplicate or changed evaluation case")
    remaining.remove((name, key))
    # The original simulator invocation contains machine-specific binary and data paths.
    cli = row["cli"]
    cli[:4] = ["g1_cpp_sim", f"test/{row['course']}.mjb", data["models"][name]["path"], f"test/{name}/meta.txt"]
    cli[9] = "test/" + row["csv"]
  if remaining:
    raise ValueError("Missing evaluation cases")
  dump(target / "summary.json", data)
  return data["models"]


def collect(root, dest):
  results = evaluation(root, dest)
  index = {"models": {}, "source_summary_sha256": sha(root / "test/summary.json")}
  shared = None
  for name in RUNS:
    config, stages = training(root, dest, name)
    common = {k: v for k, v in config.items() if k not in ("seed", "ascent")}
    if shared is not None and shared != common:
      raise ValueError("Paired configurations differ")
    shared = common
    index["models"][name] = dict(stages=stages[:1], update=64)
    tag = name + "_long"
    index["models"][tag] = dict(stages=stages, update=128, trainer=f"train/{tag}/trainer.pt",
                                 actor=f"train/{tag}/actor_perceptive.pt")
  for tag, info in index["models"].items():
    model = Path("models") / tag
    meta = Path("test") / tag / "meta.txt"
    (dest / model).mkdir(parents=True)
    (dest / meta.parent).mkdir()
    for item in (model / "manifest.json", model / "perceptive.onnx", meta):
      shutil.copyfile(root / item, dest / item)
    manifest = json.loads((dest / model / "manifest.json").read_bytes())
    entry = manifest["models"]["perceptive"]
    if (entry["input_dim"] != 997 or not manifest["control_metadata"]["full_precision"] or
        entry["checkpoint_sha256"] != info["stages"][-1]["actor_sha256"] or
        not entry["sha256"] == results[tag]["sha256"] == sha(dest / model / "perceptive.onnx") or
        results[tag]["meta_sha256"] != sha(dest / meta)):
      raise ValueError(f"Model reference mismatch for {tag}")
    info.update(onnx=results[tag]["path"], meta=meta.as_posix(), sha256=entry["sha256"])
  dump(dest / "index.json", index)
  (dest / "README.md").write_text(README, encoding="utf-8", newline="\n")
  (dest / "smoke.py").write_text(SMOKE, encoding="utf-8", newline="\n")
  hashes = {p.relative_to(dest).as_posix(): sha(p) for p in sorted(dest.rglob("*")) if p.is_file()}
  checks = dest / "SHA256SUMS"
  checks.write_text("".join(f"{value}  {name}\n" for name, value in hashes.items()), encoding="utf-8", newline="\n")
  hashes[checks.name] = sha(checks)
  subprocess.run([sys.executable, "-B", dest / "smoke.py"], check=True)
  return hashes


def archive(root, output):
  sidecar = output.with_name(output.name + ".sha256")
  if any(p.exists() or p.is_symlink() for p in (output, sidecar)):
    raise FileExistsError("Select a new output filename")
  output.parent.mkdir(parents=True, exist_ok=True)
  with tempfile.TemporaryDirectory(dir=output.parent) as temp:
    data, path = Path(temp) / "data", Path(temp) / "bundle.zip"
    data.mkdir()
    hashes = collect(root, data)
    with ZipFile(path, "x", ZIP_DEFLATED, compresslevel=3) as bundle:
      for key in sorted(hashes):
        bundle.write(data / key, key)
    with ZipFile(path) as bundle:
      if sorted(bundle.namelist()) != sorted(hashes):
        raise ValueError("Archive inventory mismatch")
      for key, expected in hashes.items():
        with bundle.open(key) as stream:
          if digest(stream) != expected:
            raise ValueError(f"Archive checksum mismatch for {key}")
    checksum = sha(path)
    path.rename(output)
    with sidecar.open("x", encoding="utf-8", newline="\n") as stream:
      stream.write(f"{checksum}  {output.name}\n")
  print(f"Verified {len(hashes)} files in {output}   {checksum}")


if __name__ == "__main__":
  os.environ["CUDA_VISIBLE_DEVICES"] = ""
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--root", type=Path, required=True)
  parser.add_argument("--output", type=Path)
  args = parser.parse_args()
  archive(args.root, args.output or args.root / "G1-Ascent.zip")
