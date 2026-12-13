"""Verify and archive the primary study or both geometries of the 2 x 2 experiment."""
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

from tools import archive_ascent as ar
from tools.archive_adaptation import validate_servo
from tools.archive_timing import validate_timing
from tools.export_foothold import BASES, RUNS, origin, validate_export, verify
from tools.package_showcase import sums

MATRIX = "3b76a590e5bfeed8f5ea71590a2061a6e08afcc6f1b9401f0d918a19d50baaa9"
README = """# G1 双沟落脚试验

解压后在本目录运行 python smoke.py --verify，可按 SHA256SUMS 校验文件。
安装 NumPy、ONNX Runtime 后，运行 python smoke.py 检查四个模型的 CPU 样例动作。
用 python smoke.py --model contact_s1 可单独选择模型。可追加 --input obs.npy
读取一个有限的 float32 [1,997] 观测。输出是 29 维原始动作。本包仅供离线验证。

s1、s2 分别从上一轮 robust_s1、robust_s2 出发，种子为 10301 和 14929。
每组训练 64 轮，每轮 128 个环境各采样 24 步，使用两轮 PPO 优化。
两组都使用相同的支撑奖励、2 ms 时序、随机伺服和地形分布。control 记录落脚
事件，contact 还将其用于奖励。train 下各组的 foothold.json 记录触壁、可见性、
两道沟的支撑计数和实际追加奖励。时序与伺服分布分别见 timing.json、servo.json。

test 对应原 eval 目录。summary.json 保留六套策略各 39 场的分组、配对结果及
原始轨迹哈希。每组包含 18 场回归和 21 场新场景。base_s1 和 base_s2 为初始参照，
共核对 36 条旧轨迹。index.json 收录复核统计与路径规范化前的配置、摘要哈希。
仿真压力条件不能替代实物测试。
包内只收录本轮四套策略。external 指包外依赖。原始逐帧数据、场景、基线以及
导出清单中记录的盲控模型仍在原环境。

trainer.pt 包含双网络、优化器、学习率、更新数和随机状态。续训需要匹配的
训练仓库、环境、GPU、冻结底座及初始感知 actor 和 critic。按 training_scan.json
重新指定本机路径、配置和新输出目录，以 --resume 指向对应断点，--iters 设为
大于 64 的累计目标。仿真环境、扰动发生器及采样历史会重新初始化。
"""


def evaluation(root, source, stage, jobs):
  from tools.eval_foothold import recheck
  raw = root / "eval"
  if ar.sha(raw / "matrix.json") != MATRIX:
    raise ValueError("Not the frozen 39-case foothold matrix")
  # Reuse the read-only independent CSV scorer, including the frozen regression comparisons.
  audit = recheck(raw, None, jobs, False, True)
  report = json.loads((raw / "summary.json").read_bytes())
  models = report["models"]
  if (not report["complete"] or set(models) != set(RUNS) | set(BASES)
      or audit["episodes"] != 6 * 39 or set(audit["actors"]) != set(models)
      or not audit["regression_matches"] == report["regression_matches"] == 36
      or audit["summary_sha256"] != ar.sha(raw / "summary.json")):
    raise ValueError("Incomplete or changed evaluation")
  test = stage / "test"
  test.mkdir()
  shutil.copyfile(raw / "matrix.json", test / "matrix.json")
  if not ar.sha(test / "matrix.json") == report["matrix_sha256"] == MATRIX:
    raise ValueError("Evaluation matrix changed")
  for name, model in models.items():
    if name in BASES:
      old = BASES[name]
      digest, _ = validate_export(source / "models" / old, source / "train" / old / "actor_perceptive.pt")
      if digest != model["sha256"]:
        raise ValueError(f"Unexpected baseline for {name}")
      model["path"] = f"external/{old}/perceptive.onnx"
    else:
      model["path"] = f"models/{name}/perceptive.onnx"
    model["relative_path"] = "../" + model["path"]
  ar.dump(test / "summary.json", report)
  return models, audit


def collect(root, source, stage, jobs, *, include_isolated=False):
  results, audit = evaluation(root, source, stage, jobs)
  records, pairs = {}, {}
  extras = {}
  entries = [(name, name, root) for name in RUNS]
  if include_isolated:
    from tools.eval_foothold import recheck
    other = root / "isolated"
    raw = other / "eval"
    if ar.sha(raw / "matrix.json") != MATRIX:
      raise ValueError("Isolation study matrix changed")
    proof = recheck(raw, None, jobs, False, False)
    doc = json.loads((raw / "summary.json").read_bytes())
    if (set(proof["actors"]) != set(RUNS) or set(doc["models"]) != set(RUNS)
        or proof["episodes"] != 39*len(RUNS) or not doc["complete"]
        or doc["matrix_sha256"] != MATRIX
        or proof["summary_sha256"] != ar.sha(raw / "summary.json")):
      raise ValueError("Missing isolation study")
    for tag, model in doc["models"].items():
      name = "isolated_" + tag
      entries.append((name, tag, other))
      model["path"] = f"models/{name}/perceptive.onnx"
      model["relative_path"] = "../" + model["path"]
      results[name] = model
    ar.dump(stage/"test"/"isolated_summary.json", doc)
    extras["isolated_audit"] = proof
  for name, tag, directory in entries:
    pair = RUNS[tag][0]
    run, initial = directory / "train" / tag, origin(source, tag)
    actor = verify(run, initial, tag, isolated=directory != root)
    config = json.loads((run / "training_scan.json").read_bytes())
    config["init_perceptive"] = "external/" + initial.name
    paired = {k: v for k, v in config.items() if k != "foothold"}
    if directory != root:
      paired.pop("isolate_decks")
      paired["foothold_recipe"] = 1
    if pairs.setdefault(pair, paired) != paired:
      raise ValueError(f"Unmatched paired training configuration for {pair}")
    dest = stage / "train" / name
    dest.mkdir(parents=True)
    ar.dump(dest / "training_scan.json", config)
    for key in ("trainer.pt", "updates.jsonl", "timing.json", "servo.json", "foothold.json"):
      shutil.copyfile(run / key, dest / key)
    validate_timing(json.loads((dest / "timing.json").read_bytes()), config)
    validate_servo(json.loads((dest / "servo.json").read_bytes()), config)
    model = stage / "models" / name
    model.mkdir(parents=True)
    for key in ("manifest.json", "perceptive.onnx"):
      shutil.copyfile(directory / "models" / tag / key, model / key)
    digest, error = validate_export(model, actor)
    meta = stage / "test" / name / "meta.txt"
    meta.parent.mkdir()
    shutil.copyfile(directory / "eval" / tag / "meta.txt", meta)
    if results[name]["sha256"] != digest or results[name]["meta_sha256"] != ar.sha(meta):
      raise ValueError(f"Evaluation did not use the exported {name}")
    records[name] = dict(onnx=results[name]["path"], sha256=digest, actor_vs_ort_max_abs=error,
                         trainer=f"train/{name}/trainer.pt", meta=f"test/{name}/meta.txt",
                         source_config_sha256=ar.sha(run / "training_scan.json"))
  ar.dump(stage / "index.json", dict(models=records, source_summary_sha256=audit["summary_sha256"], audit=audit, **extras))
  (stage / "smoke.py").write_text(ar.SMOKE, encoding="utf-8", newline="\n")
  readme = README
  if include_isolated:
    readme = readme.replace("四个模型", "八个模型").replace("四套策略", "八套策略")
    readme += """
补充场地对照在 test/isolated_summary.json，共 156 场。该文件保留独立评估目录
内部的原名 control_s1、contact_s1、control_s2、contact_s2。对应包内名称
统一加 isolated_ 前缀。这四套策略从相同的上一轮起点独立训练，开启
--isolate-decks。两种地形分别比较同种子的 contact 与 control。两批试验
共用评估矩阵。两份摘要的逐帧日志路径均相对各自的原始评估目录。
"""
  (stage / "README.md").write_text(readme, encoding="utf-8", newline="\n")


def archive(root, source, output, jobs=3, *, include_isolated=False):
  sidecar = output.with_name(output.name + ".sha256")
  if any(p.exists() or p.is_symlink() for p in (output, sidecar)):
    raise FileExistsError("Use a fresh archive filename")
  output.parent.mkdir(parents=True, exist_ok=True)
  with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
    stage, path = Path(tmp) / "data", Path(tmp) / "kit.zip"
    stage.mkdir()
    collect(root, source, stage, jobs, include_isolated=include_isolated)
    hashes = {p.relative_to(stage).as_posix(): ar.sha(p) for p in sorted(stage.rglob("*")) if p.is_file()}
    checks = stage / "SHA256SUMS"
    checks.write_text(sums(hashes), encoding="utf-8", newline="\n")
    hashes[checks.name] = ar.sha(checks)
    subprocess.run([sys.executable, "-B", stage / "smoke.py"], check=True)
    with ZipFile(path, "x", ZIP_DEFLATED, compresslevel=3) as z:
      for name in hashes:
        z.write(stage / name, name)
    with ZipFile(path) as z:
      if z.namelist() != list(hashes):
        raise ValueError("Archive inventory mismatch")
      for name, digest in hashes.items():
        with z.open(name) as stream:
          if ar.digest(stream) != digest:
            raise ValueError(f"Checksum mismatch for {name}")
    digest = ar.sha(path)
    path.rename(output)
    with sidecar.open("x", encoding="utf-8", newline="\n") as f:
      f.write(sums({output.name: digest}))
  print("Verified", output, digest)


if __name__ == "__main__":
  os.environ["CUDA_VISIBLE_DEVICES"] = ""
  import torch
  torch.set_num_threads(1)
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument("--root", type=Path, default=Path("runs/g1_foothold"))
  p.add_argument("--source", type=Path)
  p.add_argument("--output", type=Path)
  p.add_argument("--include-isolated", action="store_true")
  p.add_argument("--jobs", type=int, choices=(1, 2, 3), default=3)
  args = p.parse_args()
  filename = "G1-Foothold-2x2.zip" if args.include_isolated else "G1-Foothold.zip"
  archive(args.root, args.source or args.root.parent / "g1_adaptation",
          args.output or args.root / filename, args.jobs, include_isolated=args.include_isolated)
