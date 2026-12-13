"""Package the two frozen routes and two trained stride policies after a full native audit."""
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

from tools import archive_ascent as ar, eval_stride
from tools.archive_adaptation import validate_servo
from tools.archive_timing import validate_timing
from tools.export_adaptation import validate_export
from tools.export_foothold import validate_foothold
from tools.export_stride import SEEDS, NAMES as MODELS, weights
from tools.package_showcase import sums

ACTORS = eval_stride.ACTORS
MATRIX = "8a8b9a81f497a8e9390db079e9ff1a9ea3b25a2a0b1227047d5e0a091c0a6a96"
ADAPTER = ("scan_trunk.", "delta_z_head.", "delta_act_head.")
COUNTERS = ("routed_samples", "off_course_samples", "clean_landings")
README = """# G1 双沟步幅试验

解压后运行 python smoke.py --verify 校验文件。安装 NumPy、ONNX Runtime 后运行
python smoke.py，可用 CPU 比较四套策略的样例动作。也可用 python smoke.py
--model plan_s1 单独选择模型，追加 --input obs.npy 传入一个有限的 float32
[1,997] 观测。输出为 29 维原始动作。样例仅用于离线推理验证。
默认样例是上行台阶，使用回退层。打包时另测两列低于路面的深沟扫描，以覆盖专用分支。

route_s1 和 route_s2 组合上一轮的 control 适配层和独立场地训练的 contact 权重，
没有新增训练。plan_s1 和 plan_s2 各训练 64 轮，种子为 21031 和 26497。
每轮 128 个环境各采样 24 步，执行两轮 PPO 优化。每个 plan 目录保留训练配置、
逐轮日志、时序、伺服、落脚和步幅报告，以及含双网络、优化器和随机状态的 trainer.pt。
续训需要匹配的项目、依赖、GPU 环境、冻结底座、初始 contact 双网络和 control
回退权重。用 training_scan.json 的配置重新指定本机路径、新的训练目录和 --resume
断点，将 --iters 设为大于 64 的累计目标。仿真环境和采样历史会重置。

test 目录保留八个策略各 53 场的矩阵、评分摘要与原生重放审核报告。每组包括
39 场回归与 14 场留出。审核报告中的哈希指向原始评分摘要，包内路径见 index.json。
external 表示包外依赖。四套参照模型、原始 CSV、场景和盲控模型留在原评估环境。
所有成绩仅适用于相应的仿真条件。
"""


def evaluation(raw, audit_path, stage, *, monitor=False):
  """Check the frozen replay certificate and every case allocation without re-running SIL."""
  names = {f"plan_{s}" for s in SEEDS} if monitor else ACTORS
  test = stage / "test" / ("ablation" if monitor else ".")
  test.mkdir()
  for src in (raw / "matrix.json", raw / "summary.json", audit_path):
    shutil.copyfile(src, test / ("audit.json" if src == audit_path else src.name))
  matrix, report, proof = (json.loads((test / k).read_bytes()) for k in ("matrix.json", "summary.json", "audit.json"))
  models, cases = report["models"], matrix["protocol"]["cases"]
  if (not report["complete"] or proof["native_regenerated"] is not True or proof["episodes"] != 53*len(names)
      or not report["regression_matches"] == proof["regression_matches"] == (0 if monitor else 156)
      or not set(models) == set(proof["actors"]) == names or len(proof["actors"]) != len(names)
      or proof["summary_sha256"] != ar.sha(test / "summary.json")
      or not report["matrix_sha256"] == proof["matrix_sha256"] == ar.sha(test / "matrix.json") == MATRIX
      or len(cases) != 53 or cases != eval_stride.matrix() or len({m["meta_sha256"] for m in models.values()}) != 1):
    raise ValueError("Missing or inconsistent native replay audit")
  by_id = {c["case"]: c for c in cases}
  pairs = {(r["actor"], r["case"]) for r in report["episodes"]}
  if (len(report["episodes"]) != 53*len(names) or len(by_id) != 53 or pairs != {(a, c) for a in names for c in by_id}
      or any(any(r[k] != v for k, v in by_id[r["case"]].items()) for r in report["episodes"])):
    raise ValueError("Duplicate, missing or mismatched evaluation cases")
  if (proof["ticks"] != sum(r["ticks"] for r in report["episodes"])
      or sum("prior_csv_sha256" in r for r in report["episodes"]) != proof["regression_matches"]
      or eval_stride.aggregate(report["episodes"], cases) != (report["stats"], report["paired"])):
    raise ValueError("Evaluation aggregates changed")
  # Preserve the audited bytes whenever the original model paths are portable.
  changed = False
  for name, model in models.items():
    if any(os.path.isabs(model.get(k, "")) or ":\\" in model.get(k, "") for k in ("path", "relative_path")):
      model["path"] = f"{'models' if name in MODELS else 'external'}/{name}/perceptive.onnx"
      model["relative_path"] = "../" + model["path"]
      changed = True
  if changed:
    ar.dump(test / "summary.json", report)
  return models, proof


def validate_stride(data, config, rows):
  count = config["iters"] * config["num_envs"] * config["rollout_steps"]
  if (data["schema"] != 1 or data["policy_samples"] != count
      or [row["update"] for row in rows] != list(range(1, 65))):
    raise ValueError("Incomplete stride updates")
  fields = COUNTERS + tuple(k for k in ("route_flips", "takeoffs", "close_support", "high_swings") if k in data)
  for row in [*rows, data]:
    budget = count if row is data else config["num_envs"] * config["rollout_steps"]
    if (any(type(row.get(k)) is not int or row[k] < 0 for k in fields)
        or not math.isfinite(row["plan_reward"]) or row["plan_reward"] < 0
        or not row["off_course_samples"] <= row["routed_samples"] <= budget):
      raise ValueError("Invalid stride counters")
  if (any(sum(r[k] for r in rows) != data[k] for k in fields)
      or not math.isclose(data["plan_reward"], math.fsum(r["plan_reward"] for r in rows),
                          abs_tol=1e-6, rel_tol=1e-9)):
    raise ValueError("Stride report differs from updates")


def verify_actor(path, contact, control, trained):
  """Check both sources of a frozen composite, including the immutable fallback of a trained policy."""
  import torch
  fallback = {"fallback." + k: v for k, v in control.items() if k.startswith(ADAPTER)}
  state = weights(path)
  if (contact.keys() != control.keys() or not all(any(k.startswith(prefix) for k in control) for prefix in ADAPTER)
      or any(not torch.equal(v, control[k]) for k, v in contact.items() if k.startswith("base."))
      or set(state) != set(contact) | set(fallback)
      or any(not torch.isfinite(v).all() for v in state.values())):
    raise ValueError("Incomplete actor or fallback layers")
  for key, value in {**contact, **fallback}.items():
    fixed = not trained or key.startswith(("base.", "fallback."))
    if (value.dtype != state[key].dtype or value.shape != state[key].shape
        or (fixed and not torch.equal(value, state[key]))):
      raise ValueError(f"Changed frozen actor tensor {key}")


def training(run, initial, fallback, dest, pair, *, monitor=False):
  import torch
  cfg = json.loads((run / "training_scan.json").read_bytes())
  if cfg.get("stride_monitor_only", False) is not monitor:
    raise ValueError("Wrong reward condition")
  expected = dict(seed=SEEDS[pair], start_update=0, resume_sha256=None, iters=64, num_envs=128,
                  rollout_steps=24, ppo_epochs=2, scan_lr=3e-5, transport="tick", timing_recipe=2,
                  servo="randomized", servo_recipe=1, ascent="support", foothold="contact", foothold_recipe=2,
                  isolate_decks=True, stride_recipe=1, retention=0., physics_hz=500, control_hz=50,
                  course_weights=[.10, .10, .18, .22, .40], gap_width_m=[.18, .26], gap_vx=[.69, .93],
                  integrator="euler", solver_iterations=100, line_search_iterations=50, heading="imu_500hz",
                  initial_actor_sha256=ar.sha(initial / "actor_perceptive.pt"),
                  initial_critic_sha256=ar.sha(initial / "critic_perceptive.pt"), fallback_sha256=ar.sha(fallback))
  for k, v in expected.items():
    if k not in cfg or cfg[k] != v:
      raise ValueError(f"Unexpected {pair} training setting {k}")
  dest.mkdir(parents=True)
  for key in ("trainer.pt", "updates.jsonl", "timing.json", "servo.json", "foothold.json", "stride.json"):
    shutil.copyfile(run / key, dest / key)
  rows = [json.loads(line) for line in (dest / "updates.jsonl").read_bytes().splitlines()]
  json.dumps(rows, allow_nan=False)
  validate_stride(json.loads((dest / "stride.json").read_bytes()), cfg, rows)
  validate_foothold(json.loads((dest / "foothold.json").read_bytes()), cfg, rows)
  validate_timing(json.loads((dest / "timing.json").read_bytes()), cfg)
  validate_servo(json.loads((dest / "servo.json").read_bytes()), cfg)
  fixed = {k: v for k, v in cfg.items() if k not in ("iters", "start_update", "resume_sha256", "init_perceptive")}
  ar.checkpoint(dest / "trainer.pt", fixed, 64, run / "actor_perceptive.pt")
  state = weights(dest / "trainer.pt")
  critic = weights(run / "critic_perceptive.pt")
  if critic.keys() != state["critic"].keys() or any(
      not torch.isfinite(v).all() or not torch.equal(v, state["critic"][k]) for k, v in critic.items()):
    raise ValueError("Critic differs from checkpoint")
  for key, lr in (("actor", 3e-5), ("critic", 5e-4)):
    opt = state[f"{key}_opt"]
    if (any(group["lr"] != lr for group in opt["param_groups"])
        or any(float(v["step"]) != 512 or any(torch.is_tensor(t) and not torch.isfinite(t).all()
                                            for t in v.values()) for v in opt["state"].values())):
      raise ValueError(f"Invalid {key} optimizer")
  cfg["init_perceptive"] = f"external/isolated/train/contact_{pair}"
  ar.dump(dest / "training_scan.json", cfg)
  return dict(trainer=f"train/{dest.name}/trainer.pt", source_config_sha256=ar.sha(run / "training_scan.json"))


def collect(root, source, audit, stage, monitor_audit=None):
  models, proof = evaluation(root / "eval", audit, stage)
  extra_proof = {}
  if monitor_audit:
    additional, confirmation = evaluation(root/"ablation"/"eval", monitor_audit, stage, monitor=True)
    extra_proof["monitor_audit"] = confirmation
    models.update({name.replace("plan_", "monitor_"): item for name,item in additional.items()})
    if len({r["meta_sha256"] for r in models.values()}) != 1:
      raise ValueError("Changed controls across studies")
  records = {}
  for pair in SEEDS:
    initial = source / "isolated" / "train" / f"contact_{pair}"
    fallback = source / "train" / f"control_{pair}" / "actor_perceptive.pt"
    contact, control = weights(initial / "actor_perceptive.pt"), weights(fallback)
    for kind in (("route", "plan", "monitor") if monitor_audit else ("route", "plan")):
      name = f"{kind}_{pair}"
      monitor = kind == "monitor"
      folder, tag = (root / "ablation", f"plan_{pair}") if monitor else (root,name)
      run = folder / "train" / tag
      actor = run / "actor_perceptive.pt"
      verify_actor(actor, contact, control, kind != "route")
      model, meta = stage / "models" / name, stage / "test" / name / "meta.txt"
      model.mkdir(parents=True)
      meta.parent.mkdir()
      for key in ("perceptive.onnx", "manifest.json"):
        shutil.copyfile(folder / "models" / tag / key, model / key)
      shutil.copyfile(folder / "eval" / tag / "meta.txt", meta)
      digest, error = validate_export(model, actor)
      if models[name]["sha256"] != digest or models[name]["meta_sha256"] != ar.sha(meta):
        raise ValueError(f"Evaluation used different weights or metadata for {name}")
      extra = training(run, initial, fallback, stage / "train" / name, pair, monitor=monitor) if kind != "route" else {}
      if monitor:
        config = json.loads((stage / "train" / name / "training_scan.json").read_bytes())
        del config["stride_monitor_only"]
        if config != json.loads((stage / "train" / tag / "training_scan.json").read_bytes()):
          raise ValueError("Unmatched PPO recipes")
      records[name] = dict(onnx=f"models/{name}/perceptive.onnx", sha256=digest, meta=f"test/{name}/meta.txt",
                           actor_vs_ort_max_abs=error, fallback_sha256=ar.sha(fallback),
                           contact_sha256=ar.sha(initial / "actor_perceptive.pt"), **extra)
  ar.dump(stage / "index.json", dict(models=records, audit=proof, source_summary_sha256=proof["summary_sha256"],
                                      summary_sha256=ar.sha(stage / "test/summary.json"), **extra_proof))
  (stage / "smoke.py").write_text(ar.SMOKE, encoding="utf-8", newline="\n")
  readme = README
  if monitor_audit:
    readme = README.replace("比较四套策略","比较六套策略") + """
monitor_s1、monitor_s2 为等预算消融。除 --stride-monitor-only 之外，训练配置与对应的
plan 模型相同。plan_reward 是监测值，在 monitor 组未加入回报。test/ablation 里的
106 场记录使用独立目录内的原名 plan_s1、plan_s2，分别对应包内的 monitor_s1、monitor_s2。
评估摘要中的文件路径指向原工程，使用包内模型时请查 index.json。
"""
  (stage / "README.md").write_text(readme, encoding="utf-8", newline="\n")


def archive(root, source, audit, output, *, monitor_audit=None):
  import numpy as np
  sidecar = output.with_name(output.name + ".sha256")
  if any(p.exists() or p.is_symlink() for p in (output, sidecar)):
    raise FileExistsError("Select an unused archive name")
  output.parent.mkdir(parents=True, exist_ok=True)
  with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
    stage, temp = Path(tmp) / "kit", Path(tmp) / "kit.zip"
    stage.mkdir()
    collect(root, source, audit, stage, monitor_audit)
    checks = {p.relative_to(stage).as_posix(): ar.sha(p) for p in sorted(stage.rglob("*")) if p.is_file()}
    (stage / "SHA256SUMS").write_text(sums(checks), encoding="utf-8", newline="\n")
    checks["SHA256SUMS"] = ar.sha(stage / "SHA256SUMS")
    smoke = [sys.executable, "-B", stage / "smoke.py"]
    result = subprocess.run(smoke, check=True, text=True, stdout=subprocess.PIPE)
    actions = {r["model"]: r["actions"] for r in map(json.loads, result.stdout.splitlines()[1:])}
    for pair in SEEDS:
      if not all(np.allclose(actions[f"route_{pair}"], a, atol=1e-5, rtol=0)
                 for name,a in actions.items() if name.endswith("_"+pair)):
        raise ValueError(f"Different fallback actions for {pair}")
    gap = np.zeros((1, 997), dtype=np.float32)
    gap[0, 2:30:3] = -1
    gap[0, 930:934] = [.8, 0, 0, .73]
    gap[0, 934:].reshape(7, 9)[:, 4:6] = -.6
    np.save(Path(tmp) / "gap.npy", gap, allow_pickle=False)
    subprocess.run([*smoke, "--input", Path(tmp) / "gap.npy"], check=True)
    with ZipFile(temp, "x", ZIP_DEFLATED, compresslevel=3) as package:
      for name in checks:
        package.write(stage / name, name)
    with ZipFile(temp) as package:
      if package.namelist() != list(checks):
        raise ValueError("Archive inventory changed")
      for name, expected in checks.items():
        with package.open(name) as stream:
          if ar.digest(stream) != expected:
            raise ValueError(f"Corrupt archive entry {name}")
    digest = ar.sha(temp)
    temp.rename(output)
    with sidecar.open("x", encoding="utf-8", newline="\n") as f:
      f.write(sums({output.name: digest}))
  print("Verified", output, digest)


if __name__ == "__main__":
  os.environ["CUDA_VISIBLE_DEVICES"] = ""
  import torch
  torch.set_num_threads(1)
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument("--root", type=Path, default=Path("runs/g1_stride"))
  p.add_argument("--source", type=Path)
  p.add_argument("--audit", type=Path, default=Path("review/g1-stride/audit.json"))
  p.add_argument("--output", type=Path)
  p.add_argument("--monitor-audit", type=Path, help="Also include the matched ablation models and results")
  args = p.parse_args()
  archive(args.root, args.source or args.root.parent / "g1_foothold",
          args.audit, args.output or args.root / "G1-Stride.zip",monitor_audit=args.monitor_audit)
