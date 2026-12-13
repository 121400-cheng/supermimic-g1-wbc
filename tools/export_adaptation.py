"""Validate the four paired servo runs and export CPU-checked, full precision policies."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import tempfile

from tools.archive_ascent import sha

RUNS = {f"{arm}_{pair}": (pair, servo, seed) for pair, seed in (("s1", 6329), ("s2", 9721))
        for arm, servo in (("control", "nominal"), ("robust", "randomized"))}


def origin(source, name):
  return source / "train" / f"timed_{RUNS[name][0]}"


def verify(run, initial, name):
  """Check the training recipe, initial pair, optimizer budgets and final trainer."""
  import torch
  _, servo, seed = RUNS[name]
  config = json.loads((run / "training_scan.json").read_bytes())
  expected = dict(seed=seed, start_update=0, iters=64, resume_sha256=None, ppo_epochs=2, scan_lr=3e-5,
                  transport="tick", servo=servo, servo_recipe=1, ascent="support", timing_recipe=2, integrator="euler",
                  sensor_delay_ms=list(range(0, 13, 2)), action_delay_ms=list(range(0, 13, 2)),
                  solver_iterations=100, line_search_iterations=50, num_envs=128, rollout_steps=24,
                  physics_hz=500, control_hz=50, heading="imu_500hz",
                  initial_actor_sha256=sha(initial / "actor_perceptive.pt"),
                  initial_critic_sha256=sha(initial / "critic_perceptive.pt"))
  for k, value in expected.items():
    if k not in config or config[k] != value:
      raise ValueError(f"{name}: unexpected {k}")
  updates = [json.loads(line) for line in (run / "updates.jsonl").read_bytes().splitlines()]
  json.dumps(updates, allow_nan=False)
  if [r["update"] for r in updates] != list(range(1, 65)):
    raise ValueError(f"{name}: incomplete or discontinuous updates")
  state = torch.load(run / "trainer.pt", map_location="cpu", weights_only=True)
  fixed = {k: v for k, v in config.items() if k not in ("iters", "init_perceptive", "start_update", "resume_sha256")}
  if (state["format"] != "g1.ppo" or state["version"] != 1 or state["update"] != 64
      or state["config"] != fixed or not {"python", "numpy", "torch_cpu", "torch_cuda"} <= state["rng"].keys()):
    raise ValueError(f"{name}: incompatible trainer state")
  for key, lr in (("actor", 3e-5), ("critic", 5e-4)):
    weights = torch.load(run / f"{key}_perceptive.pt", map_location="cpu", weights_only=True)
    if not weights or weights.keys() != state[key].keys() or any(
        not torch.equal(t, state[key][k]) or not torch.isfinite(t).all() for k, t in weights.items()):
      raise ValueError(f"{name}: inconsistent native {key} weights")
    opt = state[key + "_opt"]
    if (not opt["param_groups"] or any(g["lr"] != lr or not g["params"] for g in opt["param_groups"])
        or not opt["state"] or any(float(v["step"]) != 512 for v in opt["state"].values())):
      raise ValueError(f"{name}: unexpected {key} optimizer steps or learning rate")
  return run / "actor_perceptive.pt"


def validate_export(folder, actor):
  import onnx
  from tools.export_aligned import MAX_ABS_ERROR
  manifest = json.loads((folder / "manifest.json").read_bytes())
  policy = manifest["models"]["perceptive"]
  checks = manifest["checks"]
  model = onnx.load(str(folder / "perceptive.onnx"), load_external_data=False)
  meta = {p.key: p.value for p in model.metadata_props}
  if (policy["input_dim"] != 997 or not manifest["control_metadata"]["full_precision"]
      or meta.get("source_checkpoint_sha256") != policy["checkpoint_sha256"]
      or policy["checkpoint_sha256"] != sha(actor) or policy["sha256"] != sha(folder / "perceptive.onnx")
      or [r["case"] for r in checks] != ["flat", "partial_gate", "step", "gap", "outlier_history"]
      or any(not 0 <= r["perceptive"]["actor_vs_ort_max_abs"] <= MAX_ABS_ERROR for r in checks)):
    raise ValueError("Invalid full precision perceptive export or CPU parity checks")
  return policy["sha256"], max(r["perceptive"]["actor_vs_ort_max_abs"] for r in checks)


def run(root, source, checkpoints, names):
  import torch
  from tools.export_aligned import export_aligned
  torch.set_num_threads(1)
  dest = root / "models"
  if not names or len(set(names)) != len(names) or not set(names) <= RUNS.keys():
    raise ValueError("Choose distinct adaptation actors")
  if any((dest / n).exists() or (dest / n).is_symlink() for n in names):
    raise FileExistsError("Choose actors without existing exports")
  dest.mkdir(parents=True, exist_ok=True)
  with tempfile.TemporaryDirectory(dir=dest) as tmp:
    work = Path(tmp)
    base = Path("unified_flagship_g1/actor_loco4d.pt")
    (work / base).parent.mkdir()
    shutil.copyfile(checkpoints / base, work / base)
    (work / "perceptive_g1").mkdir()
    for name in names:
      actor = verify(root / "train" / name, origin(source, name), name)
      shutil.copyfile(actor, work / "perceptive_g1/actor_perceptive.pt")
      export_aligned(work, work / name, full_precision=True)
      digest, error = validate_export(work / name, actor)
      (work / name).rename(dest / name)
      print(name, digest, error, flush=True)


if __name__ == "__main__":
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument("--root", type=Path, default=Path("runs/g1_adaptation"))
  p.add_argument("--source", type=Path, default=Path("runs/g1_alignment"))
  p.add_argument("--checkpoint-root", type=Path, required=True)
  p.add_argument("--actors", nargs="+", choices=RUNS, default=list(RUNS))
  args = p.parse_args()
  run(args.root, args.source, args.checkpoint_root.expanduser(), args.actors)
