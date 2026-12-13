"""Validate paired foothold checkpoints and export CPU-checked G1 policies."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import shutil
import tempfile

from tools.archive_ascent import sha
from tools.export_adaptation import validate_export

RUNS = {f"{arm}_{pair}": (pair, arm, seed) for pair, seed in (("s1", 10301), ("s2", 14929))
        for arm in ("control", "contact")}
BASES = {f"base_{pair}": f"robust_{pair}" for pair in ("s1", "s2")}
COUNTS = ("gap_samples", "gap_ticks", "wall_ticks", "wall_intervals", "first_support",
              "second_support", "visible_samples", "hidden_wall_intervals", "truncated_slots")


def origin(source, name):
  return source / "train" / BASES["base_" + RUNS[name][0]]


def validate_foothold(data, config, rows):
  """Compare the aggregate report with the sum of independently logged rollout counters."""
  mode = config["foothold"]
  budget = config["num_envs"] * config["rollout_steps"]
  if (data["schema"] != 1 or mode not in ("control", "contact") or data["mode"] != mode
      or len(rows) != config["iters"] or data["policy_samples"] != budget * len(rows)):
    raise ValueError("Incorrect foothold mode or sample budget")
  counts = COUNTS
  for row in [*rows, data]:
    if (any(type(row.get(k)) is not int or row[k] < 0 for k in counts)
        or row["gap_samples"] > (data["policy_samples"] if row is data else budget)
        or row["gap_ticks"] != 10 * row["gap_samples"] or row["visible_samples"] > row["gap_samples"]
        or row["wall_intervals"] > row["gap_samples"]
        or row.get("truncated_slots", 0) != 0 or row.get("hidden_wall_intervals", 0) > row["wall_intervals"]
        or not row["wall_intervals"] <= row["wall_ticks"] <= 10 * row["wall_intervals"]
        or not math.isfinite(row["applied_reward"]) or (mode == "control" and row["applied_reward"] != 0)):
      raise ValueError("Invalid foothold counters or reward")
  if (not data["gap_samples"] or any(sum(r[k] for r in rows) != data[k] for k in counts)
      or not math.isclose(math.fsum(r["applied_reward"] for r in rows), data["applied_reward"],
                          abs_tol=1e-6, rel_tol=1e-9)):
    raise ValueError("Foothold totals disagree with update logs")


def verify(run, initial, name, *, isolated=False):
  """Verify both native state dictionaries and every completed optimizer step count."""
  import torch
  _, arm, seed = RUNS[name]
  config = json.loads((run / "training_scan.json").read_bytes())
  ticks = list(range(0, 13, 2))
  expected = dict(foothold=arm, foothold_recipe=1, seed=seed, iters=64, start_update=0, resume_sha256=None,
                  course_weights=[.10, .10, .18, .22, .40], gap_width_m=[.18, .26], gap_vx=[.69, .93],
                  ascent="support", transport="tick", timing_recipe=2, servo="randomized", servo_recipe=1,
                  num_envs=128, rollout_steps=24, ppo_epochs=2, scan_lr=3e-5, physics_hz=500, control_hz=50,
                  sensor_delay_ms=ticks, action_delay_ms=ticks, integrator="euler", solver_iterations=100,
                  line_search_iterations=50, heading="imu_500hz", initial_actor_sha256=sha(initial / "actor_perceptive.pt"),
                  initial_critic_sha256=sha(initial / "critic_perceptive.pt"))
  for key, value in expected.items():
    if key == "foothold_recipe" and isolated:
      value = 2
    if key not in config or config[key] != value:
      raise ValueError(f"{name}: unexpected {key}")
  if config.get("isolate_decks", False) is not isolated:
    raise ValueError("Unexpected geometry")
  updates = [json.loads(row) for row in (run / "updates.jsonl").read_bytes().splitlines()]
  json.dumps(updates, allow_nan=False)
  if [r["update"] for r in updates] != list(range(1, 65)):
    raise ValueError(f"{name}: incomplete updates")
  validate_foothold(json.loads((run / "foothold.json").read_bytes()), config, updates)
  fixed = {k: v for k, v in config.items() if k not in ("iters", "start_update", "resume_sha256", "init_perceptive")}
  state = torch.load(run / "trainer.pt", map_location="cpu", weights_only=True)
  if (state["format"] != "g1.ppo" or state["version"] != 1 or state["update"] != 64
      or state["config"] != fixed or not {"python", "numpy", "torch_cpu", "torch_cuda"} <= state["rng"].keys()):
    raise ValueError(f"{name}: incompatible trainer")
  for key, lr in (("actor", 3e-5), ("critic", 5e-4)):
    weights = torch.load(run / f"{key}_perceptive.pt", map_location="cpu", weights_only=True)
    if not weights or state[key].keys() != weights.keys() or any(
        not torch.equal(v, state[key][k]) or not torch.isfinite(v).all() for k, v in weights.items()):
      raise ValueError(f"{name}: wrong {key} weights")
    opt = state[key + "_opt"]
    if (not opt["param_groups"] or any(g["lr"] != lr or not g["params"] for g in opt["param_groups"])
        or not opt["state"] or any(float(v["step"]) != 512 for v in opt["state"].values())):
      raise ValueError(f"{name}: wrong {key} optimizer budget")
  return run / "actor_perceptive.pt"


def run(root, source, checkpoints, names, *, isolated=False):
  import torch
  from tools.export_aligned import export_aligned
  torch.set_num_threads(1)
  dest = root / "models"
  if not names or len(set(names)) != len(names) or not set(names) <= RUNS.keys():
    raise ValueError("Choose distinct foothold actors")
  if any((dest / n).exists() or (dest / n).is_symlink() for n in names):
    raise FileExistsError("Refusing to overwrite existing exports")
  actors = {name: verify(root / "train" / name, origin(source, name), name, isolated=isolated) for name in names}
  dest.mkdir(parents=True, exist_ok=True)
  with tempfile.TemporaryDirectory(dir=dest) as tmp:
    stage = Path(tmp)
    base = Path("unified_flagship_g1/actor_loco4d.pt")
    (stage / base).parent.mkdir()
    shutil.copyfile(checkpoints / base, stage / base)
    (stage / "perceptive_g1").mkdir()
    for name, actor in actors.items():
      shutil.copyfile(actor, stage / "perceptive_g1/actor_perceptive.pt")
      export_aligned(stage, stage / name, full_precision=True)
      print(name, *validate_export(stage / name, actor), flush=True)
    for name in actors:
      (stage / name).rename(dest / name)


if __name__ == "__main__":
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument("--root", type=Path, default=Path("runs/g1_foothold"))
  p.add_argument("--source", type=Path, default=Path("runs/g1_adaptation"))
  p.add_argument("--checkpoint-root", type=Path, required=True)
  p.add_argument("--actors", nargs="+", choices=RUNS)
  p.add_argument("--isolated", action="store_true")
  args = p.parse_args()
  names = args.actors or list(RUNS)
  run(args.root, args.source, args.checkpoint_root.expanduser(), names, isolated=args.isolated)
