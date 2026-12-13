"""Paired, deterministic-policy mjlab trials for 997-input perceptive PPO checkpoints."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import torch

from perception_training import CausalScan, FootSupport, valid_rays
from rollout_boundary import advance_history, delayed_action


TERRAINS = ("flat", "stairs_up", "stairs_dn", "gaps_stones")


def summarize(rows):
  def total(name):
    return sum(row[name] for row in rows)

  n = len(rows)
  contacts = total("loaded")
  touchdowns = total("touchdown")
  return {
    "episodes": n, "survived": total("survived"), "completed": total("completed"),
    "progress_m": total("progress_m") / n,
    "abs_speed_error_m_s": total("speed_error_sum") / total("ticks"),
    "slip_speed_m_s": total("slip_speed") / contacts if contacts else None,
    "side_per_1k": 1000 * total("side") / total("ticks"),
    "missed_per_1k": 1000 * total("missed") / total("ticks"),
    "touchdown": touchdowns, "unstable_touchdown": total("unstable_touchdown"),
  }


@torch.no_grad()
def rollout(env, actor, seed, steps, profile):
  from mjlab.utils.lab_api.math import quat_apply_inverse
  from perceptive_wbc import compute_perceptive_reward_and_done, distances_to_height_scan

  device, n = env.device, env.num_envs
  robot = env.scene["robot"]
  feet = [robot.body_names.index(f"{s}_ankle_roll_link") for s in ("left", "right")]
  torso = robot.body_names.index("torso_link")
  load = env.scene["foot_load"]
  if load.primary_names != [robot.body_names[i] for i in feet]:
    raise ValueError("Unexpected foot contact order")
  obs, _ = env.reset(seed=seed)
  start = robot.data.root_link_pos_w.clone()
  heading = robot.data.root_link_quat_w.clone()
  terrain = env.scene.terrain.terrain_types
  command = torch.zeros((n, 4), device=device)
  command[:, 0].uniform_(0.60, 0.90)
  command[:, 3] = 0.73
  delay = torch.randint(0, 3, (n,), device=device)
  scan = CausalScan(n, device)
  scan.reset(torch.arange(n, device=device), fixed_delay=2 if profile == "degraded" else 0)
  contacts = FootSupport(n, device)
  history = obs["actor"].unsqueeze(1).repeat(1, 10, 1)
  p1 = torch.zeros((n, 29), device=device)
  p2 = torch.zeros_like(p1)
  empty = torch.empty(0, device=device, dtype=torch.long)
  alive = torch.ones(n, device=device, dtype=torch.bool)
  progress = torch.zeros(n, device=device)
  stats = {k: torch.zeros(n, device=device) for k in (
    "ticks", "speed_error_sum", "loaded", "slip_speed", "touchdown", "unstable_touchdown", "side", "missed",
  )}
  initial_state = hashlib.sha256()
  for tensor in (start, heading, history, terrain, command, delay, scan.delay, torch.cuda.get_rng_state(device)):
    initial_state.update(tensor.cpu().contiguous().numpy().tobytes())
  for _ in range(steps):
    distances = env.scene["height_scan"].data.distances
    clean, valid = distances_to_height_scan(distances), valid_rays(distances)
    heights = (scan.corrupt(clean, valid, dropout=0.08, occlusion=0.12)
               if profile == "degraded" else scan.push(clean, valid))
    action = torch.where(alive[:, None], actor.mean_action(history, command, heights), 0.0)
    obs, _, term, trunc, _ = env.step(delayed_action(action, p1, p2, delay))
    post = env.scene["height_scan"].data.distances
    _, fell = compute_perceptive_reward_and_done(
      robot, torch.where(valid_rays(post), distances_to_height_scan(post), 0.0),
      command, action, p1, p2, *feet, torso, env.scene.env_origins[:, 2],
    )
    _, events = contacts.observe(
      load.data.force, robot.data.body_link_lin_vel_w[:, feet], robot.data.body_link_pos_w[:, feet, 2],
    )
    for name, values in events.items():
      stats[name] += torch.where(alive, values.sum(1), 0.0)
    displacement = quat_apply_inverse(heading, robot.data.root_link_pos_w - start)[:, 0]
    vx = quat_apply_inverse(heading, robot.data.root_link_lin_vel_w)[:, 0]
    stats["ticks"] += alive
    stats["speed_error_sum"] += torch.where(alive, (vx - command[:, 0]).abs(), 0.0)
    progress = torch.where(alive, displacement, progress)
    alive &= ~(term | trunc | fell)
    history, p1, p2 = advance_history(history, obs["actor"], action, p1, empty)

  complete = alive & (progress >= 0.5 * steps * env.step_dt * command[:, 0])
  stats.update(progress_m=progress, survived=alive, completed=complete, command=command[:, 0],
               actuator_delay_steps=delay, terrain=terrain)
  series = {key: value.tolist() for key, value in stats.items()}
  rows = [{k: values[i] for k, values in series.items()} for i in range(n)]
  for row in rows:
    row["terrain"] = TERRAINS[row["terrain"]]
  return {
    "initial_state_sha256": initial_state.hexdigest(), "summary": summarize(rows),
    "terrain": {t: summarize(group) for t in TERRAINS if (group := [r for r in rows if r["terrain"] == t])},
    "episodes": rows,
  }


def evaluate(args):
  from perceptive_wbc import (
    PerceptiveResidualLoco4DActor, build_base_flagship_actor, create_perceptive_terrain_env,
  )

  if args.output.exists() or args.output.is_symlink():
    raise FileExistsError(args.output)
  if args.steps < 1 or args.steps >= 800:
    raise ValueError("Evaluation must be shorter than the 16 second timeout")
  torch.set_num_threads(1)
  env = create_perceptive_terrain_env(
    "", args.num_envs, "cuda:0", seed=args.seed, foot_contacts=True, balanced_tiles=True,
    strict_solver=args.strict_solver,
  )
  report = {
    "seed": args.seed, "steps": args.steps, "step_dt": env.step_dt,
    "iterations": env.cfg.sim.mujoco.iterations, "ls_iterations": env.cfg.sim.mujoco.ls_iterations,
    "models": {},
  }
  signatures = {}
  try:
    base = build_base_flagship_actor(args.warmstart_ckpt, env.device)
    actor = PerceptiveResidualLoco4DActor(base).to(env.device).eval()
    for path in args.actor:
      if str(path) in report["models"]:
        raise ValueError("Duplicate checkpoint")
      actor.load_state_dict(torch.load(path, map_location=env.device, weights_only=True))
      result = {"sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
      for profile in ("clean", "degraded"):
        trial = rollout(env, actor, args.seed + 1, args.steps, profile)
        digest = trial["initial_state_sha256"]
        if signatures.setdefault(profile, digest) != digest:
          raise RuntimeError(f"Unpaired start for {path}, {profile}")
        result[profile] = trial
        print(f"[trial] {path} {profile} {trial['summary']}", flush=True)
      report["models"][str(path)] = result
  finally:
    env.close()
  output = json.dumps(report, indent=2, allow_nan=False)
  with args.output.open("x", encoding="utf-8") as fp:
    fp.write(output + "\n")


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--warmstart-ckpt", type=Path, required=True)
  parser.add_argument("--actor", type=Path, nargs="+", required=True)
  parser.add_argument("--seed", type=int, required=True)
  parser.add_argument("--output", type=Path, required=True)
  parser.add_argument("--num-envs", type=int, default=128)
  parser.add_argument("--steps", type=int, default=150)
  parser.add_argument("--strict-solver", action="store_true", help="Raise solver and line search iteration limits.")
  evaluate(parser.parse_args())
