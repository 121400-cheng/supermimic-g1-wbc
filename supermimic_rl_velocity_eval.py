"""Evaluate the RL Velocity checkpoint on step-response commands & compare vs Distillation."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg
from mjlab.utils.lab_api.math import quat_apply_inverse, yaw_quat
from mjlab.utils.torch import configure_torch_backends

import supermimic.tasks  # noqa: F401
from rl_velocity import RLVelocityMultiEncoderAE, make_rl_velocity_task_specs
from supermimic.runners.supermimic_runner import SuperMimicRunnerCfg, build_world_model
from supermimic.tasks.task_spec import build_actor_obs_td


def load_rl_vel(checkpoint: Path, motion: Path, device: str):
  configure_torch_backends()
  cfg = load_env_cfg("SuperMimic-MaxCoord-G1", play=True)
  cfg.scene.num_envs = 1
  cfg.observations["actor"].enable_corruption = False
  cfg.commands["motion"].motion_file = [str(motion)]
  cfg.terminations.pop("anchor_pos", None)
  cfg.terminations.pop("anchor_ori", None)
  env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg=cfg, device=device))

  runner = SuperMimicRunnerCfg(
    representation="maxcoord", actor_obs="proprio", history_length=10
  )
  wm = build_world_model(runner, env, device)
  wm.load_bundle(torch.load(checkpoint / "world_model.pt", map_location=device))
  wm.dynamics.eval()

  obs_dim = wm.representation.proprio_obs_dim(wm.num_actions)
  specs = make_rl_velocity_task_specs(wm.representation, wm.num_goals)
  actor = RLVelocityMultiEncoderAE(
    obs_dim=obs_dim,
    action_dim=wm.num_actions,
    task_specs=specs,
    slot_mix={"motion": 0.0, "velocity": 1.0},
    history_length=10,
  ).to(device)
  actor.load_state_dict(torch.load(checkpoint / "actor_rl_vel.pt", map_location=device))
  return env, wm, actor.eval()


def refresh(base):
  base.scene.write_data_to_sim()
  base.sim.forward()
  base.sim.sense()
  base.observation_manager.compute(update_history=True)


def run_step_tests(env, wm, actor):
  base = env.unwrapped
  robot = base.scene["robot"]
  motion_cmd = base.command_manager.get_term("motion")
  env_ids = torch.tensor([0], device=env.device)
  actor.set_slot_mix({"velocity": 1.0})

  commands = {
    "stand": (0.0, 0.0, 0.0),
    "forward": (0.5, 0.0, 0.0),
    "fast_forward": (1.2, 0.0, 0.0),
    "left": (0.0, 0.25, 0.0),
    "turn": (0.0, 0.0, 0.5),
    "forward_then_stop": (0.5, 0.0, 0.0),
  }
  rows = []
  outcomes = {}

  for case, command in commands.items():
    env.reset()
    motion_cmd.set_time_steps(env_ids, torch.zeros_like(env_ids))
    robot.write_root_state_to_sim(robot.data.default_root_state.clone())
    robot.write_joint_state_to_sim(
      robot.data.default_joint_pos, robot.data.default_joint_vel
    )
    refresh(base)
    obs = env.get_observations()
    context = wm.sim_context.read(base)
    history = None

    for step in range(round(5.0 / base.step_dt)):
      target = (
        (0.0, 0.0, 0.0)
        if case == "forward_then_stop" and step * base.step_dt >= 2.5
        else command
      )
      goal = torch.tensor([target], device=env.device, dtype=torch.float32)
      rep = wm.representation.represent(obs["full_state"])
      sensor = wm.representation.compute_actor_sensor(
        rep, context, sim_actor_obs=obs["actor"]
      )
      if history is None:
        history = sensor.unsqueeze(1).repeat(1, actor.history_length, 1)
      else:
        history = torch.cat((history[:, 1:], sensor.unsqueeze(1)), dim=1)

      actions = actor(build_actor_obs_td({"velocity": goal}, history))
      obs, _, done, _ = env.step(actions)
      time_s = (step + 1) * base.step_dt
      if done.item():
        outcomes[case] = {"status": "environment_reset", "time_s": time_s}
        break

      height = robot.data.root_link_pos_w[0, 2].item()
      q_yaw = yaw_quat(robot.data.root_link_quat_w)
      v_h = quat_apply_inverse(q_yaw, robot.data.root_link_lin_vel_w)[0]
      wz = robot.data.root_link_ang_vel_w[0, 2].item()
      tilt = robot.data.projected_gravity_b[0, 2].item()

      rows.append(
        dict(
          case=case,
          time_s=time_s,
          vx_cmd=target[0],
          vy_cmd=target[1],
          wz_cmd=target[2],
          vx=v_h[0].item(),
          vy=v_h[1].item(),
          wz=wz,
        )
      )
      if height < 0.35 or tilt > -0.30:
        outcomes[case] = {"status": "fell", "time_s": time_s}
        break
    else:
      outcomes[case] = {"status": "completed", "time_s": 5.0}

  for case, outcome in outcomes.items():
    if outcome["status"] == "completed":
      tail = [r for r in rows if r["case"] == case and r["time_s"] > 4.0]
      for field in ("vx", "vy", "wz"):
        outcome[f"{field}_last_second_mean"] = float(
          np.mean([r[field] for r in tail])
        )
        outcome[f"{field}_last_second_mae"] = float(
          np.mean([abs(r[field] - r[f"{field}_cmd"]) for r in tail])
        )
  return rows, outcomes


def plot_velocity(rows, outcomes, output: Path):
  cases = list(outcomes)
  fig, axes = plt.subplots(len(cases), 3, figsize=(10.5, 10.5), sharex=True)
  for case, row_axes in zip(cases, axes):
    samples = [row for row in rows if row["case"] == case]
    t = [row["time_s"] for row in samples]
    for field, ax in zip(("vx", "vy", "wz"), row_axes):
      ax.plot(t, [row[field] for row in samples], label="RL Velocity (Ours)", lw=1.6)
      ax.step(
        t,
        [row[f"{field}_cmd"] for row in samples],
        where="post",
        linestyle="--",
        color="tab:orange",
        label="Command",
      )
      ax.set_xlim(0, 5)
      ax.grid(alpha=0.25)
    row_axes[0].set_ylabel(case.replace("_", " "))
  for ax, title in zip(axes[0], ("Forward (m/s)", "Lateral (m/s)", "Yaw rate (rad/s)")):
    ax.set_title(title)
  axes[0, 0].legend(loc="best")
  fig.suptitle("SuperMimic §4.5 RL Velocity Encoder (Table A.4 + Table A.6)", y=0.995)
  fig.supxlabel("Time (s)")
  fig.tight_layout()
  fig.savefig(output, dpi=180)
  plt.close(fig)


def plot_comparison(rl_rows, distill_csv: Path, output: Path):
  if not distill_csv.exists():
    return
  with distill_csv.open() as f:
    distill_rows = [
      {k: (v if k == "case" else float(v)) for k, v in row.items()}
      for row in csv.DictReader(f)
    ]
  shared_cases = ["stand", "forward", "left", "turn", "forward_then_stop"]
  fig, axes = plt.subplots(len(shared_cases), 3, figsize=(11, 9.5), sharex=True)
  for case, row_axes in zip(shared_cases, axes):
    r_sub = [r for r in rl_rows if r["case"] == case]
    d_sub = [r for r in distill_rows if r["case"] == case]
    for field, ax in zip(("vx", "vy", "wz"), row_axes):
      ax.plot(
        [r["time_s"] for r in d_sub],
        [r[field] for r in d_sub],
        color="tab:gray",
        alpha=0.75,
        lw=1.3,
        label="Distillation (Codex)",
      )
      ax.plot(
        [r["time_s"] for r in r_sub],
        [r[field] for r in r_sub],
        color="tab:blue",
        lw=1.8,
        label="RL Velocity (§4.5 Ours)",
      )
      ax.step(
        [r["time_s"] for r in r_sub],
        [r[f"{field}_cmd"] for r in r_sub],
        where="post",
        linestyle="--",
        color="tab:orange",
        lw=1.5,
        label="Command",
      )
      ax.set_xlim(0, 5)
      ax.grid(alpha=0.25)
    row_axes[0].set_ylabel(case.replace("_", " "))
  for ax, title in zip(axes[0], ("Forward (m/s)", "Lateral (m/s)", "Yaw rate (rad/s)")):
    ax.set_title(title)
  axes[0, 0].legend(loc="best", fontsize=8)
  fig.suptitle("SuperMimic Downstream Velocity Control: RL Encoder (§4.5) vs Distillation", y=0.995)
  fig.supxlabel("Time (s)")
  fig.tight_layout()
  fig.savefig(output, dpi=180)
  plt.close(fig)


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--checkpoint", type=Path, required=True)
  parser.add_argument("--motion", type=Path, required=True)
  parser.add_argument("--output", type=Path, required=True)
  parser.add_argument(
    "--distill-csv",
    type=Path,
    default=Path(__file__).resolve().parent / "results/velocity-trained/velocity.csv",
  )
  parser.add_argument("--device", default="cuda:0")
  args = parser.parse_args()

  torch.manual_seed(43)
  env, wm, actor = load_rl_vel(args.checkpoint, args.motion, args.device)
  try:
    with torch.inference_mode():
      rows, meta = run_step_tests(env, wm, actor)
  finally:
    env.close()

  args.output.mkdir(parents=True, exist_ok=True)
  plot_velocity(rows, meta, args.output / "velocity.png")
  plot_comparison(rows, args.distill_csv, args.output.parent / "velocity-rl-vs-distill.png")

  with (args.output / "velocity.csv").open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
  summary = json.dumps(meta, indent=2)
  (args.output / "velocity.json").write_text(summary + "\n")
  print(summary)


if __name__ == "__main__":
  main()
