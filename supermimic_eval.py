"""Evaluate a local SuperMimic checkpoint in MuJoCo Warp."""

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
from mjlab.utils.torch import configure_torch_backends

import supermimic.tasks  # noqa: F401
from supermimic.representations import extract_actor_goal
from supermimic.runners.supermimic_runner import (
    SuperMimicRunnerCfg,
    build_actor,
    build_world_model,
)
from supermimic.tasks.task_spec import build_actor_obs_td


def load(args):
    configure_torch_backends()
    cfg = load_env_cfg("SuperMimic-MaxCoord-G1", play=True)
    cfg.scene.num_envs = 1
    cfg.observations["actor"].enable_corruption = False
    cfg.commands["motion"].motion_file = [str(args.motion)]
    if args.mode == "velocity":
        cfg.terminations.pop("anchor_pos", None)
        cfg.terminations.pop("anchor_ori", None)
    env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg=cfg, device=args.device))
    runner = SuperMimicRunnerCfg(
        representation="maxcoord", actor_obs="proprio", history_length=10
    )
    wm = build_world_model(runner, env, args.device)
    wm.load_bundle(torch.load(args.checkpoint / "world_model.pt", map_location=args.device))
    wm.dynamics.eval()
    actor = build_actor(runner, wm, args.device)
    actor.load_state_dict(torch.load(args.checkpoint / "actor.pt", map_location=args.device))
    return env, wm, actor.eval()


def refresh(base):
    base.scene.write_data_to_sim()
    base.sim.forward()
    base.sim.sense()
    base.observation_manager.compute(update_history=True)


def act(actor, wm, obs, context, history, task, goal):
    rep = wm.representation.represent(obs["full_state"])
    sensor = wm.representation.compute_actor_sensor(rep, context, sim_actor_obs=obs["actor"])
    if history is None:
        history = sensor.unsqueeze(1).repeat(1, actor.history_length, 1)
    else:
        history = torch.cat((history[:, 1:], sensor.unsqueeze(1)), dim=1)
    return actor(build_actor_obs_td({task: goal}, history)), history


def prediction_windows(motion, dt):
    quat = motion.root_quat_w.detach().cpu().numpy()
    w, x, y, z = quat.T
    heading = np.unwrap(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))
    speed = np.linalg.norm(motion.root_lin_vel_w.detach().cpu().numpy()[:, :2], axis=1)
    span = 32
    starts = np.arange(0, len(heading) - span - 1, span)
    average_speed = np.array([speed[i : i + span].mean() for i in starts])
    turn = np.array([np.abs(np.diff(heading[i : i + span + 1])).sum() for i in starts])
    moving = average_speed > 0.35
    straight = starts[moving & (turn < 0.12)][:12]
    turning = starts[moving & (turn > 0.35)][:12]
    if min(len(straight), len(turning)) < 4:
        raise RuntimeError(f"Too few matching windows: {len(straight)} straight, {len(turning)} turns at dt={dt}")
    return {"Straight": straight, "Turning": turning}


def predict(env, wm, actor):
    base = env.unwrapped
    motion_cmd = base.command_manager.get_term("motion")
    windows = prediction_windows(motion_cmd.motion, base.step_dt)
    actor.set_slot_mix({"motion": 1.0})
    representation = wm.representation
    position_dims = representation.num_bodies * 3
    rows = []
    terminated = []
    for segment, starts in windows.items():
        for start in starts:
            env.reset()
            motion_cmd.reset_to_frame(torch.tensor([0], device=env.device), int(start))
            refresh(base)
            obs = env.get_observations()
            context = wm.sim_context.read(base)
            aux = representation.extract_aux_state(obs["full_state"])
            rep = representation.represent(obs["full_state"])
            history = None
            for step in range(1, 33):
                goal = extract_actor_goal(obs["goal"])
                actions, history = act(actor, wm, obs, context, history, "motion", goal)
                aux, rep = wm.dynamics(rep, actions, aux, context)
                obs, _, done, _ = env.step(actions)
                if done.item():
                    terminated.append({"segment": segment, "start_frame": int(start), "step": step})
                    break
                predicted = representation.reconstruct_full_state(aux, rep)[0]
                residual = (predicted[:position_dims] - obs["full_state"][0, :position_dims]).reshape(-1, 3)
                error = residual.norm(dim=-1)
                rows.append({"segment": segment, "start_frame": int(start), "step": step,
                             "root_error_cm": error[0].item() * 100,
                             "body_error_cm": error.mean().item() * 100})
    return rows, {"control_dt_seconds": base.step_dt, "terminated_windows": terminated,
                  "attempted_windows": {key: len(value) for key, value in windows.items()}}


def velocity(env, wm, actor, start_frame):
    base = env.unwrapped
    robot = base.scene["robot"]
    motion_cmd = base.command_manager.get_term("motion")
    env_ids = torch.tensor([0], device=env.device)
    actor.set_slot_mix({"velocity": 1.0})
    commands = {"stand": (0., 0., 0.), "forward": (0.5, 0., 0.),
                "left": (0., 0.25, 0.), "turn": (0., 0., 0.5),
                "forward_then_stop": (0.5, 0., 0.)}
    rows = []
    outcomes = {}
    for case, command in commands.items():
        env.reset()
        if start_frame is None:
            motion_cmd.set_time_steps(env_ids, torch.zeros_like(env_ids))
            robot.write_root_state_to_sim(robot.data.default_root_state.clone())
            robot.write_joint_state_to_sim(robot.data.default_joint_pos, robot.data.default_joint_vel)
        else:
            motion_cmd.reset_to_frame(env_ids, start_frame)
        refresh(base)
        obs = env.get_observations()
        context = wm.sim_context.read(base)
        history = None
        for step in range(round(5 / base.step_dt)):
            target = (0., 0., 0.) if case == "forward_then_stop" and step * base.step_dt >= 2.5 else command
            goal = torch.tensor([target], device=env.device)
            actions, history = act(actor, wm, obs, context, history, "velocity", goal)
            obs, _, done, _ = env.step(actions)
            time_s = (step + 1) * base.step_dt
            if done.item():
                outcomes[case] = {"status": "environment_reset", "time_s": time_s}
                break
            height = robot.data.root_link_pos_w[0, 2].item()
            actual = [*robot.data.root_link_lin_vel_b[0, :2].tolist(), robot.data.root_link_ang_vel_b[0, 2].item()]
            tilt = robot.data.projected_gravity_b[0, 2].item()
            rows.append(dict(case=case, time_s=time_s, vx_cmd=target[0],
                             vy_cmd=target[1], wz_cmd=target[2], vx=actual[0], vy=actual[1], wz=actual[2]))
            if height < 0.35 or tilt > -0.30:
                outcomes[case] = {"status": "fell", "time_s": time_s}
                break
        else:
            outcomes[case] = {"status": "completed", "time_s": 5.0}
    return rows, outcomes


def plot_prediction(rows, meta, output):
    figure, axes = plt.subplots(1, 2, figsize=(9.4, 3.9), sharex=True)
    meta["means_cm"] = {}
    for segment in meta["attempted_windows"]:
        meta["means_cm"][segment] = {}
        for ax, field, title in zip(axes, ("root_error_cm", "body_error_cm"),
                                    ("Root position", "Mean position across 14 bodies")):
            points = {step: [row[field] for row in rows if row["segment"] == segment and row["step"] == step]
                      for step in range(1, 33)}
            points = {step: values for step, values in points.items() if values}
            ax.plot(list(points), [np.mean(values) for values in points.values()], label=segment)
            ax.set(title=title, xlabel="Prediction horizon (control steps)", ylabel="Mean error (cm)", xticks=[1, 8, 16, 24, 32])
            ax.grid(alpha=0.25)
            meta["means_cm"][segment][field] = {step: {"mean": float(np.mean(points[step])), "n": len(points[step])}
                                                for step in (1, 8, 32) if step in points}
    axes[0].legend()
    figure.suptitle("SuperMimic on walk1_subject1 | same actions in MuJoCo and the world model")
    figure.tight_layout()
    figure.savefig(output, dpi=180)
    plt.close(figure)


def plot_velocity(rows, outcomes, output):
    cases = list(outcomes)
    fig, axes = plt.subplots(len(cases), 3, figsize=(10, 9), sharex=True)
    for case, row_axes in zip(cases, axes):
        samples = [row for row in rows if row["case"] == case]
        time = [row["time_s"] for row in samples]
        outcome = outcomes[case]
        for field, ax in zip(("vx", "vy", "wz"), row_axes):
            ax.plot(time, [row[field] for row in samples], label="Actual")
            ax.step(time, [row[f"{field}_cmd"] for row in samples], where="post", linestyle="--", label="Command")
            ax.set_xlim(0, 5)
            ax.grid(alpha=0.25)
            if outcome["status"] == "completed":
                tail = [row for row in samples if row["time_s"] > 4]
                outcome[f"{field}_last_second_mean"] = float(np.mean([r[field] for r in tail]))
                outcome[f"{field}_last_second_mae"] = float(np.mean([abs(r[field] - r[f"{field}_cmd"]) for r in tail]))
            else:
                ax.axvline(outcome["time_s"], color="firebrick", alpha=0.65, linewidth=1)
        row_axes[0].set_ylabel(case.replace("_", " "))
    for ax, title in zip(axes[0], ("Forward (m/s)", "Lateral (m/s)", "Yaw rate (rad/s)")):
        ax.set_title(title)
    axes[0, 0].legend(loc="best")
    fig.supxlabel("Time (s)")
    fig.tight_layout()
    fig.savefig(output, dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prediction", "velocity"))
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--motion", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--start-frame", type=int, help="Velocity test initial reference frame instead of standing")
    args = parser.parse_args()
    torch.manual_seed(43)
    env, wm, actor = load(args)
    try:
        with torch.inference_mode():
            if args.mode == "prediction":
                rows, meta = predict(env, wm, actor)
                plot = plot_prediction
            else:
                rows, meta = velocity(env, wm, actor, args.start_frame)
                plot = plot_velocity
    finally:
        env.close()
    args.output.mkdir(parents=True, exist_ok=True)
    plot(rows, meta, args.output / f"{args.mode}.png")
    if rows:
        with (args.output / f"{args.mode}.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    summary = json.dumps(meta, indent=2)
    (args.output / f"{args.mode}.json").write_text(summary + "\n")
    print(summary)


if __name__ == "__main__":
    main()
