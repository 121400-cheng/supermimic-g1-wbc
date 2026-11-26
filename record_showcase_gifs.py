"""Render two 10-second (25 fps, 250 frames) showcase GIFs (+ MP4s) with 32-step World-Model Ghost & HUD:
1. results/gifs/omnidirectional_velocity_control.gif:
   Stand -> Fast Run (+1.2 m/s) -> Lateral Crab-Walk (+0.35 m/s, zero ref data!) -> Spin (+1.0 rad/s) -> Stop
2. results/gifs/acrobatic_5skill_wm_ghost.gif:
   Act 1: fallAndGetUp3 (Floor roll & hands-and-feet recovery) + Act 2: jumps1 (Ballistic jumps)
"""

from __future__ import annotations

import glob
from pathlib import Path

import mediapy as media
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg
from mjlab.utils.lab_api.math import quat_apply_inverse, yaw_quat
from mjlab.utils.torch import configure_torch_backends
from mjlab.viewer.offscreen_renderer import OffscreenRenderer
from mjlab.viewer.viewer_config import ViewerConfig

import supermimic.tasks  # noqa: F401
from rl_velocity import RLVelocityMultiEncoderAE, make_rl_velocity_task_specs
from supermimic.representations import extract_actor_goal
from supermimic.runners.supermimic_runner import SuperMimicRunnerCfg, build_world_model
from supermimic.scripts.viewers import create_wm_vis_model
from supermimic.tasks.task_spec import build_actor_obs_td

WIDTH, HEIGHT = 680, 420
WM_HORIZON = 32


def build_sim_and_renderer(motions: list[str], azimuth: float, distance: float, elevation: float, drop_anchor_term: bool, device: str):
  configure_torch_backends()
  cfg = load_env_cfg("SuperMimic-MaxCoord-G1", play=True)
  cfg.scene.num_envs = 1
  cfg.observations["actor"].enable_corruption = False
  cfg.commands["motion"].motion_file = motions
  if drop_anchor_term:
    cfg.terminations.pop("anchor_pos", None)
    cfg.terminations.pop("anchor_ori", None)

  env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg=cfg, device=device))
  base = env.unwrapped

  vcfg = ViewerConfig(
    origin_type=ViewerConfig.OriginType.ASSET_BODY,
    entity_name="robot",
    body_name="torso_link",
    distance=distance,
    elevation=elevation,
    azimuth=azimuth,
    fovy=52.0,
    width=WIDTH,
    height=HEIGHT,
    enable_shadows=True,
  )
  renderer = OffscreenRenderer(
    model=base.sim.mj_model,
    cfg=vcfg,
    scene=base.scene,
  )
  renderer.initialize()
  return env, renderer


def load_unified_model(env, ckpt_dir: Path, device: str):
  runner = SuperMimicRunnerCfg(
    representation="maxcoord", actor_obs="proprio", history_length=10
  )
  wm = build_world_model(runner, env, device)
  wm.load_bundle(torch.load(ckpt_dir / "world_model.pt", map_location=device))
  wm.dynamics.eval()

  obs_dim = wm.representation.proprio_obs_dim(wm.num_actions)
  specs = make_rl_velocity_task_specs(wm.representation, wm.num_goals)
  actor = RLVelocityMultiEncoderAE(
    obs_dim=obs_dim,
    action_dim=wm.num_actions,
    task_specs=specs,
    slot_mix={"motion": 1.0, "velocity": 0.0},
    history_length=10,
  ).to(device)
  actor.load_state_dict(torch.load(ckpt_dir / "actor_rl_vel.pt", map_location=device))
  actor.eval()

  wm_vis_model = create_wm_vis_model(env.unwrapped.sim.mj_model)
  motion_cmd = env.unwrapped.command_manager.get_term("motion")
  mj_body_ids = motion_cmd.robot.indexing.body_ids[motion_cmd.body_indexes].cpu().numpy()
  tracked_set = set(mj_body_ids.tolist())
  for geom_id in range(wm_vis_model.ngeom):
    if wm_vis_model.geom_bodyid[geom_id] not in tracked_set:
      wm_vis_model.geom_rgba[geom_id, 3] = 0
    else:
      wm_vis_model.geom_rgba[geom_id, 0:4] = [0.42, 0.48, 0.95, 0.55]

  return wm, actor, wm_vis_model, mj_body_ids


def advance_hist(hist: torch.Tensor | None, sensor: torch.Tensor) -> torch.Tensor:
  if hist is None:
    return sensor.unsqueeze(1).repeat(1, 10, 1)
  return torch.cat([hist[:, 1:], sensor.unsqueeze(1)], dim=1)


def draw_hud(frame: np.ndarray, title: str, subtitle: str, lines: list[tuple[str, tuple[int, int, int]]]) -> np.ndarray:
  img = Image.fromarray(frame).convert("RGBA")
  overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
  draw = ImageDraw.Draw(overlay)

  box_h = 54 + 20 * len(lines)
  draw.rounded_rectangle((12, 12, 415, 12 + box_h), radius=8, fill=(15, 20, 30, 190), outline=(90, 120, 220, 180), width=1)

  f_title = ImageFont.load_default(size=15)
  f_sub = ImageFont.load_default(size=13)
  f_mono = ImageFont.load_default(size=13)

  draw.text((22, 19), title, fill=(255, 255, 255, 255), font=f_title)
  draw.text((22, 39), subtitle, fill=(170, 200, 255, 255), font=f_sub)
  y = 60
  for text, col in lines:
    draw.text((22, y), text, fill=(*col, 255), font=f_mono)
    y += 20

  # Bottom-right legend pill for purple WM ghost
  draw.rounded_rectangle((WIDTH - 265, HEIGHT - 36, WIDTH - 12, HEIGHT - 10), radius=6, fill=(20, 24, 42, 185))
  draw.ellipse((WIDTH - 255, HEIGHT - 28, WIDTH - 243, HEIGHT - 16), fill=(115, 130, 245, 230))
  draw.text((WIDTH - 236, HEIGHT - 30), "32-Step World-Model Ghost", fill=(220, 228, 255, 255), font=f_sub)

  out = Image.alpha_composite(img, overlay).convert("RGB")
  return np.asarray(out)


def save_gif_and_mp4(frames: list[np.ndarray], gif_path: Path, mp4_path: Path, fps: int = 25) -> None:
  gif_path.parent.mkdir(parents=True, exist_ok=True)
  media.write_video(str(mp4_path), frames, fps=fps)
  pil_frames = [
    Image.fromarray(f)
    .resize((600, 370), Image.Resampling.LANCZOS)
    .quantize(colors=96, method=Image.Quantize.FASTOCTREE)
    for f in frames
  ]
  pil_frames[0].save(
    str(gif_path),
    save_all=True,
    append_images=pil_frames[1:],
    duration=int(1000 / fps),
    loop=0,
    optimize=True,
  )
  print(f"[SAVED] {gif_path} ({gif_path.stat().st_size / (1024*1024):.2f} MB) & {mp4_path}")


def record_gif1_velocity(ckpt_dir: Path, walk_npz: str, out_dir: Path, device: str) -> None:
  print("=== Recording GIF 1: 10s Omnidirectional RL Velocity Showcase ===")
  env, renderer = build_sim_and_renderer(
    [walk_npz], azimuth=142.0, distance=2.65, elevation=-13.0, drop_anchor_term=True, device=device
  )
  wm, actor, wm_vis_model, mj_body_ids = load_unified_model(env, ckpt_dir, device)
  actor.set_slot_mix({"motion": 0.0, "velocity": 1.0})

  base = env.unwrapped
  robot = base.scene["robot"]
  motion_cmd = base.command_manager.get_term("motion")
  env_ids = torch.tensor([0], device=device)

  env.reset()
  motion_cmd.set_time_steps(env_ids, torch.zeros_like(env_ids))
  robot.write_root_state_to_sim(robot.data.default_root_state.clone())
  robot.write_joint_state_to_sim(robot.data.default_joint_pos, robot.data.default_joint_vel)
  base.scene.write_data_to_sim()
  base.sim.forward()
  base.sim.sense()
  base.observation_manager.compute(update_history=True)

  sim_ctx = wm.sim_context.read(base)
  gt_hist = None
  wm_hist = None
  wm_aux = None
  wm_rep = None
  wm_last_act = torch.zeros((1, wm.num_actions), device=device)
  B = wm.representation.num_bodies

  frames: list[np.ndarray] = []

  def schedule_cmd(t_sec: float) -> tuple[str, tuple[float, float, float]]:
    if t_sec < 1.2:
      return "1/5 QUIET STAND", (0.0, 0.0, 0.0)
    if t_sec < 4.0:
      return "2/5 FAST RUN (+1.2 m/s)", (1.20, 0.0, 0.0)
    if t_sec < 7.2:
      return "3/5 LATERAL CRAB-WALK (Zero Ref Data!)", (0.0, 0.35, 0.0)
    if t_sec < 8.8:
      return "4/5 IN-PLACE SPIN (+1.0 rad/s)", (0.0, 0.0, 1.00)
    return "5/5 BRAKE TO STAND (0.0 m/s)", (0.0, 0.0, 0.0)

  try:
    with torch.inference_mode():
      for step in range(500):  # 500 * 0.02s = 10.0s
        t_sec = step * base.step_dt
        phase_label, target_tuple = schedule_cmd(t_sec)
        goal = torch.tensor([target_tuple], device=device, dtype=torch.float32)

        obs = env.get_observations()
        gt_states = obs["full_state"]
        if wm_aux is None or (step % WM_HORIZON == 0):
          wm_aux = wm.representation.extract_aux_state(gt_states)
          wm_rep = wm.representation.represent(gt_states)
          wm_hist = gt_hist.clone() if gt_hist is not None else None

        gt_rep = wm.representation.represent(gt_states)
        gt_sensor = wm.representation.compute_actor_sensor(gt_rep, sim_ctx, sim_actor_obs=obs["actor"])
        gt_hist = advance_hist(gt_hist, gt_sensor)
        act = actor(build_actor_obs_td({"velocity": goal}, gt_hist))
        env.step(act)

        # Step closed-loop World-Model Ghost
        wm_sensor = wm.representation.compute_actor_sensor(
          wm_rep, sim_ctx, aux_state=wm_aux,
          joint_state=wm.representation.joint_state(wm_rep), last_action=wm_last_act
        )
        wm_hist = advance_hist(wm_hist, wm_sensor)
        wm_act = actor(build_actor_obs_td({"velocity": goal}, wm_hist))
        wm_aux, wm_rep = wm.dynamics(wm_rep, wm_act, wm_aux, sim_ctx)
        wm_last_act = wm_act.clone()

        if step % 2 == 0:  # 25 fps -> 250 frames
          full_wm = wm.representation.reconstruct_full_state(wm_aux, wm_rep)[0]
          wm_xpos = full_wm[: B * 3].reshape(B, 3).cpu().numpy()
          wm_xquat = full_wm[B * 3 : B * 7].reshape(B, 4).cpu().numpy()

          def _ghost_cb(viz, xp=wm_xpos, xq=wm_xquat):
            viz.add_ghost_bodies(
              model=wm_vis_model, body_ids=mj_body_ids, body_xpos=xp, body_xquat=xq, label="wm"
            )

          renderer.update(base.sim.data, debug_vis_callback=_ghost_cb)
          raw_img = renderer.render()

          q_yaw = yaw_quat(robot.data.root_link_quat_w)
          v_h = quat_apply_inverse(q_yaw, robot.data.root_link_lin_vel_w)[0]
          wz = robot.data.root_link_ang_vel_w[0, 2].item()
          h_step = (step % WM_HORIZON) + 1

          hud_lines = [
            (f"Cmd [vx, vy, wz]: [{target_tuple[0]:+5.2f}, {target_tuple[1]:+5.2f}, {target_tuple[2]:+5.2f}]", (255, 195, 90)),
            (f"Act [vx, vy, wz]: [{v_h[0].item():+5.2f}, {v_h[1].item():+5.2f}, {wz:+5.2f}]", (110, 245, 165)),
            (f"Time: {t_sec:4.1f}s / 10.0s  |  WM Horizon: {h_step:2d}/{WM_HORIZON}", (205, 215, 235)),
          ]
          frames.append(
            draw_hud(raw_img, "SuperMimic Sec.6 Omnidirectional RL Control", phase_label, hud_lines)
          )
  finally:
    renderer.close()
    env.close()

  save_gif_and_mp4(
    frames,
    out_dir / "omnidirectional_velocity_control.gif",
    out_dir / "omnidirectional_velocity_control.mp4",
    fps=25,
  )


def record_gif2_acrobatics(ckpt_dir: Path, motions_glob: str, out_dir: Path, device: str) -> None:
  print("=== Recording GIF 2: 10s Acrobatic Motion Tracking + WM Ghost ===")
  files = sorted(glob.glob(motions_glob))
  env, renderer = build_sim_and_renderer(
    files, azimuth=130.0, distance=2.75, elevation=-10.0, drop_anchor_term=False, device=device
  )
  wm, actor, wm_vis_model, mj_body_ids = load_unified_model(env, ckpt_dir, device)
  actor.set_slot_mix({"motion": 1.0, "velocity": 0.0})

  base = env.unwrapped
  motion_cmd = base.command_manager.get_term("motion")
  motion = motion_cmd.motion
  ends = motion.motion_ends.tolist()
  starts = [0] + ends[:-1]
  names = [Path(f).stem for f in files]
  B = wm.representation.num_bodies
  env_ids = torch.tensor([0], device=device)

  # Find dramatic floor-recovery window in fallAndGetUp3_subject1 (276 steps = 5.52s)
  fg_idx = names.index("fallAndGetUp3_subject1")
  fg_s, fg_e = starts[fg_idx], ends[fg_idx]
  fg_z = motion.root_pos_w[fg_s:fg_e, 2].cpu().numpy()
  min_z_local = int(np.argmin(fg_z))
  fg_start_frame = fg_s + max(0, min(min_z_local - 30, (fg_e - fg_s) - 285))

  # Find highest ballistic jump window in jumps1_subject1 (224 steps = 4.48s)
  jp_idx = names.index("jumps1_subject1")
  jp_s, jp_e = starts[jp_idx], ends[jp_idx]
  jp_z = motion.root_pos_w[jp_s:jp_e, 2].cpu().numpy()
  max_z_local = int(np.argmax(jp_z))
  jp_start_frame = jp_s + max(0, min(max_z_local - 90, (jp_e - jp_s) - 235))

  segments = [
    ("Act 1/2: Floor Fall & Recovery (fallAndGetUp3)", fg_start_frame, 276),
    ("Act 2/2: Ballistic Jumps & Landings (jumps1)", jp_start_frame, 224),
  ]

  frames: list[np.ndarray] = []
  global_step = 0

  try:
    with torch.inference_mode():
      for seg_label, s_frame, n_steps in segments:
        env.reset()
        motion_cmd.reset_to_frame(env_ids, int(s_frame))
        base.scene.write_data_to_sim()
        base.sim.forward()
        base.sim.sense()
        base.observation_manager.compute(update_history=True)

        sim_ctx = wm.sim_context.read(base)
        gt_hist = None
        wm_hist = None
        wm_aux = None
        wm_rep = None
        wm_last_act = torch.zeros((1, wm.num_actions), device=device)

        for local_step in range(n_steps):
          obs = env.get_observations()
          gt_states, gt_goals = obs["full_state"], obs["goal"]
          wm_m_times = motion_cmd.time_steps.clone()

          if wm_aux is None or (local_step % WM_HORIZON == 0):
            wm_aux = wm.representation.extract_aux_state(gt_states)
            wm_rep = wm.representation.represent(gt_states)
            wm_hist = gt_hist.clone() if gt_hist is not None else None

          gt_rep = wm.representation.represent(gt_states)
          gt_sensor = wm.representation.compute_actor_sensor(gt_rep, sim_ctx, sim_actor_obs=obs["actor"])
          gt_hist = advance_hist(gt_hist, gt_sensor)
          m_goal = extract_actor_goal(gt_goals)
          act = actor(build_actor_obs_td({"motion": m_goal}, gt_hist))
          env.step(act)

          # Closed-loop World-Model Ghost rollout
          wm_goal_full, _ = wm.representation.compute_wm_goal(motion, wm_m_times, wm_aux)
          wm_m_goal = extract_actor_goal(wm_goal_full)
          wm_sensor = wm.representation.compute_actor_sensor(
            wm_rep, sim_ctx, aux_state=wm_aux,
            joint_state=wm.representation.joint_state(wm_rep), last_action=wm_last_act
          )
          wm_hist = advance_hist(wm_hist, wm_sensor)
          wm_act = actor(build_actor_obs_td({"motion": wm_m_goal}, wm_hist))
          wm_aux, wm_rep = wm.dynamics(wm_rep, wm_act, wm_aux, sim_ctx)
          wm_last_act = wm_act.clone()

          if global_step % 2 == 0:
            full_wm = wm.representation.reconstruct_full_state(wm_aux, wm_rep)[0]
            wm_xpos = full_wm[: B * 3].reshape(B, 3).cpu().numpy()
            wm_xquat = full_wm[B * 3 : B * 7].reshape(B, 4).cpu().numpy()

            def _ghost_cb(viz, xp=wm_xpos, xq=wm_xquat):
              viz.add_ghost_bodies(
                model=wm_vis_model, body_ids=mj_body_ids, body_xpos=xp, body_xquat=xq, label="wm"
              )

            renderer.update(base.sim.data, debug_vis_callback=_ghost_cb)
            raw_img = renderer.render()

            err_cm = float(motion_cmd.metrics["error_body_pos"][0].item()) * 100.0
            h_step = (local_step % WM_HORIZON) + 1
            t_sec = global_step * base.step_dt
            hud_lines = [
              (f"14-Body Tracking Error:  {err_cm:4.2f} cm", (110, 245, 165)),
              (f"WM Closed-Loop Rollout:  step {h_step:2d} / {WM_HORIZON}", (180, 190, 255)),
              (f"Time: {t_sec:4.1f}s / 10.0s  |  Single Shared Model", (210, 218, 235)),
            ]
            frames.append(
              draw_hud(raw_img, "SuperMimic Multi-Skill Whole-Body Tracking", seg_label, hud_lines)
            )
          global_step += 1
  finally:
    renderer.close()
    env.close()

  save_gif_and_mp4(
    frames,
    out_dir / "acrobatic_5skill_wm_ghost.gif",
    out_dir / "acrobatic_5skill_wm_ghost.mp4",
    fps=25,
  )


def main() -> None:
  import argparse

  repo_root = Path(__file__).resolve().parent
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument(
    "--checkpoint",
    type=Path,
    default=Path("logs/SuperMimic-MaxCoord-G1/joint_motion_vel_g1"),
  )
  parser.add_argument(
    "--walk-motion",
    type=str,
    default="motions/multi/walk1_subject1.npz",
  )
  parser.add_argument(
    "--motions",
    type=str,
    default="motions/multi/*.npz",
  )
  parser.add_argument(
    "--output-dir",
    type=Path,
    default=repo_root / "results/gifs",
  )
  parser.add_argument("--device", type=str, default="cuda:0")
  args = parser.parse_args()

  record_gif1_velocity(args.checkpoint, args.walk_motion, args.output_dir, args.device)
  record_gif2_acrobatics(args.checkpoint, args.motions, args.output_dir, args.device)


if __name__ == "__main__":
  main()
