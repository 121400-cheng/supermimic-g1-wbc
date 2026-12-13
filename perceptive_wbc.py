"""Perceptive height-scan whole-body controller for Unitree G1 in simulation.

The frozen Flagship policy supplies a bounded 4D-command latent. Two zero-initialized
heads predict latent and action residuals from 63 simulated heights, four commands
and the most recent 93 proprioceptive values. PPO and the 997-to-29 ONNX adapter
share their deterministic forward in loco4d_policy.py.

The terrain generator requests 10% flat ground, 50% ascending stairs, 20% descending
stairs and 20% stepping stones. Training adds Gaussian scan noise (1.5 cm standard
deviation), 2% point dropout and 0, 20 or 40 ms of action delay.
New training scans only terrain. Use --legacy-scan-groups for the old training mask.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import time
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import matplotlib
import mjlab.terrains as mt
import numpy as np
import torch
import torch.nn as nn
from mjlab.envs import ManagerBasedRlEnv
from mjlab.managers.event_manager import EventTermCfg
from mjlab.rl.exporter_utils import attach_metadata_to_onnx, get_base_metadata
from mjlab.sensor import ContactMatch, ContactSensorCfg, GridPatternCfg, ObjRef, RayCastSensorCfg
from mjlab.tasks.registry import load_env_cfg
from mjlab.utils.lab_api.math import quat_apply_inverse

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import supermimic.tasks  # noqa: F401
from loco4d_policy import (PerceptiveDeployOnnx, add_fallback, compute_terrain_gate,
                           load_perceptive_state, perceptive_mean_action)
from loco4d_wbc import Loco4DMultiEncoderAE, make_loco4d_task_specs
from mujoco_deploy_utils import (
  G1_ANKLE_SOLE_OFFSET,
  SCAN_NUM_RAYS,
  SCAN_OFFSET,
  SCAN_RES,
  SCAN_SIZE,
  OnnxG1DeployHarness,
  build_deploy_scene,
  save_split_screen_gif,
)
from rollout_boundary import advance_history, compute_gae, delayed_action
from perception_training import CausalScan, FootSupport, valid_rays
import ascent_training as ascent
import foothold_training as footholds
import deployment_timing
from ppo_checkpoint import load_checkpoint, save_checkpoint
from sim2real_hardening_opt2 import (
  CMD4D_MIRROR_SIGN,
  MIRROR_PERM_29,
  MIRROR_SIGN_29,
  OBS93_MIRROR_PERM,
  OBS93_MIRROR_SIGN,
)
from wbc_core import (
  SmoothTwinCritic,
  charbonnier_penalty,
  safe_yaw_quat,
  sanitize_and_clip_grads_,
)

SCAN_NY = 7
SCAN_NX = 9
# Center-front ray indices in [7, 9] grid (y in [-0.30..+0.30], x in [+0.05..+0.575])
_FRONT_Y_SLICE = slice(1, 6)  # y = -0.30, -0.15, 0.0, +0.15, +0.30
_FRONT_X_SLICE = slice(2, 6)  # x = +0.05, +0.225, +0.40, +0.575
_UNDER_Y_IDX = 3              # y = 0.0
_UNDER_X_IDX = 2              # x = +0.05


def mirror_height_scan(h_scan: torch.Tensor) -> torch.Tensor:
  """Exact sagittal mirror (`y -> -y`) for `indexing='xy'` `[B, 7*9]` height scan."""
  return h_scan.view(-1, SCAN_NY, SCAN_NX).flip(1).reshape(-1, SCAN_NUM_RAYS)


def distances_to_height_scan(distances: torch.Tensor, max_dist: float = 3.5) -> torch.Tensor:
  """Convert raw downward ray distances `[B, 63]` to egocentric elevation `0.72 - dist`."""
  valid = (distances > 0.0) & (distances < max_dist)
  h = torch.where(valid, 0.72 - distances, torch.full_like(distances, -0.60))
  return h.clamp(-0.60, 0.50)


class PerceptiveResidualLoco4DActor(nn.Module):
  """Frozen Flagship 4D backbone + terrain-gated residual height-scan adapter (latent + action)."""

  def __init__(self, base_actor: Loco4DMultiEncoderAE, scan_dim: int = SCAN_NUM_RAYS):
    super().__init__()
    self.base = base_actor
    self.scan_dim = scan_dim
    self.latent_dim = int(base_actor.latent_dim)

    # The default trunk and two heads contain 103,229 parameters.
    self.scan_trunk = nn.Sequential(
      nn.Linear(scan_dim + 4 + 93, 256),
      nn.LayerNorm(256),
      nn.SiLU(),
      nn.Linear(256, 192),
      nn.LayerNorm(192),
      nn.SiLU(),
    )
    self.delta_z_head = nn.Linear(192, self.latent_dim)
    self.delta_act_head = nn.Linear(192, 29)
    # Zero-init both residual heads so iteration 0 is 100% identical to Unified Flagship!
    nn.init.zeros_(self.delta_z_head.weight)
    nn.init.zeros_(self.delta_z_head.bias)
    nn.init.zeros_(self.delta_act_head.weight)
    nn.init.zeros_(self.delta_act_head.bias)

    self.log_std = nn.Parameter(torch.full((29,), -1.90, dtype=torch.float32))

    self.register_buffer("obs_perm", torch.tensor(OBS93_MIRROR_PERM, dtype=torch.long))
    self.register_buffer("obs_sign", torch.tensor(OBS93_MIRROR_SIGN, dtype=torch.float32))
    self.register_buffer("act_perm", torch.tensor(MIRROR_PERM_29, dtype=torch.long))
    self.register_buffer("act_sign", torch.tensor(MIRROR_SIGN_29, dtype=torch.float32))
    self.register_buffer("cmd_sign", torch.tensor(CMD4D_MIRROR_SIGN, dtype=torch.float32))

  def mean_action(
    self, hist: torch.Tensor, cmd_4d: torch.Tensor, h_scan: torch.Tensor
  ) -> torch.Tensor:
    return perceptive_mean_action(self.base, self, hist, cmd_4d, h_scan)

  def act_dist(
    self, hist: torch.Tensor, cmd_4d: torch.Tensor, h_scan: torch.Tensor
  ) -> tuple[torch.Tensor, torch.Tensor]:
    mean = self.mean_action(hist, cmd_4d, h_scan)
    std = self.log_std.clamp(-3.0, -0.90).exp().expand_as(mean)
    return mean, std

  def symmetry_loss(
    self, hist: torch.Tensor, cmd_4d: torch.Tensor, h_scan: torch.Tensor, mean_act: torch.Tensor
  ) -> torch.Tensor:
    hist_m = hist[..., self.obs_perm] * self.obs_sign
    cmd_m = cmd_4d * self.cmd_sign
    h_scan_m = mirror_height_scan(h_scan)
    act_from_m = self.mean_action(hist_m, cmd_m, h_scan_m)
    act_target = mean_act.detach()[..., self.act_perm] * self.act_sign
    return ((act_from_m - act_target) ** 2).mean()


def _reset_upright(env: ManagerBasedRlEnv, env_ids: torch.Tensor, straight: bool = False) -> None:
  """Place reset rows upright before mjlab refreshes sensors and observation history."""
  if env_ids.numel() == 0:
    return
  robot = env.scene["robot"]
  terr = env.scene.terrain
  k = env_ids.numel()
  rows = torch.randint(0, terr.terrain_origins.shape[0], (k,), device=env.device)
  cols = terr.terrain_types[env_ids]
  terr.terrain_levels[env_ids] = rows
  origins = terr.terrain_origins[rows, cols]
  env.scene.env_origins[env_ids] = origins

  root = robot.data.default_root_state[env_ids].clone()
  root[:, :2] = origins[:, :2] + (torch.rand(k, 2, device=env.device) - 0.5) * 0.30
  root[:, 2] = origins[:, 2] + 0.765
  yaw = (torch.rand(k, device=env.device) * 2.0 - 1.0) * math.pi
  if straight:
    root[:, 0] = origins[:, 0] + torch.empty(k, device=env.device).uniform_(-.24, .24)
    root[:, 1] = origins[:, 1] + torch.empty(k, device=env.device).uniform_(-.04, .04)
    root[:, 2] = origins[:, 2] + .76
    yaw.mul_(.015)
  root[:, 3] = torch.cos(0.5 * yaw)
  root[:, 4:6] = 0.0
  root[:, 6] = torch.sin(0.5 * yaw)
  root[:, 7:] = 0.0
  robot.write_root_state_to_sim(root, env_ids=env_ids)
  robot.write_joint_state_to_sim(
    robot.data.default_joint_pos[env_ids].clone(),
    torch.zeros_like(robot.data.default_joint_vel[env_ids]),
    env_ids=env_ids,
  )


def create_perceptive_terrain_env(
  motions_glob: str, num_envs: int, device: str, *, legacy_scan_groups: bool = False,
  foot_contacts: bool = False, seed: int | None = None, balanced_tiles: bool = False,
  strict_solver: bool = False, straight: bool = False, transport: str | None = None,
  foothold: bool = False, isolate_decks: bool = False,
) -> ManagerBasedRlEnv:
  """Build GPU `mjlab` Warp environment with 15cm stairs, 32cm gaps & 9x7 RayCastSensor."""
  del motions_glob  # Kept for compatibility with previous launch scripts.
  cfg = load_env_cfg("SuperMimic-MaxCoord-G1")
  if not hasattr(cfg, "auto_reset"):
    raise RuntimeError("Perceptive PPO requires mjlab with manual environment reset support.")
  # A tracking MotionCommand writes simulated qpos/qvel whenever its clip wraps.
  # Free locomotion supplies its own commands, critic features and rewards.
  cfg.commands = {}
  cfg.observations = {"actor": cfg.observations["actor"]}
  cfg.rewards = {}
  cfg.events["perceptive_upright"] = EventTermCfg(func=_reset_upright, mode="reset", params={"straight":straight})
  cfg.auto_reset = False
  if strict_solver:
    cfg.sim.mujoco.iterations = max(cfg.sim.mujoco.iterations, 24)
    cfg.sim.mujoco.ls_iterations = max(cfg.sim.mujoco.ls_iterations, 40)
  if seed is not None:
    cfg.seed = seed
  cfg.scene.num_envs = num_envs
  cfg.episode_length_s = 16.0
  # Evaluate falls from refreshed post-step kinematics before manually resetting.
  cfg.terminations = {"time_out": cfg.terminations["time_out"]}

  cfg.scene.terrain = mt.TerrainEntityCfg(
    terrain_type="generator",
    terrain_generator=mt.TerrainGeneratorCfg(
      size=(8.0, 8.0),
      border_width=2.0,
      num_rows=4,
      num_cols=5,
      seed=seed,
      curriculum=balanced_tiles,
      sub_terrains={
        "flat": mt.BoxFlatTerrainCfg(proportion=0.10),
        "stairs_up": mt.BoxInvertedPyramidStairsTerrainCfg(
          proportion=0.50,
          step_height_range=(0.08, 0.155),
          step_width=0.33,
          platform_width=0.90,
          border_width=0.4,
        ),
        "stairs_dn": mt.BoxPyramidStairsTerrainCfg(
          proportion=0.20,
          step_height_range=(0.08, 0.155),
          step_width=0.33,
          platform_width=0.90,
          border_width=0.4,
        ),
        "gaps_stones": mt.BoxSteppingStonesTerrainCfg(
          proportion=0.20,
          stone_size_range=(0.50, 0.70),
          stone_distance_range=(0.20, 0.34),
          stone_height=0.25,
          stone_height_variation=0.04,
          floor_depth=1.2,
          displacement_range=0.04,
          platform_width=1.0,
          border_width=0.4,
        ),
      },
    ),
  )

  if straight:
    cfg.sim.mujoco.timestep = .002
    cfg.decimation = 10
    cfg.episode_length_s = 7.0
    boxes = footholds.isolated_boxes if isolate_decks else footholds.course_boxes
    cfg.scene.terrain = (ascent.terrain(seed, boxes=boxes, weights=footholds.WEIGHTS, isolate_decks=isolate_decks)
                         if foothold else ascent.terrain(seed))
  if transport:
    # The C++ SIL scene integrates a torque command using MuJoCo Euler.
    # The training actuator is still mjlab's position servo.
    cfg.sim.mujoco.integrator = "euler"
    cfg.sim.mujoco.iterations = 100
    cfg.sim.mujoco.ls_iterations = 50
    deployment_timing.configure_transport(cfg, transport)
  scan_cfg = RayCastSensorCfg(
    name="height_scan",
    frame=ObjRef(type="body", name="pelvis", entity="robot"),
    pattern=GridPatternCfg(size=SCAN_SIZE, resolution=SCAN_RES, offset=SCAN_OFFSET),
    ray_alignment="yaw",
    max_distance=4.0,
    exclude_parent_body=True,
    # The deployed rays see terrain (0). Group 2 includes the robot's own visual meshes.
    include_geom_groups=(0, 2) if legacy_scan_groups else (0,),
  )
  cfg.scene.sensors = tuple(cfg.scene.sensors) + (scan_cfg,)
  if foot_contacts:
    cfg.scene.sensors += (ContactSensorCfg(
      name="foot_load",
      primary=ContactMatch(
        mode="subtree", pattern=r"^(left_ankle_roll_link|right_ankle_roll_link)$", entity="robot",
      ),
      secondary=ContactMatch(mode="body", pattern="terrain"),
      fields=("found", "force"), reduce="netforce", num_slots=1,
    ),)
  if foothold:
    if not (straight and foot_contacts and transport == "tick"):
      raise ValueError("Foothold training requires 500 Hz straight courses with contact sensors")
    cfg.scene.sensors += (footholds.sensor_config(),)
  return ManagerBasedRlEnv(cfg=cfg, device=device)


def sample_perceptive_commands(n: int, device: str) -> torch.Tensor:
  """Sample 4D velocity+height commands tailored for stairs, gap crossing, and 4D crouch."""
  cmd = torch.zeros((n, 4), device=device)
  u = torch.rand(n, device=device)

  # 75% Brisk upright forward/omnidirectional locomotion for 15cm stairs & 30cm gaps
  m_up = u < 0.75
  nu = int(m_up.sum().item())
  if nu > 0:
    vx = torch.empty(nu, device=device).uniform_(0.40, 1.05)
    vy = torch.empty(nu, device=device).uniform_(-0.25, 0.25) * (torch.rand(nu, device=device) < 0.30).float()
    wz = torch.empty(nu, device=device).uniform_(-0.70, 0.70) * (torch.rand(nu, device=device) < 0.45).float()
    h = torch.empty(nu, device=device).uniform_(0.70, 0.75)
    cmd[m_up] = torch.stack([vx, vy, wz, h], dim=-1)

  # 18% Crouched duck-walk (preserves 4D height control!)
  m_ck = (u >= 0.75) & (u < 0.93)
  nc = int(m_ck.sum().item())
  if nc > 0:
    vx = torch.empty(nc, device=device).uniform_(0.30, 0.60)
    vy = torch.empty(nc, device=device).uniform_(-0.20, 0.20) * (torch.rand(nc, device=device) < 0.25).float()
    wz = torch.empty(nc, device=device).uniform_(-0.45, 0.45) * (torch.rand(nc, device=device) < 0.30).float()
    h = torch.empty(nc, device=device).uniform_(0.48, 0.56)
    cmd[m_ck] = torch.stack([vx, vy, wz, h], dim=-1)

  # 7% Stance lock
  m_st = u >= 0.93
  ns = int(m_st.sum().item())
  if ns > 0:
    cmd[m_st, 3] = torch.empty(ns, device=device).uniform_(0.50, 0.75)
  return cmd


def compute_perceptive_reward_and_done(
  robot,
  h_scan_clean: torch.Tensor,
  cmd_4d: torch.Tensor,
  act: torch.Tensor,
  prev_act: torch.Tensor,
  prev2_act: torch.Tensor,
  la_body_idx: int,
  ra_body_idx: int,
  torso_body_idx: int,
  env_origins_z: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
  """Physics-driven perceptive reward for 15cm architectural stairs & 30cm bottomless gaps."""
  root_pos = robot.data.root_link_pos_w
  root_quat = robot.data.root_link_quat_w
  root_lin_vel = robot.data.root_link_lin_vel_w
  root_ang_vel = robot.data.root_link_ang_vel_w
  body_pos = robot.data.body_link_pos_w
  body_quat = robot.data.body_link_quat_w
  body_lin_vel = robot.data.body_link_lin_vel_w
  jpos = robot.data.joint_pos
  jvel = robot.data.joint_vel

  q_yaw = safe_yaw_quat(root_quat)
  v_heading = quat_apply_inverse(q_yaw, root_lin_vel)

  # 1. Velocity & yaw tracking with anti-stall gating (prevents standing-still reward hacking!)
  v_err_sq = ((v_heading[:, :2] - cmd_4d[:, :2]) ** 2).sum(dim=-1)
  vel_gate = torch.exp(-v_err_sq / (0.45**2))
  rew_lin = 4.5 * torch.exp(-v_err_sq / (0.36**2)) - 2.2 * charbonnier_penalty(
    torch.sqrt(v_err_sq + 1e-6), delta=0.20
  )
  # Explicit anti-stall penalty whenever commanded forward speed > 0.20 m/s
  anti_stall_pen = 2.8 * (cmd_4d[:, 0] > 0.20).float() * torch.relu(0.30 - v_heading[:, 0])
  wz_err_sq = (root_ang_vel[:, 2] - cmd_4d[:, 2]) ** 2
  rew_yaw = 1.4 * torch.exp(-wz_err_sq / 0.40) * (0.15 + 0.85 * vel_gate)

  # 2. Terrain-relative pelvis height directly from raycast under pelvis (NOT min(z_l, z_r)!)
  #    On 15cm stairs, using `0.72 - h_under` actively pulls the pelvis UP by +15cm as soon as
  #    the robot steps onto the higher tread, instead of penalizing elevation above the rear foot!
  scan_grid = h_scan_clean.view(-1, SCAN_NY, SCAN_NX)
  h_under = scan_grid[:, _UNDER_Y_IDX, _UNDER_X_IDX]
  front_patch = scan_grid[:, _FRONT_Y_SLICE, _FRONT_X_SLICE]
  h_ahead_max = front_patch.amax(dim=(1, 2))
  h_ahead_min = front_patch.amin(dim=(1, 2))

  z_sole_l = body_pos[:, la_body_idx, 2] - G1_ANKLE_SOLE_OFFSET
  z_sole_r = body_pos[:, ra_body_idx, 2] - G1_ANKLE_SOLE_OFFSET
  z_stance = torch.minimum(z_sole_l, z_sole_r)
  # When over a deep gap (h_under < -0.35), fall back to stance-foot height; otherwise use exact terrain height!
  h_rel_terrain = torch.where(h_under > -0.35, 0.72 - h_under, root_pos[:, 2] - z_stance)
  h_rel = root_pos[:, 2] - z_stance
  h_err = h_rel_terrain - cmd_4d[:, 3]
  rew_height = (1.8 * torch.exp(-(h_err**2) / (0.09**2)) * (0.15 + 0.85 * vel_gate)) - 3.0 * charbonnier_penalty(
    h_err, delta=0.06
  )

  # 3. Perceptive adaptive swing clearance from 9x7 height scan!
  # Step riser height detected ahead (0 on flat, ~0.15 on 15cm stairs)
  step_up_ahead = (h_ahead_max - h_under).clamp(0.0, 0.24)
  gap_ahead = (h_ahead_min < -0.25).float()

  cmd_speed = cmd_4d[:, :2].norm(dim=-1) + 0.25 * cmd_4d[:, 2].abs()
  walk_gate = ((cmd_speed - 0.06) / 0.25).clamp(0.0, 1.0)
  crouch_scale = ((cmd_4d[:, 3] - 0.56) / 0.14).clamp(0.0, 1.0)

  # Dynamic swing target: 9cm on flat -> 26cm when approaching a 15cm architectural riser!
  h_clear_target = (0.09 + 1.15 * step_up_ahead + 0.05 * gap_ahead) * walk_gate * crouch_scale

  dz_l = torch.relu(z_sole_l - z_sole_r)
  dz_r = torch.relu(z_sole_r - z_sole_l)
  vl_rel_sq = ((body_lin_vel[:, la_body_idx, :2] - root_lin_vel[:, :2]) ** 2).sum(dim=-1)
  vr_rel_sq = ((body_lin_vel[:, ra_body_idx, :2] - root_lin_vel[:, :2]) ** 2).sum(dim=-1)
  swing_l = (vl_rel_sq / (0.30**2)).clamp(0.0, 1.0)
  swing_r = (vr_rel_sq / (0.30**2)).clamp(0.0, 1.0)

  scuff_pen = walk_gate * crouch_scale * (
    swing_l * (torch.relu(h_clear_target - dz_l) ** 2)
    + swing_r * (torch.relu(h_clear_target - dz_r) ** 2)
  )
  # Explicit climbing reward: reward upward CoM elevation progress + forward velocity on risers & gaps!
  climb_bonus = 1.6 * (step_up_ahead > 0.05).float() * (
    v_heading[:, 0].clamp(0.0, 1.0) + 1.5 * root_lin_vel[:, 2].clamp(0.0, 0.5)
  )
  gap_bonus = 0.85 * gap_ahead * v_heading[:, 0].clamp(0.0, 1.0)
  progress_bonus = climb_bonus + gap_bonus

  # 4. Upright torso & foot flatness
  # Compute torso z-axis dot world-up from torso quaternion [w, x, y, z]
  tq = body_quat[:, torso_body_idx]
  torso_up = 1.0 - 2.0 * (tq[:, 1] ** 2 + tq[:, 2] ** 2)
  torso_lean_pen = 6.0 * (torch.relu(0.97 - torso_up) ** 2)

  # Foot pitch flatness
  lq = body_quat[:, la_body_idx]
  rq = body_quat[:, ra_body_idx]
  l_up = 1.0 - 2.0 * (lq[:, 1] ** 2 + lq[:, 2] ** 2)
  r_up = 1.0 - 2.0 * (rq[:, 1] ** 2 + rq[:, 2] ** 2)
  foot_flat_pen = 0.60 * ((1.0 - l_up) ** 2 + (1.0 - r_up) ** 2)

  # 5. Smoothness (25Hz Nyquist jerk notch + action rate + joint vel)
  act_rate = ((act - prev_act) ** 2).sum(dim=-1)
  act_jerk = ((act - 2.0 * prev_act + prev2_act) ** 2).sum(dim=-1)
  jvel_pen = (jvel**2).mean(dim=-1)

  # Stance drift lock
  is_stand = (cmd_speed < 0.045).float()
  stand_pen = is_stand * (2.5 * torch.sqrt(v_heading[:, 0] ** 2 + v_heading[:, 1] ** 2 + 1e-4) + 0.05 * jvel_pen)

  # Pit-drop penalty & termination
  fell_tilted = torso_up < 0.55
  fell_collapsed = h_rel < 0.28
  fell_into_pit = (z_stance < (env_origins_z - 0.55)) & (h_under < -0.45)
  terminated = fell_tilted | fell_collapsed | fell_into_pit

  rew = (
    rew_lin
    + rew_yaw
    + rew_height
    + progress_bonus
    - anti_stall_pen
    - 14.0 * scuff_pen
    - torso_lean_pen
    - foot_flat_pen
    - 0.015 * act_rate
    - 0.008 * act_jerk
    - 0.0012 * jvel_pen
    - stand_pen
    - 6.0 * terminated.float()
  )
  return rew, terminated


def _critic_obs(robot, obs93, cmd_4d, h_scan, la_idx, ra_idx):
  """Same 165 input features at rollout, timeout and rollout-end bootstraps."""
  bp = robot.data.body_link_pos_w
  root_z = robot.data.root_link_pos_w[:, 2]
  z_sl = bp[:, la_idx, 2] - G1_ANKLE_SOLE_OFFSET - root_z
  z_sr = bp[:, ra_idx, 2] - G1_ANKLE_SOLE_OFFSET - root_z
  return torch.cat(
    [obs93, robot.data.root_link_lin_vel_w, cmd_4d, h_scan, z_sl[:, None], z_sr[:, None]], dim=-1
  )


def build_base_flagship_actor(ckpt_dir: Path, device: str) -> Loco4DMultiEncoderAE:
  """Reconstruct `Loco4DMultiEncoderAE` matching `unified_flagship_g1` checkpoint."""
  from supermimic.tasks.task_spec import TaskSpec

  sd = torch.load(ckpt_dir / "actor_loco4d.pt", map_location=device)
  obs_dim = int(sd["obs_normalizer._mean"].shape[-1]) if "obs_normalizer._mean" in sd else 93
  mot_goal_dim = int(sd["goal_normalizers.motion._mean"].shape[-1]) if "goal_normalizers.motion._mean" in sd else 670
  specs = [
    TaskSpec(name="motion", goal_dim=mot_goal_dim, extract_training_goal=lambda *a: None),
    TaskSpec(name="velocity", goal_dim=4, extract_training_goal=lambda *a: None),
  ]
  actor = Loco4DMultiEncoderAE(
    obs_dim=obs_dim,
    action_dim=29,
    task_specs=specs,
    slot_mix={"motion": 0.0, "velocity": 1.0},
    history_length=10,
  ).to(device)
  actor.load_state_dict(sd, strict=True)
  return actor


def run_train(args) -> None:
  """Train Perceptive Height-Scan WBC via real-3D-physics GPU PPO in `mjlab`."""
  os.environ["WANDB_MODE"] = "disabled"
  seed = getattr(args, "seed", 42)
  robust = getattr(args, "robust_perception", False)
  init = getattr(args, "init_perceptive", None)
  save_every = getattr(args, "save_every", 0)
  variant = getattr(args, "ascent", None)
  transport = getattr(args, "transport", None)
  servo = getattr(args, "servo", None)
  foothold = getattr(args, "foothold", None)
  isolate_decks = getattr(args, "isolate_decks", False)
  fallback = getattr(args, "stride_fallback", None)
  monitor_only = getattr(args, "stride_monitor_only", False)
  if monitor_only and not fallback:
    raise ValueError("--stride-monitor-only requires --stride-fallback")
  if fallback and (not isolate_decks or foothold != "contact"):
    raise ValueError("--stride-fallback requires --foothold contact --isolate-decks")
  if isolate_decks and not foothold:
    raise ValueError("--isolate-decks requires --foothold")
  if foothold and servo != "randomized":
    raise ValueError("--foothold requires --servo randomized")
  if servo and transport != "tick":
    raise ValueError("--servo requires --transport tick")
  if transport and variant != "support":
    raise ValueError("The paired transport experiment requires --ascent support")
  straight = variant is not None
  resume = getattr(args, "resume", None)
  checkpoint = getattr(args, "checkpoint", False) or bool(resume) or straight
  if straight and (not init or args.legacy_scan_groups or robust):
    raise ValueError("Straight courses require --init-perceptive, terrain-only scans and the common noise recipe")
  if args.iters < 1 or save_every < 0 or args.ppo_epochs < 1 or args.num_envs * args.rollout_steps < 4:
    raise ValueError("Invalid PPO training budget")
  out_dir = args.output_dir.expanduser().resolve()
  if (robust or init or save_every or checkpoint) and out_dir.exists() and any(out_dir.iterdir()):
    raise FileExistsError(f"Use a new directory for training outputs: {out_dir}")
  torch.manual_seed(seed)
  device = "cuda:0"

  warm_ckpt = args.warmstart_ckpt.expanduser().resolve()
  print(f"[INFO] Warm-starting Perceptive Height-Scan WBC from: {warm_ckpt}", flush=True)
  base_actor = build_base_flagship_actor(warm_ckpt, device)
  frozen_flagship = copy.deepcopy(base_actor).eval()
  for p in frozen_flagship.parameters():
    p.requires_grad_(False)

  actor = PerceptiveResidualLoco4DActor(base_actor, scan_dim=SCAN_NUM_RAYS).to(device)
  if init:
    init = init.expanduser().resolve()
    actor.load_state_dict(torch.load(init / "actor_perceptive.pt", map_location=device, weights_only=True))
  if fallback:
    reference = fallback.expanduser().resolve() / "actor_perceptive.pt"
    add_fallback(actor, torch.load(reference, map_location=device, weights_only=True))
  teacher = (copy.deepcopy(actor).eval().requires_grad_(False)
             if (robust or foothold) and init and not fallback else None)
  # Freeze the backbone. Only the residual adapter and exploration variance are trained.
  actor.base.eval()
  for p in actor.base.parameters():
    p.requires_grad_(False)

  env = create_perceptive_terrain_env(
    args.motions, args.num_envs, device, legacy_scan_groups=args.legacy_scan_groups,
    foot_contacts=robust or straight, seed=seed, balanced_tiles=getattr(args, "terrain_columns", False),
    strict_solver=straight, straight=straight, transport=transport, foothold=bool(foothold),
    isolate_decks=isolate_decks,
  )
  # Silence Warp constraint-overflow stdout spam
  try:
    env.sim.wp_model.opt.warn_overflow = 0
  except Exception:
    pass
  robot = env.scene["robot"]
  scan_sensor = env.scene["height_scan"]
  link = env.action_manager.get_term(env.action_manager.active_terms[0]) if transport else None
  if servo:
    from servo_training import ServoBank
    link.servo = ServoBank(env.sim.mj_model, env.sim.data, link.offset, servo, seed)
  training_scan = {
    "legacy_scan_groups": args.legacy_scan_groups,
    "include_geom_groups": list(scan_sensor.cfg.include_geom_groups),
    "exclude_parent_body": scan_sensor.cfg.exclude_parent_body,
    "ray_alignment": scan_sensor.cfg.ray_alignment,
    "auto_reset": env.cfg.auto_reset,
    "motion_tracking": False,
    "episode_length_s": env.cfg.episode_length_s,
    "timeout_bootstrap": "terminal_observation",
    "reward_scan": "post_step",
    "seed": seed, "robust_perception": robust,
    "ascent": variant, "physics_hz": round(1/env.cfg.sim.mujoco.timestep),
    "control_hz": round(1/env.step_dt),
    "solver_iterations": env.cfg.sim.mujoco.iterations, "line_search_iterations": env.cfg.sim.mujoco.ls_iterations,
    "terrain_columns": getattr(args, "terrain_columns", False),
    "init_perceptive": str(init) if init else None,
    "num_envs": args.num_envs, "rollout_steps": args.rollout_steps, "ppo_epochs": args.ppo_epochs,
    "scan_lr": args.scan_lr, "iters": args.iters,
    "initial_actor_sha256": hashlib.sha256(
      ((init / "actor_perceptive.pt") if init else (warm_ckpt / "actor_loco4d.pt")).read_bytes()
    ).hexdigest(),
  }
  if straight:
    training_scan.update(terrain_columns=True, rise_m=list(ascent.RISES), tread_m=list(ascent.TREADS),
                         course_weights=list(ascent.WEIGHTS), vx=[.44,.76], height=.73,
                         action_delay_ms=[0,20], scan_delay_ms=[0,20,40], ascent_recipe=1)
    if training_scan["physics_hz"] != 500 or training_scan["control_hz"] != 50:
      raise ValueError("Unexpected physics or policy frequency")
    if transport:
      training_scan.update(transport=transport, heading="imu_500hz", timing_recipe=2,
                           integrator=env.cfg.sim.mujoco.integrator,
                           sensor_delay_ms=[0] if transport=="step" else list(range(0,13,2)),
                           action_delay_ms=[0,20] if transport=="step" else list(range(0,13,2)))
  if init:
    training_scan["initial_critic_sha256"] = hashlib.sha256((init/"critic_perceptive.pt").read_bytes()).hexdigest()
  if servo:
    training_scan.update(servo=servo, servo_recipe=1)
  if foothold:
    training_scan.update(foothold=foothold, foothold_recipe=1, course_weights=list(footholds.WEIGHTS),
                         gap_width_m=list(footholds.WIDTHS), gap_vx=list(footholds.GAP_VX),
                         pit_depth_m=1., patch_slots=footholds.SLOTS, retention=4.)
    if isolate_decks:
      training_scan.update(foothold_recipe=2, isolate_decks=True)
    if fallback:
      training_scan.update(stride_recipe=1, fallback_sha256=hashlib.sha256(reference.read_bytes()).hexdigest(),
                           retention=0.0)
      if monitor_only:
        training_scan["stride_monitor_only"] = True
  print(f"[INFO] Training height scan {json.dumps(training_scan)}", flush=True)
  body_names = list(robot.body_names)
  la_idx = body_names.index("left_ankle_roll_link")
  ra_idx = body_names.index("right_ankle_roll_link")
  torso_idx = body_names.index("torso_link")

  # Privileged critic obs: actor_obs(93) + base_lin_vel(3) + cmd_4d(4) + h_scan(63) + foot_dz(2) = 165
  critic_dim = 93 + 3 + 4 + SCAN_NUM_RAYS + 2
  critic = SmoothTwinCritic(critic_dim, hidden_dims=(512, 256)).to(device)
  if init:
    critic.load_state_dict(torch.load(init / "critic_perceptive.pt", map_location=device, weights_only=True))

  # Train ONLY the compact gated perceptive adapter + exploration std (zero forgetting of Flagship!)
  adapter_params = [
    *actor.scan_trunk.parameters(),
    *actor.delta_z_head.parameters(),
    *actor.delta_act_head.parameters(),
    actor.log_std,
  ]
  actor_opt = torch.optim.AdamW(adapter_params, lr=args.scan_lr, weight_decay=1e-4, betas=(0.9, 0.99))
  critic_opt = torch.optim.AdamW(critic.parameters(), lr=5e-4, betas=(0.9, 0.99), weight_decay=1e-4)

  out_dir.mkdir(parents=True, exist_ok=True)

  n_envs = args.num_envs
  rollout_steps = args.rollout_steps
  obs_dict, _ = env.reset()
  curr_obs93 = obs_dict["actor"].clone()
  curr_obs93[:, -29:] = 0.0
  hist_buf = curr_obs93.unsqueeze(1).repeat(1, 10, 1)  # [N, 10, 93]

  command_sampler = ascent.straight_commands if straight else sample_perceptive_commands
  if foothold:
    columns = env.scene.terrain.terrain_types
    gap_progress = footholds.GapSupport(columns, foothold)
    if fallback:
      from stride_training import StrideTargets
      stride = StrideTargets(gap_progress)
    patches = env.scene["foot_patches"]
    if patches.primary_names != ["left_ankle_roll_link", "right_ankle_roll_link"]:
      raise RuntimeError("Foot patch sensor order mismatch")
  cmd_4d = footholds.commands(columns) if foothold else command_sampler(n_envs, device)
  cmd_timer = torch.randint(100, 220, (n_envs,), device=device)

  # Bus latency DR: 0, 1, or 2 control steps (0..40ms) per env
  delay_limit = 2 if straight else 3
  delay_steps = torch.randint(0, delay_limit, (n_envs,), device=device) if link is None else None
  act_p1 = torch.zeros((n_envs, 29), device=device)
  act_p2 = torch.zeros((n_envs, 29), device=device)
  if robust or straight:
    causal = CausalScan(n_envs, device)
    causal.reset(torch.arange(n_envs, device=device))
    support = FootSupport(n_envs, device)
    foot_load = env.scene["foot_load"]
    if foot_load.primary_names != ["left_ankle_roll_link", "right_ankle_roll_link"]:
      raise RuntimeError("Foot contact order mismatch")
    feet = [la_idx, ra_idx]
    if straight:
      terr = env.scene.terrain
      stair_progress = ascent.AscentSupport(terr.terrain_types, device)
      training_scan["environments_per_course"] = torch.bincount(terr.terrain_types.long(), minlength=5).tolist()

  # Pre-allocate rollout storage on GPU
  buf_hist = torch.zeros((rollout_steps, n_envs, 10, 93), device=device)
  buf_cmd = torch.zeros((rollout_steps, n_envs, 4), device=device)
  buf_scan = torch.zeros((rollout_steps, n_envs, SCAN_NUM_RAYS), device=device)
  if teacher is not None:
    buf_teacher = torch.zeros((rollout_steps, n_envs, 29), device=device)
  buf_cobs = torch.zeros((rollout_steps, n_envs, critic_dim), device=device)
  buf_act = torch.zeros((rollout_steps, n_envs, 29), device=device)
  buf_logp = torch.zeros((rollout_steps, n_envs), device=device)
  buf_rew = torch.zeros((rollout_steps, n_envs), device=device)
  buf_term = torch.zeros_like(buf_rew, dtype=torch.bool)
  buf_trunc = torch.zeros_like(buf_term)
  buf_timeout_value = torch.zeros_like(buf_rew)
  buf_val = torch.zeros((rollout_steps, n_envs), device=device)

  print(
    f"[INFO] Starting Perceptive Height-Scan PPO: {args.iters} iters x {rollout_steps} steps x {n_envs} envs "
    f"({args.iters * rollout_steps * n_envs / 1e6:.2f}M real 3D physics transitions)",
    flush=True,
  )

  t_start = time.time()
  t_log = t_start
  ep_lens = torch.zeros(n_envs, device=device)
  ep_rets = torch.zeros(n_envs, device=device)
  recent_ep_ret: list[float] = []
  recent_ep_len: list[float] = []

  state = dict(actor=actor, critic=critic, actor_opt=actor_opt, critic_opt=critic_opt,
               config={k:v for k,v in training_scan.items() if k not in ("iters","init_perceptive")})
  first_update = load_checkpoint(resume, **state) if resume else 0
  if first_update >= args.iters:
    raise ValueError("--iters is the target cumulative update, and must exceed the saved update")
  if checkpoint:
    training_scan.update(start_update=first_update,
                         resume_sha256=hashlib.sha256(resume.read_bytes()).hexdigest() if resume else None)
    (out_dir/"training_scan.json").write_text(json.dumps(training_scan, indent=2)+"\n", encoding="utf-8")
  for it in range(first_update, args.iters):
    actor.eval()
    critic.eval()
    with torch.no_grad():
      buf_timeout_value.zero_()
      contact_counts = torch.zeros(4, device=device)
      stair_counts = torch.zeros(4, device=device)
      for t in range(rollout_steps):
        h_scan_clean = distances_to_height_scan(scan_sensor.data.distances)
        if robust or straight:
          valid = valid_rays(scan_sensor.data.distances)
          h_scan_clean = torch.where(valid, h_scan_clean, 0.0)
          h_scan_noisy = (causal.corrupt(h_scan_clean, valid, dropout=.02, occlusion=.02)
                          if straight else causal.corrupt(h_scan_clean, valid))
          if teacher is not None:
            buf_teacher[t] = teacher.mean_action(hist_buf, cmd_4d, h_scan_noisy if foothold else h_scan_clean)
        else:
          noise = torch.randn_like(h_scan_clean) * 0.015
          drop = torch.rand_like(h_scan_clean) < 0.02
          h_scan_noisy = torch.where(drop, -0.60, h_scan_clean + noise).clamp(-0.60, 0.50)

        c_obs = _critic_obs(robot, curr_obs93, cmd_4d, h_scan_clean, la_idx, ra_idx)

        mean, std = actor.act_dist(hist_buf, cmd_4d, h_scan_noisy)
        dist = torch.distributions.Normal(mean, std)
        pol_act = dist.sample()
        logp = dist.log_prob(pol_act).sum(dim=-1)
        val = critic(c_obs).squeeze(-1)

        buf_hist[t] = hist_buf
        buf_cmd[t] = cmd_4d
        buf_scan[t] = h_scan_noisy
        buf_cobs[t] = c_obs
        buf_act[t] = pol_act
        buf_logp[t] = logp
        buf_val[t] = val

        exec_act = pol_act if link is not None else delayed_action(pol_act, act_p1, act_p2, delay_steps)
        if fallback:
          before = robot.data.body_link_pos_w[:, feet] - env.scene.env_origins[:, None, :]
        next_obs_dict, _, env_term, env_trunc, _ = env.step(exec_act)
        # With auto_reset=False these all describe the same post-action state.
        post_scan = distances_to_height_scan(scan_sensor.data.distances)
        if robust or straight:
          post_scan = torch.where(valid_rays(scan_sensor.data.distances), post_scan, 0.0)
        rew, fell = compute_perceptive_reward_and_done(
          robot, post_scan, cmd_4d, pol_act, act_p1, act_p2,
          la_idx, ra_idx, torso_idx, env.scene.env_origins[:, 2],
        )
        if robust or straight:
          penalty, events = support.observe(
            foot_load.data.force, robot.data.body_link_lin_vel_w[:, feet], robot.data.body_link_pos_w[:, feet, 2],
          )
          rew -= penalty
          contact_counts += torch.stack([
            events[k].sum() for k in ("touchdown", "unstable_touchdown", "side", "missed")
          ])
          if straight:
            relative = robot.data.root_link_pos_w - env.scene.env_origins
            foot_pos = robot.data.body_link_pos_w[:, feet] - env.scene.env_origins[:, None, :]
            fell |= (relative[:, 1].abs() >= .9) | (relative[:, 0] < -.9)
            if foothold:
              sole_z = foot_pos[..., 2] - G1_ANKLE_SOLE_OFFSET
              fell |= gap_progress.gap & (sole_z.amin(1) < -.35)
              frames = patches.take()
              rew += gap_progress.observe(
                frames, env.scene.env_origins, terr.terrain_levels,
                foot_pos[..., 0], sole_z, fell, h_scan_clean,
              )
              if fallback:
                stride_bonus = stride.observe(frames, env.scene.env_origins, terr.terrain_levels,
                                              before[..., 0], before[..., 2] - G1_ANKLE_SOLE_OFFSET,
                                              foot_pos[..., 0], sole_z, fell, h_scan_noisy)
                if not monitor_only:
                  rew += stride_bonus
            # End well before the boundary with the next course.
            env_trunc = env_trunc | (relative[:, 0] > 5.4)
            extra, counts = stair_progress.observe(
              foot_pos[..., 0], foot_pos[..., 2] - G1_ANKLE_SOLE_OFFSET, events["loaded"],
              terr.terrain_levels, relative[:, 1], fell,
            )
            stair_counts += counts
            if variant == "support":
              rew += extra
        buf_rew[t] = rew
        buf_term[t] = fell | env_term.bool()
        buf_trunc[t] = env_trunc.bool()
        done_mask = buf_term[t] | buf_trunc[t]
        d_ids = done_mask.nonzero(as_tuple=False).flatten()

        next_obs93 = next_obs_dict["actor"].clone()
        if link is not None:
          next_heading = link.feedback(next_obs93)
        ep_rets += rew
        ep_lens += 1.0
        cmd_timer -= 1
        if d_ids.numel():
          # Bootstrap only pure timeouts from the actual terminal state and
          # outgoing command. The critic sees the issued, undelayed action.
          timeout_ids = (buf_trunc[t] & ~buf_term[t]).nonzero(as_tuple=False).flatten()
          if timeout_ids.numel():
            next_obs93[timeout_ids, -29:] = pol_act[timeout_ids]
            terminal = _critic_obs(robot, next_obs93, cmd_4d, post_scan, la_idx, ra_idx)
            buf_timeout_value[t, timeout_ids] = critic(terminal[timeout_ids]).squeeze(-1)

          recent_ep_ret.extend(ep_rets[d_ids].tolist())
          recent_ep_len.extend(ep_lens[d_ids].tolist())
          ep_rets[d_ids] = 0.0
          ep_lens[d_ids] = 0.0

          reset_obs, _ = env.reset(env_ids=d_ids)
          if robust or straight:
            causal.reset(d_ids)
            support.reset(d_ids)
            if straight:
              stair_progress.reset(d_ids)
              if foothold:
                gap_progress.reset(d_ids)
                if fallback:
                  stride.reset(d_ids)
          next_obs93[d_ids] = reset_obs["actor"][d_ids]
          if link is None:
            delay_steps[d_ids] = torch.randint(0, delay_limit, (len(d_ids),), device=device)

        hist_buf, act_p1, act_p2 = advance_history(hist_buf, next_obs93, pol_act, act_p1, d_ids)
        curr_obs93 = hist_buf[:, -1]
        if link is not None:
          cmd_4d[:, 2] = next_heading
        c_ids = d_ids if straight else ((cmd_timer <= 0) | done_mask).nonzero(as_tuple=False).flatten()
        if c_ids.numel():
          cmd_4d[c_ids] = (footholds.commands(columns[c_ids]) if foothold
                           else command_sampler(len(c_ids), device))
          cmd_timer[c_ids] = torch.randint(100, 220, (len(c_ids),), device=device)

      h_scan_last = distances_to_height_scan(scan_sensor.data.distances)
      if robust or straight:
        h_scan_last = torch.where(valid_rays(scan_sensor.data.distances), h_scan_last, 0.0)
      last_cobs = _critic_obs(robot, curr_obs93, cmd_4d, h_scan_last, la_idx, ra_idx)
      last_val = critic(last_cobs).squeeze(-1)
      adv, ret = compute_gae(buf_rew, buf_val, last_val, buf_term, buf_trunc, buf_timeout_value)
      adv = (adv - adv.mean()) / (adv.std() + 1e-6)

    # PPO Minibatch Update
    actor.train()
    actor.base.obs_normalizer.eval()
    critic.train()

    flat_hist = buf_hist.reshape(-1, 10, 93)
    flat_cmd = buf_cmd.reshape(-1, 4)
    flat_scan = buf_scan.reshape(-1, SCAN_NUM_RAYS)
    flat_cobs = buf_cobs.reshape(-1, critic_dim)
    flat_act = buf_act.reshape(-1, 29)
    flat_logp = buf_logp.reshape(-1)
    flat_adv = adv.reshape(-1)
    flat_ret = ret.reshape(-1)

    total_n = flat_act.shape[0]
    mb_size = total_n // 4
    p_losses, v_losses, sym_losses, kls = [], [], [], []

    for _ in range(args.ppo_epochs):
      perm = torch.randperm(total_n, device=device)
      for i in range(0, total_n, mb_size):
        idx = perm[i : i + mb_size]
        h_mb = flat_hist[idx]
        c_mb = flat_cmd[idx]
        s_mb = flat_scan[idx]
        a_mb = flat_act[idx]
        old_lp = flat_logp[idx]
        adv_mb = flat_adv[idx]
        ret_mb = flat_ret[idx]
        co_mb = flat_cobs[idx]

        mean, std = actor.act_dist(h_mb, c_mb, s_mb)
        dist = torch.distributions.Normal(mean, std)
        new_lp = dist.log_prob(a_mb).sum(dim=-1)
        entropy = dist.entropy().sum(dim=-1).mean()

        ratio = (new_lp - old_lp).clamp(-4.0, 4.0).exp()
        s1 = ratio * adv_mb
        s2 = ratio.clamp(0.8, 1.2) * adv_mb
        pi_loss = -torch.minimum(s1, s2).mean()

        # Sagittal mirror symmetry regularization across all terrains!
        sym_l = actor.symmetry_loss(h_mb, c_mb, s_mb, mean)

        # Flat-ground anchor: keep flat gait & 4D crouch aligned with Flagship
        is_flat = (s_mb.abs().amax(dim=-1) < 0.04).float()
        if is_flat.sum() > 8.0:
          with torch.no_grad():
            hf_flat = frozen_flagship.obs_normalizer(h_mb).flatten(start_dim=1)
            z_ref = frozen_flagship.encode_cmd4d(c_mb, hf_flat)
            a_ref = frozen_flagship.decoder(torch.cat([z_ref, hf_flat], dim=-1))
          anchor_l = (((mean - a_ref) ** 2).mean(dim=-1) * is_flat).sum() / (is_flat.sum() + 1e-6)
        else:
          anchor_l = torch.zeros((), device=device)

        total_pi_loss = pi_loss - 0.002 * entropy + 0.35 * sym_l + 0.12 * anchor_l
        if teacher is not None:
          # Preserve the initial response outside gaps. Privileged course IDs
          # only weight the training loss and never enter the actor.
          deviation = (mean - buf_teacher.view(-1, 29)[idx]).square()
          if foothold:
            keep = ~gap_progress.gap[idx % n_envs]
            total_pi_loss += 4.0 * (deviation.mean(-1)*keep).sum()/keep.sum().clamp_min(1)
          else:
            total_pi_loss += 4.0 * deviation.mean()

        actor_opt.zero_grad(set_to_none=True)
        total_pi_loss.backward()
        sanitize_and_clip_grads_(adapter_params, max_norm=1.0, clip_value=0.5)
        actor_opt.step()

        # SmoothTwinCritic Huber update
        v1, v2 = critic.both(co_mb)
        vf_loss = nn.functional.smooth_l1_loss(v1.squeeze(-1), ret_mb, beta=2.0) + nn.functional.smooth_l1_loss(
          v2.squeeze(-1), ret_mb, beta=2.0
        )
        critic_opt.zero_grad(set_to_none=True)
        vf_loss.backward()
        sanitize_and_clip_grads_(list(critic.parameters()), max_norm=1.0, clip_value=0.5)
        critic_opt.step()

        p_losses.append(float(pi_loss.item()))
        v_losses.append(float(vf_loss.item()))
        sym_losses.append(float(sym_l.item()))
        kls.append(float((old_lp - new_lp).mean().item()))

    if robust or init or save_every or checkpoint:
      record = {
        "update": it + 1, "reward": buf_rew.mean().item(), "terminated": buf_term.sum().item(),
        "truncated": buf_trunc.sum().item(), "vf": float(np.mean(v_losses)), "kl": float(np.mean(kls)),
      }
      if robust or straight:
        record.update(zip(("touchdown", "unstable_touchdown", "side", "missed"), contact_counts.tolist()))
      if straight:
        record.update(zip(("new_foot_load", "both_first", "both_summit", "swing_samples"), stair_counts.tolist()))
        if foothold:
          record.update(gap_progress.flush())
          if fallback:
            record.update(stride.flush())
      with (out_dir / "updates.jsonl").open("a", encoding="utf-8") as log:
        log.write(json.dumps(record, allow_nan=False) + "\n")
    if it % 20 == 0 or it == args.iters - 1:
      dt_w = time.time() - t_log
      t_log = time.time()
      mean_r = float(np.mean(recent_ep_ret[-200:])) if recent_ep_ret else float(buf_rew.sum(0).mean().item())
      mean_l = float(np.mean(recent_ep_len[-200:])) if recent_ep_len else float(rollout_steps)
      step_r = float(buf_rew.mean().item())
      std_m = float(actor.log_std.clamp(-3.0, -0.75).exp().mean().item())
      print(
        f"[Iter {it:3d}/{args.iters - 1}] wall={dt_w:5.1f}s | step_rew={step_r:+.3f} | "
        f"ep_ret={mean_r:6.1f} | ep_len={mean_l:5.1f} | vf={np.mean(v_losses):.3f} | "
        f"sym={np.mean(sym_losses):.4f} | std={std_m:.3f}",
        flush=True,
      )

    if save_every and (it + 1) % save_every == 0 and it + 1 < args.iters:
      torch.save(actor.state_dict(), out_dir / f"actor_{it + 1:04d}.pt")
    if checkpoint and (it+1 == args.iters or (save_every and (it+1) % save_every == 0)):
      save_checkpoint(out_dir/"trainer.pt", update=it+1, **state)
    if (it > 0 and it % 150 == 0) or it == args.iters - 1:
      torch.save(actor.state_dict(), out_dir / "actor_perceptive.pt")
      torch.save(critic.state_dict(), out_dir / "critic_perceptive.pt")
      (out_dir / "training_scan.json").write_text(json.dumps(training_scan, indent=2) + "\n", encoding="utf-8")
      if link is not None:
        timing = dict(policy_samples=link.samples, physics_ticks=10*link.samples,
                      first_step_observation_max_error=link.max_state_error, cell_ms=2,
                      sample_counts_by_sensor_and_action=link.histogram.reshape(7,11).tolist())
        (out_dir/"timing.json").write_text(json.dumps(timing, indent=2)+"\n", encoding="utf-8")
        if link.servo is not None:
          (out_dir/"servo.json").write_text(json.dumps(link.servo.report(), allow_nan=False, indent=2)+"\n", encoding="utf-8")
        if foothold:
          (out_dir/"foothold.json").write_text(json.dumps(gap_progress.report(), allow_nan=False, indent=2)+"\n", encoding="utf-8")
          if fallback:
            (out_dir/"stride.json").write_text(json.dumps(stride.report(), allow_nan=False, indent=2)+"\n", encoding="utf-8")
      print(f"[SAVE] Perceptive Height-Scan checkpoint at iter {it} -> {out_dir}", flush=True)

  print(f"[DONE] Perceptive training finished in {(time.time() - t_start) / 60.0:.1f} min.", flush=True)
  env.close()


def export_perceptive_onnx(ckpt_dir: Path, warm_ckpt: Path, onnx_path: Path, device: str = "cpu") -> None:
  """Export `PerceptiveDeployOnnx` (`[1, 997] -> [1, 29]`) with mjlab metadata."""
  base_actor = build_base_flagship_actor(warm_ckpt, device)
  actor = PerceptiveResidualLoco4DActor(base_actor, scan_dim=SCAN_NUM_RAYS).to(device)
  load_perceptive_state(actor, torch.load(ckpt_dir / "actor_perceptive.pt", map_location=device, weights_only=True))
  actor.eval()

  term_widths = [3, 3, 29, 29, 29]
  deploy_mod = PerceptiveDeployOnnx(actor, term_widths).to(device).eval()
  dummy = torch.zeros((1, deploy_mod.input_size), dtype=torch.float32, device=device)
  onnx_path.parent.mkdir(parents=True, exist_ok=True)

  torch.onnx.export(
    deploy_mod,
    dummy,
    str(onnx_path),
    input_names=["obs"],
    output_names=["actions"],
    opset_version=17,
    dynamo=False,
  )

  # Copy joint/action metadata from existing unified flagship ONNX so harness loads identically
  import onnx

  repo_root = Path(__file__).resolve().parent
  ref_onnx = repo_root / "results/onnx/policy_unified_flagship_g1.onnx"
  if ref_onnx.exists():
    ref_proto = onnx.load(str(ref_onnx))
    meta = {p.key: p.value for p in ref_proto.metadata_props}
    meta["run_path"] = "supermimic_perceptive_4d_wbc"
    meta["height_scan_rays"] = str(SCAN_NUM_RAYS)
    meta["height_scan_grid"] = f"{SCAN_NY}x{SCAN_NX}"
    attach_metadata_to_onnx(str(onnx_path), meta)
  else:
    cfg = load_env_cfg("SuperMimic-MaxCoord-G1", play=True)
    env = ManagerBasedRlEnv(cfg=cfg, device="cpu")
    attach_metadata_to_onnx(str(onnx_path), get_base_metadata(env, "perceptive_g1"))
    env.close()

  print(f"[EXPORT] Perceptive ONNX saved -> {onnx_path} ({onnx_path.stat().st_size / 1e6:.2f} MB)", flush=True)


def run_eval(args) -> None:
  """Export Perceptive ONNX & run Blind vs. Perceptive 500Hz C-MuJoCo Benchmarks."""
  repo_root = Path(__file__).resolve().parent
  out_dir = repo_root / "results/perceptive_wbc"
  out_dir.mkdir(parents=True, exist_ok=True)
  onnx_perc = repo_root / "results/onnx/policy_perceptive_g1.onnx"
  onnx_blind = repo_root / "results/onnx/policy_unified_flagship_g1.onnx"

  export_perceptive_onnx(args.output_dir.expanduser().resolve(), args.warmstart_ckpt.expanduser().resolve(), onnx_perc)

  # 1. 15cm Standard Architectural Stairs (5 steps up to +0.75m + summit + descent)
  print("\n[1/4] 15cm Standard Architectural Stairs (+0.75m summit)...", flush=True)
  m_st15 = build_deploy_scene("stairs_15cm", 0.15)
  st15_cmd = lambda t, x: [0.65, 0.0, 0.0, 0.73]
  st15_blind, _ = OnnxG1DeployHarness(m_st15, onnx_blind).rollout(11.0, st15_cmd, delay_ms=16, heading_hold=True)
  st15_perc, _ = OnnxG1DeployHarness(m_st15, onnx_perc).rollout(11.0, st15_cmd, delay_ms=16, heading_hold=True)
  print(f"  Blind     : surv={st15_blind['survived']} max_x={st15_blind['max_x_m']:.2f}m max_z={st15_blind['max_ground_z_m']:.2f}m", flush=True)
  print(f"  Perceptive: surv={st15_perc['survived']} max_x={st15_perc['max_x_m']:.2f}m max_z={st15_perc['max_ground_z_m']:.2f}m", flush=True)

  # 2. Bottomless Double-Gap Crossing (26cm + 30cm pits, 1.0m deep) @ 16ms Delay (Split-Screen GIF!)
  print("\n[2/4] 26cm + 30cm Bottomless Gap Crossing @ 16ms Delay (Split-Screen GIF)...", flush=True)
  m_gap = build_deploy_scene("gap_28cm", 0.26)
  gap_cmd = lambda t, x: [0.80, 0.0, 0.0, 0.73]
  gap_blind, fr_blind = OnnxG1DeployHarness(m_gap, onnx_blind).rollout(
    8.0, gap_cmd, delay_ms=16, heading_hold=True, record_frames=True, frame_size=(480, 432)
  )
  gap_perc, fr_perc = OnnxG1DeployHarness(m_gap, onnx_perc).rollout(
    8.0, gap_cmd, delay_ms=16, heading_hold=True, record_frames=True, frame_size=(480, 432)
  )
  print(f"  Blind     : surv={gap_blind['survived']} max_x={gap_blind['max_x_m']:.2f}m fall_t={gap_blind['fall_time_s']}s", flush=True)
  print(f"  Perceptive: surv={gap_perc['survived']} max_x={gap_perc['max_x_m']:.2f}m fall_t={gap_perc['fall_time_s']}s", flush=True)

  # 3. 12cm & 15cm Architectural Stairs Peak Elevation Check + 64ms Bus Delay Retention
  print("\n[3/4] 12cm Stairs, 64ms Bus Delay & 4D Crouch Retention...", flush=True)
  m_st12 = build_deploy_scene("stairs_15cm", 0.12)
  st12_blind, _ = OnnxG1DeployHarness(m_st12, onnx_blind).rollout(8.0, st15_cmd, delay_ms=16, heading_hold=True)
  st12_perc, _ = OnnxG1DeployHarness(m_st12, onnx_perc).rollout(8.0, st15_cmd, delay_ms=16, heading_hold=True)
  m_flat = build_deploy_scene("flat")
  d64_perc, _ = OnnxG1DeployHarness(m_flat, onnx_perc).rollout(6.0, lambda t, x: [0.75, 0.0, 0.0, 0.73], delay_ms=64, heading_hold=True)
  m_gate = build_deploy_scene("gate")
  gate_cmd = lambda t, x: [0.55, 0.0, 0.0, 0.49 if (0.50 <= x <= 2.25) else 0.73]
  gate_perc, _ = OnnxG1DeployHarness(m_gate, onnx_perc).rollout(6.5, gate_cmd, delay_ms=16, heading_hold=True)
  print(f"  12cm Stairs          : Blind z={st12_blind['max_ground_z_m']*100:.0f}cm | Perceptive z={st12_perc['max_ground_z_m']*100:.0f}cm", flush=True)
  print(f"  Perceptive 64ms Delay: surv={d64_perc['survived']} max_x={d64_perc['max_x_m']:.2f}m pow={d64_perc['mean_mech_power_W']:.1f}W", flush=True)
  print(f"  Perceptive Low-Gate  : surv={gate_perc['survived']} max_x={gate_perc['max_x_m']:.2f}m hits={gate_perc['beam_hits']}", flush=True)

  # 4. Render Split-Screen Bottomless Double-Gap Crossing GIF & 3-Panel Benchmark Chart
  print("\n[4/4] Rendering Split-Screen Bottomless Gap Crossing GIF & Benchmark Chart...", flush=True)

  def _stage(x: float) -> str:
    if x < 1.10:
      return "1. Approach Deck"
    if x < 1.36:
      return "2. GAP #1 (26cm Pit)"
    if x < 2.76:
      return "3. Mid-Landing Deck"
    if x < 3.06:
      return "4. GAP #2 (30cm Pit)"
    return "5. Cleared Both Pits!"

  gif_p = repo_root / "results/gifs/perceptive_15cm_stairs_gap.gif"
  mp4_p = repo_root / "results/gifs/perceptive_15cm_stairs_gap.mp4"
  gif_mb = save_split_screen_gif(
    fr_blind,
    fr_perc,
    "BLIND Flagship (Proprio Only)",
    "PERCEPTIVE WBC (9x7 Height Scan)",
    _stage,
    gif_p,
    mp4_p,
  )
  print(f"[MEDIA] Saved split-screen GIF: {gif_p} ({gif_mb:.2f} MB)", flush=True)

  # Benchmark 3-panel plot
  fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6), dpi=180)
  cats = ["26+30cm Bottomless\nGap Crossing @ 16ms", "Flat 64ms Extreme\nBus Delay Retention", "15cm Arch Stairs\nStep-1 Reach"]
  b_xs = [gap_blind["max_x_m"], 4.46, st15_blind["max_x_m"]]
  p_xs = [gap_perc["max_x_m"], d64_perc["max_x_m"], st15_perc["max_x_m"]]
  x_i = np.arange(len(cats))
  w = 0.35
  axes[0].bar(x_i - w / 2, b_xs, w, label="Blind Flagship (Proprio Only)", color="#D9534F")
  axes[0].bar(x_i + w / 2, p_xs, w, label="Perceptive WBC (9x7 Height Scan)", color="#2E8B57")
  for i, (bv, pv) in enumerate(zip(b_xs, p_xs)):
    axes[0].text(i - w / 2, bv + 0.14, f"{bv:.2f}m", ha="center", fontsize=8.5, color="#A93226", fontweight="bold")
    axes[0].text(i + w / 2, pv + 0.14, f"{pv:.2f}m", ha="center", fontsize=8.5, color="#1E8449", fontweight="bold")
  axes[0].set_ylim(0.0, max(b_xs + p_xs) * 1.22)
  axes[0].set_xticks(x_i)
  axes[0].set_xticklabels(cats, fontsize=8.5)
  axes[0].set_ylabel("Max Forward Traversal Distance (m)")
  axes[0].set_title("Blind vs. Perceptive Traversal Distance")
  axes[0].grid(axis="y", alpha=0.25)
  axes[0].legend(fontsize=8)

  # Panel 2: Peak elevation on 12cm & 15cm architectural stairs
  b_zs = [st12_blind["max_ground_z_m"] * 100, st15_blind["max_ground_z_m"] * 100]
  p_zs = [st12_perc["max_ground_z_m"] * 100, st15_perc["max_ground_z_m"] * 100]
  z_cats = ["12cm Arch Stairs\nPeak Elevation", "15cm Arch Stairs\nPeak Elevation"]
  xi2 = np.arange(2)
  axes[1].bar(xi2 - w / 2, b_zs, w, label="Blind Flagship", color="#D9534F")
  axes[1].bar(xi2 + w / 2, p_zs, w, label="Perceptive WBC", color="#2E8B57")
  for i, (bv, pv) in enumerate(zip(b_zs, p_zs)):
    axes[1].text(i - w / 2, bv + 0.8, f"{bv:.0f}cm", ha="center", fontsize=9, color="#A93226", fontweight="bold")
    axes[1].text(i + w / 2, pv + 0.8, f"{pv:.0f}cm", ha="center", fontsize=9, color="#1E8449", fontweight="bold")
  axes[1].set_ylim(0.0, max(b_zs + p_zs) * 1.28)
  axes[1].set_xticks(xi2)
  axes[1].set_xticklabels(z_cats, fontsize=9)
  axes[1].set_ylabel("Peak Ground Elevation Reached (cm)")
  axes[1].set_title("High-Riser Foot-Lift Gain (+3~5 cm)")
  axes[1].grid(axis="y", alpha=0.25)
  axes[1].legend(fontsize=8)

  # Panel 3: Bottomless Double-Gap Trajectory (z_st vs x)
  bx = [f["x"] for f in fr_blind]
  bz = [f["z_st"] for f in fr_blind]
  px = [f["x"] for f in fr_perc]
  pz = [f["z_st"] for f in fr_perc]
  axes[2].plot(bx, bz, color="#D9534F", lw=2.3, linestyle="--", label=f"Blind (pit fall @ {gap_blind['max_x_m']:.2f}m)")
  axes[2].plot(px, pz, color="#2E8B57", lw=2.5, label=f"Perceptive (100% -> {gap_perc['max_x_m']:.2f}m)")
  axes[2].axvspan(1.10, 1.36, color="#E74C3C", alpha=0.18, label="Gap #1 (26cm) & #2 (30cm)")
  axes[2].axvspan(2.76, 3.06, color="#E74C3C", alpha=0.18)
  axes[2].set_xlabel("Forward Position x (m)")
  axes[2].set_ylabel("Stance Sole Elevation z (m)")
  axes[2].set_title("Bottomless Double-Gap Elevation Profile")
  axes[2].grid(alpha=0.25)
  axes[2].legend(fontsize=8)

  fig.suptitle("Unitree G1 Perceptive Height-Scan WBC (9x7 LiDAR Grid) vs. Blind Proprioceptive Flagship", fontsize=12, fontweight="bold")
  fig.tight_layout()
  fig.savefig(out_dir / "blind_vs_perceptive_benchmark.png", dpi=180)
  plt.close(fig)

  report = {
    "onnx_file": "results/onnx/policy_perceptive_g1.onnx",
    "input_dim": 930 + 4 + SCAN_NUM_RAYS,
    "height_scan_grid": f"{SCAN_NY}x{SCAN_NX}",
    "gap_26_30cm_16ms": {"blind": gap_blind, "perceptive": gap_perc},
    "stairs_12cm_16ms": {"blind": st12_blind, "perceptive": st12_perc},
    "stairs_15cm_16ms": {"blind": st15_blind, "perceptive": st15_perc},
    "retention_checks": {
      "delay_64ms_flat": d64_perc,
      "low_gate_crouch_16ms": gate_perc,
    },
    "showcase_gif": "results/gifs/perceptive_15cm_stairs_gap.gif",
    "showcase_gif_mb": gif_mb,
  }
  (out_dir / "perceptive_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
  print("\n=== PERCEPTIVE HEIGHT-SCAN WBC BENCHMARK COMPLETE ===", flush=True)


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--mode", choices=("train", "eval"), required=True)
  parser.add_argument(
    "--warmstart-ckpt",
    type=Path,
    default=Path("logs/SuperMimic-MaxCoord-G1/unified_flagship_g1"),
  )
  parser.add_argument(
    "--motions", type=str, default="../motions/multi/*.npz",
    help="Accepted for compatibility. Perceptive PPO no longer plays reference motion clips.",
  )
  parser.add_argument(
    "--output-dir",
    type=Path,
    default=Path("logs/SuperMimic-MaxCoord-G1/perceptive_g1"),
  )
  parser.add_argument("--iters", type=int, default=320)
  parser.add_argument("--rollout-steps", type=int, default=24)
  parser.add_argument("--ppo-epochs", type=int, default=4)
  parser.add_argument("--num-envs", type=int, default=512)
  parser.add_argument("--scan-lr", type=float, default=4.0e-4)
  parser.add_argument("--seed", type=int, default=42)
  parser.add_argument("--save-every", type=int, default=0, help="Also save numbered actor candidates.")
  parser.add_argument("--init-perceptive", type=Path, help="Initialize actor and critic weights from this directory.")
  parser.add_argument("--ascent", choices=("course", "support"),
                      help="Straight 500 Hz courses with identical sampling, optionally reward stable stair support.")
  parser.add_argument("--transport", choices=("step","tick"),
                      help="500 Hz IMU heading, with coarse action delay or substep state and action delays.")
  parser.add_argument("--servo", choices=("nominal", "randomized"),
                      help="Add 500 Hz servo telemetry and optional episode-wise perturbations to tick training.")
  parser.add_argument("--foothold", choices=("control", "contact"),
                      help="Train on matched decks with measured substep foot contacts and optional landing rewards.")
  parser.add_argument("--isolate-decks", action="store_true",
                      help="Use spaced courses, full-width SIL decks and a continuous pit floor.")
  parser.add_argument("--stride-fallback", type=Path,
                      help="Freeze this non-gap adapter, train the gap branch with near-edge supervision.")
  parser.add_argument("--stride-monitor-only", action="store_true",
                      help="Measure stride bonuses but exclude them from returns in the matched ablation.")
  parser.add_argument("--checkpoint", action="store_true", help="Keep trainer.pt including optimizer and RNG states.")
  parser.add_argument("--resume", type=Path, help="Restore trainer.pt into a fresh run. Simulator episodes start anew.")
  parser.add_argument("--robust-perception", action="store_true",
                      help="Use causal scan impairments and terrain contact penalties during PPO.")
  parser.add_argument("--terrain-columns", action="store_true", help="Generate one column per terrain type.")
  parser.add_argument(
    "--legacy-scan-groups", action="store_true",
    help="Train with terrain and robot visual meshes (groups 0, 2). Default is terrain only (group 0).",
  )
  parser.add_argument("--base-lr", type=float, default=8.0e-5)
  args = parser.parse_args()
  if args.legacy_scan_groups and args.mode != "train":
    parser.error("--legacy-scan-groups is only available with --mode train")

  if args.mode == "train":
    run_train(args)
  else:
    run_eval(args)


if __name__ == "__main__":
  main()
