"""Auto-Curriculum Asymmetric Actor-Critic PPO for Continuous 15cm Architectural Stairs & Gaps.

Closes the physical ceiling of flat-world-model BPTT (`~5-6cm` stairs) by training a compact
`~550K`-parameter perceptive actor (`obs: [1, 997]` -> `actions: [1, 29]`, drop-in compatible
with `OnnxG1DeployHarness` and the C++20 `G1RealtimeController`) directly in 3D GPU MuJoCo
Warp (`mjlab`) with:
- 8-level automatic terrain progression (`3.5cm -> 16.5cm` ascending/descending architectural
  stairs, `12cm -> 32cm` bottomless stepping-stone gaps, and flat ground);
- Asymmetric Privileged Twin Critic (`SmoothTwinCritic` with Huber loss);
- Feet air-time + perceptive terrain-relative height (`0.72 - h_under`) + dynamic swing
  clearance + sagittal mirror symmetry regularization + adaptive KL learning-rate schedule;
- Realistic Mid-360 LiDAR noise (`+/-1.5cm` + 2% dropout) and `0-20ms` bus latency DR.
"""

from __future__ import annotations

import argparse
import glob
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
from mjlab.rl.exporter_utils import attach_metadata_to_onnx, get_base_metadata
from mjlab.sensor import GridPatternCfg, ObjRef, RayCastSensorCfg
from mjlab.tasks.registry import load_env_cfg
from mjlab.utils.lab_api.math import quat_apply_inverse

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import supermimic.tasks  # noqa: F401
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
from perceptive_wbc import (
  SCAN_NX,
  SCAN_NY,
  _FRONT_X_SLICE,
  _FRONT_Y_SLICE,
  _UNDER_X_IDX,
  _UNDER_Y_IDX,
  distances_to_height_scan,
  mirror_height_scan,
)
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

# G1 joint groups in 29-DoF ordering (0..11 legs, 12..14 waist, 15..28 arms)
_HIP_YAW_ROLL_IDX = (1, 2, 7, 8)
_WAIST_IDX = (12, 13, 14)
_ARM_IDX = tuple(range(15, 29))


class RunningNorm(nn.Module):
  """Exportable running mean/std normalizer (frozen at eval/ONNX export)."""

  def __init__(self, dim: int, clip: float = 5.0):
    super().__init__()
    self.clip = clip
    self.register_buffer("mean", torch.zeros(dim))
    self.register_buffer("var", torch.ones(dim))
    self.register_buffer("count", torch.tensor(1e-4))

  @torch.no_grad()
  def update(self, x: torch.Tensor) -> None:
    flat = x.reshape(-1, x.shape[-1]).float()
    b_mean = flat.mean(dim=0)
    b_var = flat.var(dim=0, unbiased=False)
    b_cnt = float(flat.shape[0])
    delta = b_mean - self.mean
    tot = self.count + b_cnt
    self.mean.add_(delta * (b_cnt / tot))
    m_a = self.var * self.count
    m_b = b_var * b_cnt
    self.var.copy_((m_a + m_b + (delta**2) * self.count * b_cnt / tot) / tot)
    self.count.copy_(tot)

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    return ((x - self.mean) / torch.sqrt(self.var + 1e-5)).clamp(-self.clip, self.clip)


class CurriculumStairsActor(nn.Module):
  """Compact ~550K perceptive actor consuming [hist(10,93), cmd_4d(4), h_scan(63)] -> action(29)."""

  def __init__(self, obs_dim: int = 93, hist_len: int = 10, scan_dim: int = SCAN_NUM_RAYS):
    super().__init__()
    self.obs_dim = obs_dim
    self.hist_len = hist_len
    self.scan_dim = scan_dim

    self.obs_norm = RunningNorm(obs_dim, clip=5.0)
    self.hist_enc = nn.Sequential(
      nn.Linear(hist_len * obs_dim, 256),
      nn.LayerNorm(256),
      nn.ELU(),
    )
    self.scan_enc = nn.Sequential(
      nn.Linear(scan_dim, 128),
      nn.LayerNorm(128),
      nn.ELU(),
      nn.Linear(128, 96),
      nn.LayerNorm(96),
      nn.ELU(),
    )
    self.trunk = nn.Sequential(
      nn.Linear(256 + 96 + 4, 384),
      nn.LayerNorm(384),
      nn.ELU(),
      nn.Linear(384, 256),
      nn.LayerNorm(256),
      nn.ELU(),
      nn.Linear(256, 128),
      nn.LayerNorm(128),
      nn.ELU(),
      nn.Linear(128, 29),
    )
    # Orthogonal init with small last-layer scale for smooth early exploration
    for m in self.modules():
      if isinstance(m, nn.Linear):
        nn.init.orthogonal_(m.weight, gain=math.sqrt(2.0))
        nn.init.zeros_(m.bias)
    nn.init.orthogonal_(self.trunk[-1].weight, gain=0.05)

    self.log_std = nn.Parameter(torch.full((29,), -0.70, dtype=torch.float32))

    self.register_buffer("obs_perm", torch.tensor(OBS93_MIRROR_PERM, dtype=torch.long))
    self.register_buffer("obs_sign", torch.tensor(OBS93_MIRROR_SIGN, dtype=torch.float32))
    self.register_buffer("act_perm", torch.tensor(MIRROR_PERM_29, dtype=torch.long))
    self.register_buffer("act_sign", torch.tensor(MIRROR_SIGN_29, dtype=torch.float32))
    self.register_buffer("cmd_sign", torch.tensor(CMD4D_MIRROR_SIGN, dtype=torch.float32))

  def mean_action(
    self, hist: torch.Tensor, cmd_4d: torch.Tensor, h_scan: torch.Tensor
  ) -> torch.Tensor:
    hist_n = self.obs_norm(hist).flatten(start_dim=1)
    hf = self.hist_enc(hist_n)
    sf = self.scan_enc(h_scan)
    return self.trunk(torch.cat([hf, sf, cmd_4d], dim=-1))

  def act_dist(
    self, hist: torch.Tensor, cmd_4d: torch.Tensor, h_scan: torch.Tensor
  ) -> tuple[torch.Tensor, torch.Tensor]:
    mean = self.mean_action(hist, cmd_4d, h_scan)
    std = self.log_std.clamp(-2.4, -0.15).exp().expand_as(mean)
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


class CurriculumStairsDeployOnnx(nn.Module):
  """Flat-input ONNX graph: cat([term_major_history(930), cmd_4d(4), h_scan(63)]) -> actions(29)."""

  def __init__(self, actor: CurriculumStairsActor, term_widths: list[int]):
    super().__init__()
    self.obs_norm = actor.obs_norm
    self.hist_enc = actor.hist_enc
    self.scan_enc = actor.scan_enc
    self.trunk = actor.trunk
    self.term_widths = list(term_widths)
    self.history_len = 10
    self.hist_flat_dim = 10 * sum(self.term_widths)

  def forward(self, obs: torch.Tensor) -> torch.Tensor:
    bsz = obs.shape[0]
    hist_tm = obs[:, : self.hist_flat_dim]
    cmd_4d = obs[:, self.hist_flat_dim : self.hist_flat_dim + 4]
    h_scan = obs[:, self.hist_flat_dim + 4 : self.hist_flat_dim + 4 + SCAN_NUM_RAYS]

    chunks = []
    off = 0
    for w in self.term_widths:
      span = self.history_len * w
      chunks.append(hist_tm[:, off : off + span].view(bsz, self.history_len, w))
      off += span
    hist = torch.cat(chunks, dim=-1)  # [B, 10, 93]

    hist_n = self.obs_norm(hist).flatten(start_dim=1)
    hf = self.hist_enc(hist_n)
    sf = self.scan_enc(h_scan)
    return self.trunk(torch.cat([hf, sf, cmd_4d], dim=-1))


def create_curriculum_stairs_env(motions_glob: str, num_envs: int, device: str) -> ManagerBasedRlEnv:
  """Build 8-level auto-curriculum GPU `mjlab` env: 3.5cm -> 16.5cm stairs + gaps + flat."""
  npzs = sorted(glob.glob(motions_glob))
  if not npzs:
    npzs = sorted(glob.glob("../motions/multi/*.npz"))
  assert npzs, f"No motion npz files found for {motions_glob}"

  cfg = load_env_cfg("SuperMimic-MaxCoord-G1")
  cfg.commands["motion"].motion_file = npzs[0]
  cfg.scene.num_envs = num_envs
  cfg.episode_length_s = 18.0
  cfg.terminations = {"time_out": cfg.terminations["time_out"]}

  cfg.scene.terrain = mt.TerrainEntityCfg(
    terrain_type="generator",
    terrain_generator=mt.TerrainGeneratorCfg(
      size=(8.0, 8.0),
      border_width=2.0,
      num_rows=8,
      num_cols=6,
      curriculum=True,
      sub_terrains={
        "stairs_up": mt.BoxInvertedPyramidStairsTerrainCfg(
          proportion=0.50,
          step_height_range=(0.035, 0.165),
          step_width=0.33,
          platform_width=1.0,
          border_width=0.4,
        ),
        "stairs_dn": mt.BoxPyramidStairsTerrainCfg(
          proportion=0.25,
          step_height_range=(0.035, 0.165),
          step_width=0.33,
          platform_width=1.0,
          border_width=0.4,
        ),
        "gaps_stones": mt.BoxSteppingStonesTerrainCfg(
          proportion=0.15,
          stone_size_range=(0.50, 0.72),
          stone_distance_range=(0.12, 0.30),
          stone_height=0.25,
          stone_height_variation=0.04,
          floor_depth=1.2,
          displacement_range=0.03,
          platform_width=1.2,
          border_width=0.4,
        ),
        "flat": mt.BoxFlatTerrainCfg(proportion=0.10),
      },
    ),
  )

  scan_cfg = RayCastSensorCfg(
    name="height_scan",
    frame=ObjRef(type="body", name="pelvis", entity="robot"),
    pattern=GridPatternCfg(size=SCAN_SIZE, resolution=SCAN_RES, offset=SCAN_OFFSET),
    ray_alignment="yaw",
    max_distance=4.0,
    exclude_parent_body=True,
    include_geom_groups=(0, 2),
  )
  cfg.scene.sensors = tuple(cfg.scene.sensors) + (scan_cfg,)
  return ManagerBasedRlEnv(cfg=cfg, device=device)


def sample_stairs_commands(n: int, device: str) -> torch.Tensor:
  """Command distribution focused on brisk stair ascent/descent & omnidirectional agility."""
  cmd = torch.zeros((n, 4), device=device)
  u = torch.rand(n, device=device)
  # 85% forward/omni climbing & marching
  m_walk = u < 0.85
  nw = int(m_walk.sum().item())
  if nw > 0:
    vx = torch.empty(nw, device=device).uniform_(0.40, 1.00)
    vy = torch.empty(nw, device=device).uniform_(-0.25, 0.25) * (torch.rand(nw, device=device) < 0.25).float()
    wz = torch.empty(nw, device=device).uniform_(-0.70, 0.70) * (torch.rand(nw, device=device) < 0.40).float()
    h = torch.empty(nw, device=device).uniform_(0.71, 0.76)
    cmd[m_walk] = torch.stack([vx, vy, wz, h], dim=-1)
  # 10% moderate crouch
  m_ck = (u >= 0.85) & (u < 0.95)
  nc = int(m_ck.sum().item())
  if nc > 0:
    vx = torch.empty(nc, device=device).uniform_(0.30, 0.65)
    h = torch.empty(nc, device=device).uniform_(0.54, 0.68)
    cmd[m_ck] = torch.stack([vx, torch.zeros(nc, device=device), torch.zeros(nc, device=device), h], dim=-1)
  # 5% stand
  m_st = u >= 0.95
  ns = int(m_st.sum().item())
  if ns > 0:
    cmd[m_st, 3] = 0.73
  return cmd


def compute_curriculum_reward(
  robot,
  h_scan_clean: torch.Tensor,
  cmd_4d: torch.Tensor,
  act: torch.Tensor,
  prev_act: torch.Tensor,
  prev2_act: torch.Tensor,
  default_jpos: torch.Tensor,
  feet_air_time: torch.Tensor,
  la_idx: int,
  ra_idx: int,
  torso_idx: int,
  env_origins_z: torch.Tensor,
  dt: float = 0.02,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
  """Legged-Gym style dense bipedal stair-climbing reward with feet air-time & anti-stall gating."""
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

  # 1. Velocity tracking (primary driver, strong anti-stall!)
  v_err_sq = ((v_heading[:, :2] - cmd_4d[:, :2]) ** 2).sum(dim=-1)
  vel_gate = torch.exp(-v_err_sq / (0.45**2))
  rew_lin = 3.5 * torch.exp(-v_err_sq / (0.30**2)) - 1.2 * charbonnier_penalty(
    torch.sqrt(v_err_sq + 1e-6), delta=0.20
  )
  wz_err_sq = (root_ang_vel[:, 2] - cmd_4d[:, 2]) ** 2
  rew_yaw = 1.5 * torch.exp(-wz_err_sq / 0.35) * (0.20 + 0.80 * vel_gate)

  # 2. Terrain-relative pelvis height directly from raycast under pelvis
  scan_grid = h_scan_clean.view(-1, SCAN_NY, SCAN_NX)
  h_under = scan_grid[:, _UNDER_Y_IDX, _UNDER_X_IDX]
  front_patch = scan_grid[:, _FRONT_Y_SLICE, _FRONT_X_SLICE]
  h_ahead_max = front_patch.amax(dim=(1, 2))
  h_ahead_min = front_patch.amin(dim=(1, 2))

  z_sole_l = body_pos[:, la_idx, 2] - G1_ANKLE_SOLE_OFFSET
  z_sole_r = body_pos[:, ra_idx, 2] - G1_ANKLE_SOLE_OFFSET
  z_stance = torch.minimum(z_sole_l, z_sole_r)
  h_rel_terrain = torch.where(h_under > -0.35, 0.72 - h_under, root_pos[:, 2] - z_stance)
  h_rel = root_pos[:, 2] - z_stance
  h_err = h_rel_terrain - cmd_4d[:, 3]
  rew_height = 1.5 * torch.exp(-(h_err**2) / (0.085**2)) * (0.20 + 0.80 * vel_gate) - 2.0 * (h_err**2)

  # 3. Feet Air-Time Reward (produces crisp alternating bipedal stepping!)
  cmd_speed = cmd_4d[:, :2].norm(dim=-1) + 0.25 * cmd_4d[:, 2].abs()
  is_moving = (cmd_speed > 0.12).float()
  # Approximate stance contact via low vertical foot velocity & sole near lower foot
  z_soles = torch.stack([z_sole_l, z_sole_r], dim=-1)
  vz_soles = torch.stack([body_lin_vel[:, la_idx, 2].abs(), body_lin_vel[:, ra_idx, 2].abs()], dim=-1)
  vxy_soles = torch.stack(
    [body_lin_vel[:, la_idx, :2].norm(dim=-1), body_lin_vel[:, ra_idx, :2].norm(dim=-1)], dim=-1
  )
  # Foot is in contact when moving slowly relative to ground
  in_contact = (vxy_soles < 0.25) & (vz_soles < 0.20)
  first_contact = (feet_air_time > 0.0) & in_contact
  feet_air_time = feet_air_time + dt
  rew_air_time = (
    ((feet_air_time - 0.28).clamp(-0.20, 0.25) * first_contact.float()).sum(dim=-1) * is_moving * 2.2
  )
  feet_air_time = feet_air_time * (~in_contact).float()

  # 4. Perceptive Dynamic Swing Clearance for 15cm risers
  step_up_ahead = (h_ahead_max - h_under).clamp(0.0, 0.24)
  gap_ahead = (h_ahead_min < -0.25).float()
  h_clear_target = (0.09 + 1.15 * step_up_ahead + 0.04 * gap_ahead) * is_moving

  dz_l = torch.relu(z_sole_l - z_sole_r)
  dz_r = torch.relu(z_sole_r - z_sole_l)
  swing_l = (~in_contact[:, 0]).float()
  swing_r = (~in_contact[:, 1]).float()
  scuff_pen = is_moving * (
    swing_l * (torch.relu(h_clear_target - dz_l) ** 2)
    + swing_r * (torch.relu(h_clear_target - dz_r) ** 2)
  )
  # Foot clearance reward: directly reward lifting swing foot toward target height!
  lift_rew = is_moving * 1.4 * (
    swing_l * torch.minimum(dz_l, h_clear_target) + swing_r * torch.minimum(dz_r, h_clear_target)
  )

  # 5. Posture, natural upper-body pose & foot flatness
  tq = body_quat[:, torso_idx]
  torso_up = 1.0 - 2.0 * (tq[:, 1] ** 2 + tq[:, 2] ** 2)
  rq = root_quat
  root_up = 1.0 - 2.0 * (rq[:, 1] ** 2 + rq[:, 2] ** 2)
  ori_pen = 5.0 * ((1.0 - torso_up) ** 2 + (1.0 - root_up) ** 2)

  lq = body_quat[:, la_idx]
  rq_f = body_quat[:, ra_idx]
  l_up = 1.0 - 2.0 * (lq[:, 1] ** 2 + lq[:, 2] ** 2)
  r_up = 1.0 - 2.0 * (rq_f[:, 1] ** 2 + rq_f[:, 2] ** 2)
  foot_flat_pen = 0.8 * ((1.0 - l_up) ** 2 + (1.0 - r_up) ** 2)

  # Keep arms, waist, and hip roll/yaw close to natural default pose
  j_err = jpos - default_jpos
  arm_pen = 0.14 * (j_err[:, _ARM_IDX] ** 2).sum(dim=-1)
  waist_pen = 0.18 * (j_err[:, _WAIST_IDX] ** 2).sum(dim=-1)
  hip_pen = 0.22 * (j_err[:, _HIP_YAW_ROLL_IDX] ** 2).sum(dim=-1)

  # 6. Smoothness (action rate + jerk + joint vel)
  act_rate = ((act - prev_act) ** 2).sum(dim=-1)
  act_jerk = ((act - 2.0 * prev_act + prev2_act) ** 2).sum(dim=-1)
  jvel_pen = (jvel**2).mean(dim=-1)

  # Anti-stall penalty when commanded forward
  anti_stall = 1.8 * (cmd_4d[:, 0] > 0.20).float() * torch.relu(0.25 - v_heading[:, 0])

  # 7. Termination
  fell_tilted = (torso_up < 0.50) | (root_up < 0.50)
  fell_collapsed = h_rel < 0.28
  fell_into_pit = (z_stance < (env_origins_z - 0.55)) & (h_under < -0.45)
  terminated = fell_tilted | fell_collapsed | fell_into_pit

  rew = (
    rew_lin
    + rew_yaw
    + rew_height
    + rew_air_time
    + lift_rew
    - anti_stall
    - 12.0 * scuff_pen
    - ori_pen
    - foot_flat_pen
    - arm_pen
    - waist_pen
    - hip_pen
    - 0.015 * act_rate
    - 0.008 * act_jerk
    - 0.0015 * jvel_pen
    - 5.0 * terminated.float()
  )
  return rew, terminated, feet_air_time


def run_train(args) -> None:
  """Train Auto-Curriculum Asymmetric PPO for 15cm Architectural Stairs & Gaps."""
  os.environ["WANDB_MODE"] = "disabled"
  torch.manual_seed(42)
  device = "cuda:0"

  env = create_curriculum_stairs_env(args.motions, args.num_envs, device)
  try:
    env.sim.wp_model.opt.warn_overflow = 0
  except Exception:
    pass
  robot = env.scene["robot"]
  terr = env.scene.terrain
  t_origins = terr.terrain_origins  # [num_rows=8, num_cols=6, 3]
  max_row = t_origins.shape[0] - 1
  scan_sensor = env.scene["height_scan"]
  body_names = list(robot.body_names)
  la_idx = body_names.index("left_ankle_roll_link")
  ra_idx = body_names.index("right_ankle_roll_link")
  torso_idx = body_names.index("torso_link")
  default_jpos = robot.data.default_joint_pos[0].clone()

  n_envs = args.num_envs
  # Initialize all envs at curriculum level 0 (3.5cm stairs) and promote automatically!
  curr_levels = torch.zeros(n_envs, dtype=torch.long, device=device)

  def _reset_at_levels(env_ids: torch.Tensor) -> None:
    if env_ids.numel() == 0:
      return
    k = env_ids.numel()
    rows = curr_levels[env_ids].clamp(0, max_row)
    cols = terr.terrain_types[env_ids]
    terr.terrain_levels[env_ids] = rows
    origins = t_origins[rows, cols]
    env.scene.env_origins[env_ids] = origins

    def_r = robot.data.default_root_state[env_ids].clone()
    def_r[:, 0:2] = origins[:, 0:2] + (torch.rand(k, 2, device=device) - 0.5) * 0.25
    def_r[:, 2] = origins[:, 2] + 0.765
    yaw_r = (torch.rand(k, device=device) * 2.0 - 1.0) * math.pi
    def_r[:, 3] = torch.cos(0.5 * yaw_r)
    def_r[:, 4:6] = 0.0
    def_r[:, 6] = torch.sin(0.5 * yaw_r)
    def_r[:, 7:] = 0.0
    robot.write_root_state_to_sim(def_r, env_ids=env_ids)
    robot.write_joint_state_to_sim(
      robot.data.default_joint_pos[env_ids].clone(),
      torch.zeros_like(robot.data.default_joint_vel[env_ids]),
      env_ids=env_ids,
    )
    env.sim.forward()
    env.sim.sense()
    env.observation_manager.compute(update_history=True)

  actor = CurriculumStairsActor().to(device)
  # Privileged critic: actor_obs(93) + base_lin_vel(3) + cmd_4d(4) + h_scan(63) + foot_dz(2) + foot_vz(2) + level(1) = 168
  critic_dim = 93 + 3 + 4 + SCAN_NUM_RAYS + 2 + 2 + 1
  critic = SmoothTwinCritic(critic_dim, hidden_dims=(512, 256)).to(device)

  lr = args.lr
  actor_opt = torch.optim.AdamW(actor.parameters(), lr=lr, weight_decay=1e-4, betas=(0.9, 0.99))
  critic_opt = torch.optim.AdamW(critic.parameters(), lr=8e-4, weight_decay=1e-4, betas=(0.9, 0.99))

  out_dir = args.output_dir.expanduser().resolve()
  out_dir.mkdir(parents=True, exist_ok=True)

  rollout_steps = args.rollout_steps
  env.reset()
  _reset_at_levels(torch.arange(n_envs, device=device))
  obs_dict = env.observation_manager.compute()
  curr_obs93 = obs_dict["actor"].clone()
  curr_obs93[:, -29:] = 0.0
  hist_buf = curr_obs93.unsqueeze(1).repeat(1, 10, 1)

  cmd_4d = sample_stairs_commands(n_envs, device)
  cmd_timer = torch.randint(120, 260, (n_envs,), device=device)
  delay_steps = torch.randint(0, 2, (n_envs,), device=device)  # 0 or 20ms DR
  act_p1 = torch.zeros((n_envs, 29), device=device)
  act_p2 = torch.zeros((n_envs, 29), device=device)
  feet_air_time = torch.zeros((n_envs, 2), device=device)
  env_origins = env.scene.env_origins.clone()

  buf_hist = torch.zeros((rollout_steps, n_envs, 10, 93), device=device)
  buf_cmd = torch.zeros((rollout_steps, n_envs, 4), device=device)
  buf_scan = torch.zeros((rollout_steps, n_envs, SCAN_NUM_RAYS), device=device)
  buf_cobs = torch.zeros((rollout_steps, n_envs, critic_dim), device=device)
  buf_act = torch.zeros((rollout_steps, n_envs, 29), device=device)
  buf_logp = torch.zeros((rollout_steps, n_envs), device=device)
  buf_rew = torch.zeros((rollout_steps, n_envs), device=device)
  buf_done = torch.zeros((rollout_steps, n_envs), device=device)
  buf_val = torch.zeros((rollout_steps, n_envs), device=device)

  n_params = sum(p.numel() for p in actor.parameters())
  print(
    f"[INFO] Starting Teacher-to-Student Auto-Curriculum 15cm Stairs PPO: {args.iters} iters x "
    f"{rollout_steps} steps x {n_envs} envs (actor={n_params / 1e3:.0f}K params)",
    flush=True,
  )

  # Stage 1: Fast 30-iter Online DAgger / BC Warm-Start from Unified Flagship (~40s)!
  # Gives the compact 550K actor instant walking & 5cm stair skills before PPO curriculum begins.
  teacher_ckpt = Path("logs/SuperMimic-MaxCoord-G1/unified_flagship_g1")
  if (teacher_ckpt / "actor_loco4d.pt").exists():
    from perceptive_wbc import build_base_flagship_actor
    from wbc_core import clamp_norm_obs

    teacher = build_base_flagship_actor(teacher_ckpt, device).eval()
    for p in teacher.parameters():
      p.requires_grad_(False)
    bc_opt = torch.optim.AdamW(actor.parameters(), lr=1.5e-3, weight_decay=1e-4)
    print("[STAGE 1] Running 30-iter Online DAgger BC warm-start from Unified Flagship...", flush=True)
    for bc_it in range(30):
      bc_hists, bc_cmds, bc_scans, bc_tacts = [], [], [], []
      with torch.no_grad():
        for _ in range(16):
          actor.obs_norm.update(curr_obs93)
          h_sc = distances_to_height_scan(scan_sensor.data.distances)
          hf_t = clamp_norm_obs(teacher.obs_normalizer(hist_buf)).flatten(start_dim=1)
          z_t = teacher.encode_cmd4d(cmd_4d, hf_t)
          t_act = teacher.decoder(torch.cat([z_t, hf_t], dim=-1))

          bc_hists.append(hist_buf.clone())
          bc_cmds.append(cmd_4d.clone())
          bc_scans.append(h_sc.clone())
          bc_tacts.append(t_act.clone())

          # DAgger beta decay: 100% teacher early -> 50% student late
          beta = max(0.35, 1.0 - bc_it / 30.0)
          s_act = actor.mean_action(hist_buf, cmd_4d, h_sc)
          exec_a = torch.where((torch.rand(n_envs, 1, device=device) < beta), t_act, s_act)
          next_obs_dict, _, env_term, env_trunc, _ = env.step(exec_a)
          _, my_term, _ = compute_curriculum_reward(
            robot, h_sc, cmd_4d, exec_a, act_p1, act_p2, default_jpos, feet_air_time,
            la_idx, ra_idx, torso_idx, env_origins[:, 2],
          )
          dm = my_term | env_term.bool() | env_trunc.bool()
          if dm.any():
            d_ids = dm.nonzero(as_tuple=False).squeeze(-1)
            need_r = my_term & ~(env_term.bool() | env_trunc.bool())
            if need_r.any():
              env._reset_idx(need_r.nonzero(as_tuple=False).squeeze(-1))
            _reset_at_levels(d_ids)
            next_obs_dict = env.observation_manager.compute()
            cmd_4d[d_ids] = sample_stairs_commands(len(d_ids), device)
            act_p1[d_ids] = 0.0
            act_p2[d_ids] = 0.0
            env_origins[d_ids] = env.scene.env_origins[d_ids]
          act_p2 = act_p1.clone()
          act_p1 = exec_a.clone()
          curr_obs93 = next_obs_dict["actor"].clone()
          curr_obs93[:, -29:] = act_p1
          hist_buf = torch.roll(hist_buf, shifts=-1, dims=1)
          hist_buf[:, -1] = curr_obs93
          if dm.any():
            d_ids = dm.nonzero(as_tuple=False).squeeze(-1)
            curr_obs93[d_ids, -29:] = 0.0
            hist_buf[d_ids] = curr_obs93[d_ids].unsqueeze(1).repeat(1, 10, 1)

      bh = torch.cat(bc_hists, dim=0)
      bc = torch.cat(bc_cmds, dim=0)
      bs = torch.cat(bc_scans, dim=0)
      ba = torch.cat(bc_tacts, dim=0)
      actor.train()
      perm = torch.randperm(len(ba), device=device)
      bc_losses = []
      for i in range(0, len(ba), 1024):
        idx = perm[i : i + 1024]
        pred_a = actor.mean_action(bh[idx], bc[idx], bs[idx])
        loss_bc = nn.functional.mse_loss(pred_a, ba[idx]) + 0.10 * actor.symmetry_loss(bh[idx], bc[idx], bs[idx], pred_a)
        bc_opt.zero_grad(set_to_none=True)
        loss_bc.backward()
        sanitize_and_clip_grads_(list(actor.parameters()), max_norm=1.0, clip_value=0.5)
        bc_opt.step()
        bc_losses.append(float(loss_bc.item()))
      if bc_it % 10 == 0 or bc_it == 29:
        print(f"  [BC {bc_it:2d}/29] action_mse={np.mean(bc_losses):.4f}", flush=True)
    del teacher, bc_opt
    # Start PPO with tight exploration std (~0.20) since student already walks cleanly!
    with torch.no_grad():
      actor.log_std.fill_(-1.60)
    torch.cuda.empty_cache()
    _reset_at_levels(torch.arange(n_envs, device=device))
    curr_obs93 = env.observation_manager.compute()["actor"].clone()
    curr_obs93[:, -29:] = 0.0
    hist_buf = curr_obs93.unsqueeze(1).repeat(1, 10, 1)
    act_p1.zero_()
    act_p2.zero_()
    feet_air_time.zero_()
    print("[STAGE 2] Launching Full-Parameter Auto-Curriculum PPO (3.5cm -> 16.5cm)...", flush=True)

  t_start = time.time()
  t_log = t_start
  ep_lens = torch.zeros(n_envs, device=device)
  ep_rets = torch.zeros(n_envs, device=device)
  recent_ret: list[float] = []
  recent_len: list[float] = []
  level_history: list[dict] = []

  for it in range(args.iters):
    actor.eval()
    critic.eval()
    with torch.no_grad():
      for t in range(rollout_steps):
        if it < 400:
          actor.obs_norm.update(curr_obs93)

        h_scan_clean = distances_to_height_scan(scan_sensor.data.distances)
        noise = torch.randn_like(h_scan_clean) * 0.015
        drop = torch.rand_like(h_scan_clean) < 0.02
        h_scan_noisy = torch.where(drop, torch.full_like(h_scan_clean, -0.60), h_scan_clean + noise).clamp(-0.60, 0.50)

        bp = robot.data.body_link_pos_w
        bv = robot.data.body_link_lin_vel_w
        z_sl = (bp[:, la_idx, 2] - G1_ANKLE_SOLE_OFFSET) - robot.data.root_link_pos_w[:, 2]
        z_sr = (bp[:, ra_idx, 2] - G1_ANKLE_SOLE_OFFSET) - robot.data.root_link_pos_w[:, 2]
        vz_l = bv[:, la_idx, 2]
        vz_r = bv[:, ra_idx, 2]
        lvl_f = curr_levels.float().unsqueeze(-1) / float(max_row)
        c_obs = torch.cat(
          [
            curr_obs93,
            robot.data.root_link_lin_vel_w,
            cmd_4d,
            h_scan_clean,
            z_sl.unsqueeze(-1),
            z_sr.unsqueeze(-1),
            vz_l.unsqueeze(-1),
            vz_r.unsqueeze(-1),
            lvl_f,
          ],
          dim=-1,
        )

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

        exec_act = torch.where((delay_steps == 0).unsqueeze(-1), pol_act, act_p1)
        next_obs_dict, _, env_term, env_trunc, _ = env.step(exec_act)
        env_dones = env_term.bool() | env_trunc.bool()
        rew, my_term, feet_air_time = compute_curriculum_reward(
          robot,
          h_scan_clean,
          cmd_4d,
          pol_act,
          act_p1,
          act_p2,
          default_jpos,
          feet_air_time,
          la_idx,
          ra_idx,
          torso_idx,
          env_origins[:, 2],
        )
        done_mask = my_term | env_dones

        buf_rew[t] = rew
        buf_done[t] = my_term.float()
        ep_rets += rew
        ep_lens += 1.0

        if done_mask.any():
          d_ids = done_mask.nonzero(as_tuple=False).squeeze(-1)
          recent_ret.extend(ep_rets[d_ids].tolist())
          recent_len.extend(ep_lens[d_ids].tolist())

          # Auto-curriculum promotion / demotion based on distance traversed on terrain!
          disp_xy = (robot.data.root_link_pos_w[d_ids, :2] - env_origins[d_ids, :2]).norm(dim=-1)
          promote = disp_xy > 2.0
          demote = (disp_xy < 0.85) & my_term[d_ids]
          new_lvls = curr_levels[d_ids] + promote.long() - demote.long()
          # Once reaching max level, occasionally wrap to random level so lower stairs stay sharp
          at_top = new_lvls > max_row
          rand_lvls = torch.randint(0, max_row + 1, (len(d_ids),), device=device)
          curr_levels[d_ids] = torch.where(at_top, rand_lvls, new_lvls.clamp(0, max_row))

          ep_rets[d_ids] = 0.0
          ep_lens[d_ids] = 0.0
          feet_air_time[d_ids] = 0.0

          need_reset = my_term & ~env_dones
          if need_reset.any():
            env._reset_idx(need_reset.nonzero(as_tuple=False).squeeze(-1))
          _reset_at_levels(d_ids)
          next_obs_dict = env.observation_manager.compute()

          cmd_4d[d_ids] = sample_stairs_commands(len(d_ids), device)
          cmd_timer[d_ids] = torch.randint(120, 260, (len(d_ids),), device=device)
          delay_steps[d_ids] = torch.randint(0, 2, (len(d_ids),), device=device)
          act_p1[d_ids] = 0.0
          act_p2[d_ids] = 0.0
          env_origins[d_ids] = env.scene.env_origins[d_ids]

        act_p2 = act_p1.clone()
        act_p1 = pol_act.clone()
        curr_obs93 = next_obs_dict["actor"].clone()
        curr_obs93[:, -29:] = act_p1
        hist_buf = torch.roll(hist_buf, shifts=-1, dims=1)
        hist_buf[:, -1] = curr_obs93
        if done_mask.any():
          d_ids = done_mask.nonzero(as_tuple=False).squeeze(-1)
          curr_obs93[d_ids, -29:] = 0.0
          hist_buf[d_ids] = curr_obs93[d_ids].unsqueeze(1).repeat(1, 10, 1)

        cmd_timer -= 1
        need_cmd = cmd_timer <= 0
        if need_cmd.any():
          c_ids = need_cmd.nonzero(as_tuple=False).squeeze(-1)
          cmd_4d[c_ids] = sample_stairs_commands(len(c_ids), device)
          cmd_timer[c_ids] = torch.randint(120, 260, (len(c_ids),), device=device)

      # Bootstrap value & GAE
      h_scan_last = distances_to_height_scan(scan_sensor.data.distances)
      bp = robot.data.body_link_pos_w
      bv = robot.data.body_link_lin_vel_w
      z_sl = (bp[:, la_idx, 2] - G1_ANKLE_SOLE_OFFSET) - robot.data.root_link_pos_w[:, 2]
      z_sr = (bp[:, ra_idx, 2] - G1_ANKLE_SOLE_OFFSET) - robot.data.root_link_pos_w[:, 2]
      last_cobs = torch.cat(
        [
          curr_obs93,
          robot.data.root_link_lin_vel_w,
          cmd_4d,
          h_scan_last,
          z_sl.unsqueeze(-1),
          z_sr.unsqueeze(-1),
          bv[:, la_idx, 2].unsqueeze(-1),
          bv[:, ra_idx, 2].unsqueeze(-1),
          curr_levels.float().unsqueeze(-1) / float(max_row),
        ],
        dim=-1,
      )
      last_val = critic(last_cobs).squeeze(-1)

      adv = torch.zeros_like(buf_rew)
      gae = torch.zeros(n_envs, device=device)
      gamma, lam = 0.99, 0.95
      for t in reversed(range(rollout_steps)):
        next_v = last_val if t == rollout_steps - 1 else buf_val[t + 1]
        non_term = 1.0 - buf_done[t]
        delta = buf_rew[t] + gamma * next_v * non_term - buf_val[t]
        gae = delta + gamma * lam * non_term * gae
        adv[t] = gae
      ret = adv + buf_val
      adv = (adv - adv.mean()) / (adv.std() + 1e-6)

    # PPO Minibatch Update with RSL-RL Adaptive KL LR Schedule
    actor.train()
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
    v_losses, sym_losses, kls = [], [], []

    for _ in range(args.ppo_epochs):
      perm = torch.randperm(total_n, device=device)
      for i in range(0, total_n, mb_size):
        idx = perm[i : i + mb_size]
        h_mb, c_mb, s_mb = flat_hist[idx], flat_cmd[idx], flat_scan[idx]
        a_mb, old_lp, adv_mb, ret_mb, co_mb = (
          flat_act[idx],
          flat_logp[idx],
          flat_adv[idx],
          flat_ret[idx],
          flat_cobs[idx],
        )

        mean, std = actor.act_dist(h_mb, c_mb, s_mb)
        dist = torch.distributions.Normal(mean, std)
        new_lp = dist.log_prob(a_mb).sum(dim=-1)
        entropy = dist.entropy().sum(dim=-1).mean()

        ratio = (new_lp - old_lp).clamp(-4.0, 4.0).exp()
        pi_loss = -torch.minimum(ratio * adv_mb, ratio.clamp(0.8, 1.2) * adv_mb).mean()
        sym_l = actor.symmetry_loss(h_mb, c_mb, s_mb, mean)

        loss = pi_loss - 0.005 * entropy + 0.25 * sym_l
        actor_opt.zero_grad(set_to_none=True)
        loss.backward()
        sanitize_and_clip_grads_(list(actor.parameters()), max_norm=1.0, clip_value=0.5)
        actor_opt.step()

        v1, v2 = critic.both(co_mb)
        vf_loss = nn.functional.smooth_l1_loss(v1.squeeze(-1), ret_mb, beta=2.0) + nn.functional.smooth_l1_loss(
          v2.squeeze(-1), ret_mb, beta=2.0
        )
        critic_opt.zero_grad(set_to_none=True)
        vf_loss.backward()
        sanitize_and_clip_grads_(list(critic.parameters()), max_norm=1.0, clip_value=0.5)
        critic_opt.step()

        v_losses.append(float(vf_loss.item()))
        sym_losses.append(float(sym_l.item()))
        kls.append(float(((ratio - 1.0) - (new_lp - old_lp)).mean().item()))

    mean_kl = float(np.mean(kls))
    if mean_kl > 0.025:
      lr = max(2e-5, lr / 1.4)
    elif mean_kl < 0.006:
      lr = min(1.5e-3, lr * 1.4)
    for pg in actor_opt.param_groups:
      pg["lr"] = lr

    if it % 25 == 0 or it == args.iters - 1:
      dt_w = time.time() - t_log
      t_log = time.time()
      m_ret = float(np.mean(recent_ret[-250:])) if recent_ret else float(buf_rew.sum(0).mean().item())
      m_len = float(np.mean(recent_len[-250:])) if recent_len else float(rollout_steps)
      m_lvl = float(curr_levels.float().mean().item())
      max_l = int(curr_levels.max().item())
      std_m = float(actor.log_std.clamp(-2.4, -0.15).exp().mean().item())
      est_cm = 3.5 + (16.5 - 3.5) * (m_lvl / max_row)
      level_history.append({"iter": it, "mean_level": round(m_lvl, 2), "est_step_cm": round(est_cm, 1), "ep_len": round(m_len, 1), "ep_ret": round(m_ret, 1)})
      print(
        f"[Iter {it:4d}/{args.iters - 1}] wall={dt_w:4.1f}s | lvl={m_lvl:.2f}/{max_row} (~{est_cm:4.1f}cm) "
        f"max={max_l} | ep_ret={m_ret:6.1f} | ep_len={m_len:5.1f} | vf={np.mean(v_losses):.2f} | "
        f"sym={np.mean(sym_losses):.4f} | kl={mean_kl:.4f} | lr={lr:.1e} | std={std_m:.3f}",
        flush=True,
      )

    if (it > 0 and it % 200 == 0) or it == args.iters - 1:
      torch.save(actor.state_dict(), out_dir / "actor_arch_stairs.pt")
      torch.save(critic.state_dict(), out_dir / "critic_arch_stairs.pt")
      (out_dir / "curriculum_history.json").write_text(json.dumps(level_history, indent=2), encoding="utf-8")
      print(f"[SAVE] Curriculum Stairs checkpoint at iter {it} -> {out_dir}", flush=True)

  print(f"[DONE] Curriculum Stairs training finished in {(time.time() - t_start) / 60.0:.1f} min.", flush=True)
  env.close()


def export_curriculum_onnx(ckpt_dir: Path, onnx_path: Path) -> None:
  actor = CurriculumStairsActor().cpu()
  actor.load_state_dict(torch.load(ckpt_dir / "actor_arch_stairs.pt", map_location="cpu"), strict=True)
  actor.eval()

  deploy_mod = CurriculumStairsDeployOnnx(actor, [3, 3, 29, 29, 29]).cpu().eval()
  dummy = torch.zeros((1, 930 + 4 + SCAN_NUM_RAYS), dtype=torch.float32)
  onnx_path.parent.mkdir(parents=True, exist_ok=True)
  torch.onnx.export(
    deploy_mod, dummy, str(onnx_path), input_names=["obs"], output_names=["actions"], opset_version=17, dynamo=False
  )

  import onnx

  repo_root = Path(__file__).resolve().parent
  ref_onnx = repo_root / "results/onnx/policy_unified_flagship_g1.onnx"
  if ref_onnx.exists():
    ref_proto = onnx.load(str(ref_onnx))
    meta = {p.key: p.value for p in ref_proto.metadata_props}
    meta["height_scan_rays"] = str(SCAN_NUM_RAYS)
    meta["policy_type"] = "curriculum_arch_stairs_ppo"
    attach_metadata_to_onnx(str(onnx_path), meta)
  print(f"[EXPORT] Curriculum Stairs ONNX -> {onnx_path} ({onnx_path.stat().st_size / 1e6:.2f} MB)", flush=True)


def run_eval(args) -> None:
  """Export ONNX & benchmark Blind Flagship vs. Curriculum Architectural Stairs WBC."""
  repo_root = Path(__file__).resolve().parent
  out_dir = repo_root / "results/curriculum_stairs"
  out_dir.mkdir(parents=True, exist_ok=True)
  onnx_curr = repo_root / "results/onnx/policy_arch_stairs_g1.onnx"
  onnx_blind = repo_root / "results/onnx/policy_unified_flagship_g1.onnx"

  ckpt_dir = args.output_dir.expanduser().resolve()
  export_curriculum_onnx(ckpt_dir, onnx_curr)

  # Stair height sweep: 8cm, 10cm, 12cm, 15cm architectural stairs!
  sweep = {}
  st15_fr_blind, st15_fr_curr = [], []
  for sh in (0.08, 0.10, 0.12, 0.15):
    ms = build_deploy_scene("stairs_15cm", sh)
    cmd = lambda t, x: [0.65, 0.0, 0.0, 0.73]
    rec = abs(sh - 0.15) < 1e-4
    rb, fr_b = OnnxG1DeployHarness(ms, onnx_blind).rollout(
      11.0, cmd, delay_ms=16, heading_hold=True, record_frames=rec, frame_size=(480, 432)
    )
    rc, fr_c = OnnxG1DeployHarness(ms, onnx_curr).rollout(
      11.0, cmd, delay_ms=16, heading_hold=True, record_frames=rec, frame_size=(480, 432)
    )
    if rec:
      st15_fr_blind, st15_fr_curr = fr_b, fr_c
    key = f"stairs_{int(round(sh * 100))}cm"
    sweep[key] = {"blind": rb, "curriculum_ppo": rc}
    print(
      f"[{key:11s}] Blind: surv={rb['survived']} x={rb['max_x_m']:.2f}m z={rb['max_ground_z_m']*100:.0f}cm | "
      f"Curriculum-PPO: surv={rc['survived']} x={rc['max_x_m']:.2f}m z={rc['max_ground_z_m']*100:.0f}cm",
      flush=True,
    )

  # Also test 26+30cm bottomless gaps & 15cm Sky-Gap Gauntlet
  m_gap = build_deploy_scene("gap_28cm", 0.26)
  gb, _ = OnnxG1DeployHarness(m_gap, onnx_blind).rollout(8.0, lambda t, x: [0.75, 0.0, 0.0, 0.73], delay_ms=16, heading_hold=True)
  gc, _ = OnnxG1DeployHarness(m_gap, onnx_curr).rollout(8.0, lambda t, x: [0.75, 0.0, 0.0, 0.73], delay_ms=16, heading_hold=True)
  print(f"[gap_26_30cm] Blind: surv={gb['survived']} x={gb['max_x_m']:.2f}m | Curriculum-PPO: surv={gc['survived']} x={gc['max_x_m']:.2f}m", flush=True)

  def _stage(x: float) -> str:
    if x < 1.05:
      return "1. Approach"
    if x < 2.75:
      return "2. 15cm Arch Stairs UP (+0.75m)"
    if x < 4.05:
      return "3. +0.75m Summit Platform"
    if x < 5.75:
      return "4. 15cm Arch Stairs DOWN"
    return "5. Full Ascent+Descent!"

  gif_p = repo_root / "results/gifs/curriculum_15cm_arch_stairs.gif"
  mp4_p = repo_root / "results/gifs/curriculum_15cm_arch_stairs.mp4"
  gif_mb = save_split_screen_gif(
    st15_fr_blind,
    st15_fr_curr,
    "BLIND Flagship (Flat-WM BPTT)",
    "CURRICULUM PPO (9x7 LiDAR Scan)",
    _stage,
    gif_p,
    mp4_p,
  )
  print(f"[MEDIA] Saved 15cm Arch Stairs GIF -> {gif_p} ({gif_mb:.2f} MB)", flush=True)

  # 3-panel scientific comparison chart
  fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6), dpi=180)
  hs_cm = [8, 10, 12, 15]
  b_xs = [sweep[f"stairs_{h}cm"]["blind"]["max_x_m"] for h in hs_cm]
  c_xs = [sweep[f"stairs_{h}cm"]["curriculum_ppo"]["max_x_m"] for h in hs_cm]
  xi = np.arange(len(hs_cm))
  w = 0.35
  axes[0].bar(xi - w / 2, b_xs, w, label="Blind Flagship (WM-BPTT)", color="#D9534F")
  axes[0].bar(xi + w / 2, c_xs, w, label="Curriculum Perceptive PPO", color="#1F77B4")
  for i, (bv, cv) in enumerate(zip(b_xs, c_xs)):
    axes[0].text(i - w / 2, bv + 0.14, f"{bv:.2f}m", ha="center", fontsize=8.5, fontweight="bold", color="#A93226")
    axes[0].text(i + w / 2, cv + 0.14, f"{cv:.2f}m", ha="center", fontsize=8.5, fontweight="bold", color="#154360")
  axes[0].set_ylim(0.0, max(b_xs + c_xs) * 1.24)
  axes[0].set_xticks(xi)
  axes[0].set_xticklabels([f"{h} cm" for h in hs_cm], fontsize=9)
  axes[0].set_xlabel("Stair Riser Height (5-Step Ascent + Descent)")
  axes[0].set_ylabel("Max Forward Distance (m)")
  axes[0].set_title("Architectural Stair Height Sweep @ 16ms Delay")
  axes[0].grid(axis="y", alpha=0.25)
  axes[0].legend(fontsize=8)

  # Panel 2: Peak Elevation Reached on 15cm Stairs
  b_zs = [sweep[f"stairs_{h}cm"]["blind"]["max_ground_z_m"] * 100 for h in hs_cm]
  c_zs = [sweep[f"stairs_{h}cm"]["curriculum_ppo"]["max_ground_z_m"] * 100 for h in hs_cm]
  axes[1].bar(xi - w / 2, b_zs, w, label="Blind Flagship", color="#D9534F")
  axes[1].bar(xi + w / 2, c_zs, w, label="Curriculum PPO", color="#1F77B4")
  for i, (bv, cv) in enumerate(zip(b_zs, c_zs)):
    axes[1].text(i - w / 2, bv + 1.5, f"{bv:.0f}cm", ha="center", fontsize=8.5, fontweight="bold", color="#A93226")
    axes[1].text(i + w / 2, cv + 1.5, f"{cv:.0f}cm", ha="center", fontsize=8.5, fontweight="bold", color="#154360")
  axes[1].set_ylim(0.0, max(b_zs + c_zs + [80]) * 1.18)
  axes[1].set_xticks(xi)
  axes[1].set_xticklabels([f"{h} cm" for h in hs_cm], fontsize=9)
  axes[1].set_ylabel("Peak Ground Elevation Reached (cm)")
  axes[1].set_title("Peak Stair Summit Elevation Reached")
  axes[1].grid(axis="y", alpha=0.25)
  axes[1].legend(fontsize=8)

  # Panel 3: 15cm Staircase Elevation Trajectory (z_st vs x)
  bx = [f["x"] for f in st15_fr_blind]
  bz = [f["z_st"] for f in st15_fr_blind]
  cx = [f["x"] for f in st15_fr_curr]
  cz = [f["z_st"] for f in st15_fr_curr]
  axes[2].plot(bx, bz, color="#D9534F", lw=2.2, linestyle="--", label=f"Blind (fall @ {sweep['stairs_15cm']['blind']['max_x_m']:.2f}m)")
  axes[2].plot(cx, cz, color="#1F77B4", lw=2.5, label=f"Curriculum PPO ({sweep['stairs_15cm']['curriculum_ppo']['max_x_m']:.2f}m)")
  axes[2].axhline(0.75, color="#F39C12", linestyle=":", lw=1.5, label="+0.75m 5-Step Summit")
  axes[2].set_xlabel("Forward Position x (m)")
  axes[2].set_ylabel("Stance Sole Elevation z (m)")
  axes[2].set_title("15cm 5-Step Architectural Staircase Trajectory")
  axes[2].grid(alpha=0.25)
  axes[2].legend(fontsize=8)

  fig.suptitle("Flat-World-Model BPTT vs. 3D Auto-Curriculum Perceptive PPO (8-15cm Architectural Stairs)", fontsize=12, fontweight="bold")
  fig.tight_layout()
  fig.savefig(out_dir / "curriculum_15cm_stairs_benchmark.png", dpi=180)
  plt.close(fig)

  report = {
    "onnx_file": "results/onnx/policy_arch_stairs_g1.onnx",
    "stair_sweep_16ms": sweep,
    "gap_26_30cm_16ms": {"blind": gb, "curriculum_ppo": gc},
    "showcase_gif": "results/gifs/curriculum_15cm_arch_stairs.gif",
    "showcase_gif_mb": gif_mb,
  }
  (out_dir / "curriculum_stairs_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
  print("\n=== CURRICULUM 15cm ARCHITECTURAL STAIRS BENCHMARK COMPLETE ===", flush=True)


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--mode", choices=("train", "eval"), required=True)
  parser.add_argument("--motions", type=str, default="../motions/multi/*.npz")
  parser.add_argument(
    "--output-dir",
    type=Path,
    default=Path("logs/SuperMimic-MaxCoord-G1/curriculum_arch_stairs_g1"),
  )
  parser.add_argument("--iters", type=int, default=450)
  parser.add_argument("--rollout-steps", type=int, default=24)
  parser.add_argument("--ppo-epochs", type=int, default=4)
  parser.add_argument("--num-envs", type=int, default=512)
  parser.add_argument("--lr", type=float, default=3.0e-4)
  args = parser.parse_args()

  if args.mode == "train":
    run_train(args)
  else:
    run_eval(args)


if __name__ == "__main__":
  main()
