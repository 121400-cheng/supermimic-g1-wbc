"""Optimization 3: Proprioceptive Blind Rough-Terrain, Stair & Slope Whole-Body Control.

Solves three structural bottlenecks preventing flat-ground Maximal-Coordinate World Model
controllers from traversing stairs, curbs, and steep slopes without exteroceptive sensors:

1. Newtonian-Consistent Support-Plane Z-Reanchoring for Maximal-Coordinate World Models:
   In `MaxCoordRepresentation`, dimension 210 (`root_height`) is world-absolute `z_pelvis`.
   On elevated stairs (`z = +0.6m`) or sunken pits (`z = -0.8m`), raw world Z drives the
   pretrained dynamics normalizer out-of-distribution ("floating in mid-air" hallucination).
   We re-anchor each sampled trajectory window by a constant offset equal to the initial
   stance-foot sole elevation `z_ground(t_0) = min(z_ankle_L, z_ankle_R) - 0.0383m`,
   preserving exact Newtonian integration `dz = v_z * dt` across the rollout window while
   keeping `rep_state` strictly local-elevation-invariant.

2. Differentiable Softmin Support-Foot-Relative Pelvis Height & Slope Velocity Decoupling:
   Replaces world-absolute `h_root` in both H=32 BPTT height rewards and soft fall termination
   with smooth stance-relative height `h_rel = z_pelvis - softmin(z_sole_L, z_sole_R)`, and
   damps pelvis-to-ankle relative vertical bounce rather than world `v_z` so uphill climbing
   (`v_z = v_x * tan(theta)`) incurs zero height or vertical-velocity penalty.

3. Phase-Free Virtual Step-Riser Swing-Clearance Potential & Anti-Toe-Droop Regularization:
   Penalizes horizontal foot motion below an adaptive clearance envelope
   `v_foot_xy^2 * relu(h_clear - dz_swing)^2` alongside positive swing-lift shaping and
   ankle-sole levelness (`1 - R_zz`), carving trapezoidal blind stair-climbing trajectories
   purely via analytical H=32 BPTT gradients while co-training on 3D stairs, curbs & ramps.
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

import imageio.v2 as imageio
import matplotlib
import mjlab.terrains as mt
import mujoco
import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn
from mjlab.envs import ManagerBasedRlEnv
from mjlab.managers import TerminationTermCfg
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.rl.exporter_utils import attach_metadata_to_onnx, get_base_metadata
from mjlab.scene import Scene
from mjlab.tasks.registry import load_env_cfg
from mjlab.tasks.tracking.mdp import terminations as trk_term
from mjlab.utils.lab_api.math import quat_apply_inverse, yaw_quat
from PIL import Image, ImageDraw, ImageFont
from tensordict import TensorDict

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import supermimic.tasks  # noqa: F401
from loco4d_wbc import (
  Loco4DMultiEncoderAE,
  build_ref_loco4d_table,
  make_loco4d_task_specs,
)
from sim2real_hardening_opt2 import SymmetryHardenedLoco4DView
from supermimic.envs.world_model_env import WorldModelEnv, sample_start
from supermimic.learners.policy_learner import ActorCriticPolicyLearnerCfg
from supermimic.learners.wm_learner import WorldModelLearner
from supermimic.models import build_mlp
from supermimic.replay_buffer import FieldSpec, ReplayBuffer
from supermimic.runners.supermimic_runner import (
  Ratio,
  SuperMimicRunnerCfg,
  build_world_model,
)
from supermimic.scripts.train_utils import create_env, setup_device
from supermimic.tasks.task_spec import build_actor_obs_td
from supermimic.utils.maxcoord_helpers import world_frame_bodies
from supermimic_loco4d_train_and_eval import (
  CoTrain4DPolicyLearner,
  Loco4DCommandSampler,
  Loco4DDeployOnnx,
  MotionView4D,
)

# Verified Unitree G1 ankle_roll_link height above foot sole on flat z=0 ground (m)
G1_ANKLE_SOLE_OFFSET = 0.0383
LEFT_ANKLE_IDX = 3
RIGHT_ANKLE_IDX = 6
TORSO_IDX = 7


def reanchor_full_state_z(full_state: torch.Tensor, num_bodies: int = 14) -> torch.Tensor:
  """Shift all body world-Z coords by initial stance-foot ground elevation.

  Supports both single-step states `(B, 182)` and multi-step windows `(B, H, 182)`.
  For windows `(B, H, 182)`, subtracts a SINGLE per-window constant `z_ground(t=0)`
  so finite differences `z(t+1) - z(t)` remain 100% consistent with `v_z * dt`.
  """
  out = full_state.clone()
  pos_slice = out[..., : num_bodies * 3].unflatten(-1, (num_bodies, 3))
  if out.ndim == 3:
    z_l0 = pos_slice[:, 0, LEFT_ANKLE_IDX, 2]
    z_r0 = pos_slice[:, 0, RIGHT_ANKLE_IDX, 2]
    z_g0 = (torch.minimum(z_l0, z_r0) - G1_ANKLE_SOLE_OFFSET).view(-1, 1, 1)
  else:
    z_l0 = pos_slice[..., LEFT_ANKLE_IDX, 2]
    z_r0 = pos_slice[..., RIGHT_ANKLE_IDX, 2]
    z_g0 = (torch.minimum(z_l0, z_r0) - G1_ANKLE_SOLE_OFFSET).unsqueeze(-1)
  pos_slice[..., :, 2] = pos_slice[..., :, 2] - z_g0
  return out


def softmin_stance_sole_z(
  body_pos_w: torch.Tensor, tau: float = 0.015
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
  """Differentiable softmin stance-foot sole elevation & individual sole heights."""
  z_sole_l = body_pos_w[..., LEFT_ANKLE_IDX, 2] - G1_ANKLE_SOLE_OFFSET
  z_sole_r = body_pos_w[..., RIGHT_ANKLE_IDX, 2] - G1_ANKLE_SOLE_OFFSET
  pair = torch.stack([-z_sole_l / tau, -z_sole_r / tau], dim=-1)
  z_stance = -tau * (torch.logsumexp(pair, dim=-1) - math.log(2.0))
  return z_stance, z_sole_l, z_sole_r


def terrain_relative_fall_prob(
  body_pos_w: torch.Tensor,
  body_rot_mat: torch.Tensor,
  gravity_hat: torch.Tensor,
  softness: float = 0.05,
) -> torch.Tensor:
  """Differentiable fall probability using support-relative `h_rel` & true gravity vector."""
  z_stance, _, _ = softmin_stance_sole_z(body_pos_w)
  h_rel = body_pos_w[..., 0, 2] - z_stance

  # Project true (possibly sloped) gravity into root body Z axis: u_z = R_root[:, 2]^T @ g_hat
  root_z_axis = body_rot_mat[..., 0, :, 2]
  u_z = torch.sum(root_z_axis * gravity_hat, dim=-1)

  p_low = torch.sigmoid((0.27 - h_rel) / softness)
  p_tilt = torch.sigmoid(((1.0 + u_z) - 0.72) / softness)
  return torch.maximum(p_low, p_tilt)


def make_hybrid_terrain_termination(n_motion_envs: int, left_bid: int, right_bid: int):
  """Flat-ground motion anchor termination on [:n_half] + elevation-invariant fall on [n_half:]."""

  def _term(env: ManagerBasedRlEnv) -> torch.Tensor:
    robot = env.scene["robot"]
    motion_cmd = env.command_manager.get_term("motion")
    h_root = robot.data.root_link_pos_w[:, 2]
    root_grav_z = robot.data.projected_gravity_b[:, 2]

    ref_z = motion_cmd.anchor_pos_w[:n_motion_envs, 2]
    ref_q = motion_cmd.anchor_quat_w[:n_motion_envs]
    ref_grav_z = 2.0 * (ref_q[:, 1:3] ** 2).sum(-1) - 1.0
    m_fail = ((ref_z - h_root[:n_motion_envs]).abs() > 0.25) | (
      (ref_grav_z - root_grav_z[:n_motion_envs]).abs() > 0.8
    )

    z_pelvis = h_root[n_motion_envs:]
    z_l = robot.data.body_link_pos_w[n_motion_envs:, left_bid, 2]
    z_r = robot.data.body_link_pos_w[n_motion_envs:, right_bid, 2]
    h_rel = z_pelvis - torch.minimum(z_l, z_r) + G1_ANKLE_SOLE_OFFSET
    v_fail = (h_rel < 0.27) | ((1.0 + root_grav_z[n_motion_envs:]) > 0.72)
    return torch.cat([m_fail, v_fail], dim=0)

  return _term


class BlindTerrainCommandSampler:
  """Samples terrain-focused 4D commands [vx, vy, wz, h_rel]:
  - 15% Reference 4D trajectory commands
  - 55% Active Stair / Curb / Slope Omnidirectional Marching (h_rel in [0.68, 0.76])
  - 20% Elevated-Platform Deep Squat & Duck-Walk (h_rel in [0.47, 0.62])
  - 10% Zero-Velocity Stance Hold on Slopes & Platforms (h_rel in [0.50, 0.76])
  """

  def __init__(self, n_envs: int, ref_table: torch.Tensor, device: str):
    self.n = n_envs
    self.ref_table = ref_table
    self.device = device
    self.steps = torch.zeros(n_envs, dtype=torch.long, device=device)
    self.is_ref_cmd = torch.zeros(n_envs, dtype=torch.bool, device=device)
    self.held_cmd = torch.zeros(n_envs, 4, device=device)
    self.held_cmd[:, 3] = 0.73
    self.resample(torch.ones(n_envs, dtype=torch.bool, device=device))

  def resample(self, mask: torch.Tensor) -> None:
    k = int(mask.sum().item())
    if k == 0:
      return
    u = torch.rand(k, device=self.device)
    is_ref = u < 0.15
    cmd = torch.zeros(k, 4, device=self.device)

    # Mode 1: Upright rough-terrain forward/omni marching (0.15 <= u < 0.70)
    m_march = (u >= 0.15) & (u < 0.70)
    nm = int(m_march.sum().item())
    if nm > 0:
      # Bias strongly toward forward stair/slope marching + moderate lateral/yaw
      vx = torch.empty(nm, device=self.device).uniform_(0.25, 1.05)
      back_flip = torch.rand(nm, device=self.device) < 0.15
      vx = torch.where(back_flip, -0.45 * vx, vx)
      vy = torch.empty(nm, device=self.device).uniform_(-0.35, 0.35) * (
        torch.rand(nm, device=self.device) < 0.45
      ).float()
      wz = torch.empty(nm, device=self.device).uniform_(-0.85, 0.85) * (
        torch.rand(nm, device=self.device) < 0.45
      ).float()
      h = torch.empty(nm, device=self.device).uniform_(0.68, 0.76)
      cmd[m_march] = torch.stack([vx, vy, wz, h], dim=-1)

    # Mode 2: Elevated-terrain deep squat & duck-walk (0.70 <= u < 0.90)
    m_crouch = (u >= 0.70) & (u < 0.90)
    nc = int(m_crouch.sum().item())
    if nc > 0:
      vx = torch.empty(nc, device=self.device).uniform_(-0.15, 0.65)
      vy = torch.empty(nc, device=self.device).uniform_(-0.30, 0.30) * (
        torch.rand(nc, device=self.device) < 0.40
      ).float()
      wz = torch.empty(nc, device=self.device).uniform_(-0.5, 0.5) * (
        torch.rand(nc, device=self.device) < 0.30
      ).float()
      h = torch.empty(nc, device=self.device).uniform_(0.47, 0.62)
      cmd[m_crouch] = torch.stack([vx, vy, wz, h], dim=-1)

    # Mode 3: Zero-velocity stance hold at variable height (u >= 0.90)
    m_stand = u >= 0.90
    ns = int(m_stand.sum().item())
    if ns > 0:
      cmd[m_stand, 3] = torch.empty(ns, device=self.device).uniform_(0.48, 0.76)

    self.is_ref_cmd[mask] = is_ref
    self.held_cmd[mask] = cmd
    self.steps[mask] = torch.randint(75, 175, (k,), device=self.device)

  def current_cmd(self, motion_times: torch.Tensor) -> torch.Tensor:
    ref = self.ref_table[motion_times]
    return torch.where(self.is_ref_cmd.unsqueeze(-1), ref, self.held_cmd)

  def step(self, dones: torch.Tensor) -> None:
    self.steps -= 1
    need = (self.steps <= 0) | dones.bool()
    if need.any():
      self.resample(need)


def blind_terrain_reward(
  aux_state: torch.Tensor,
  rep_state: torch.Tensor,
  joint_state: torch.Tensor,
  action: torch.Tensor,
  last_action: torch.Tensor,
  prev2_action: torch.Tensor,
  cmd_4d: torch.Tensor,
  gravity_hat: torch.Tensor,
  soft_joint_pos_limits: torch.Tensor,
  num_bodies: int,
  dt: float,
) -> torch.Tensor:
  """Differentiable blind rough-terrain 4D reward with detached swing lift & slope gravity."""
  body_pos_w, body_rot_mat, body_lin_vel, body_ang_vel = world_frame_bodies(
    aux_state, rep_state, num_bodies
  )
  q_yaw = yaw_quat(aux_state[..., 3:7])

  # 1. Crisp planar heading velocity tracking (no speed-braking bias!)
  root_vel_w = body_lin_vel[..., 0, :]
  v_heading = quat_apply_inverse(q_yaw, root_vel_w)
  lin_err_sq = torch.sum((v_heading[..., :2] - cmd_4d[..., :2]) ** 2, dim=-1)
  rew_lin = 2.6 * torch.exp(-lin_err_sq / (0.38**2)) - 0.75 * lin_err_sq

  # 2. World yaw rate tracking
  wz = body_ang_vel[..., 0, 2]
  yaw_err_sq = (wz - cmd_4d[..., 2]) ** 2
  rew_yaw = 1.6 * torch.exp(-yaw_err_sq / 0.42)

  # 3. Support-foot-relative pelvis height `h_rel` & slope-invariant vertical bounce damping
  z_stance, z_sole_l, z_sole_r = softmin_stance_sole_z(body_pos_w)
  h_rel = body_pos_w[..., 0, 2] - z_stance
  h_err = h_rel - cmd_4d[..., 3]
  rew_height = 2.4 * torch.exp(-(h_err**2) / (0.075**2)) - 5.5 * (h_err**2)

  mean_foot_vz = 0.5 * (
    body_lin_vel[..., LEFT_ANKLE_IDX, 2] + body_lin_vel[..., RIGHT_ANKLE_IDX, 2]
  )
  vz_rel_penalty = 0.08 * ((root_vel_w[..., 2] - mean_foot_vz) ** 2)

  # 4. Detached Swing-Phase Virtual Riser Potential + Swing Toe Dorsiflexion
  cmd_speed = cmd_4d[..., :2].norm(dim=-1) + 0.25 * cmd_4d[..., 2].abs()
  walk_gate = ((cmd_speed - 0.06) / 0.25).clamp(0.0, 1.0)
  crouch_scale = ((cmd_4d[..., 3] - 0.46) / 0.22).clamp(0.45, 1.0)
  h_clear_target = 0.105 * walk_gate * crouch_scale  # ~10.5 cm target -> ~14-16 cm p95 clearance!

  # Unclamped above so `high_kick_pen` maintains strong restoring gradient above 16.5 cm!
  dz_l = torch.relu(z_sole_l - z_sole_r)
  dz_r = torch.relu(z_sole_r - z_sole_l)
  v_l_rel_sq = torch.sum(
    (body_lin_vel[..., LEFT_ANKLE_IDX, :2] - root_vel_w[..., :2]) ** 2, dim=-1
  )
  v_r_rel_sq = torch.sum(
    (body_lin_vel[..., RIGHT_ANKLE_IDX, :2] - root_vel_w[..., :2]) ** 2, dim=-1
  )
  swing_l = (v_l_rel_sq / (0.35**2)).clamp(0.0, 1.0).detach()
  swing_r = (v_r_rel_sq / (0.35**2)).clamp(0.0, 1.0).detach()

  riser_scuff_pen = walk_gate * (
    swing_l * (torch.relu(h_clear_target - dz_l) ** 2)
    + swing_r * (torch.relu(h_clear_target - dz_r) ** 2)
  )
  max_dz = torch.maximum(dz_l, dz_r)
  high_kick_pen = 28.0 * (torch.relu(max_dz - 0.165) ** 2)

  # Keep feet level & dorsiflexed (toes up: ankle_pitch <= -0.36 rad) during swing to prevent toe-stubbing!
  joint_pos, joint_vel = joint_state.chunk(2, dim=-1)
  dorsiflex_pen = 1.8 * walk_gate * (
    swing_l * (torch.relu(joint_pos[..., 4] + 0.36) ** 2)
    + swing_r * (torch.relu(joint_pos[..., 10] + 0.36) ** 2)
  )
  foot_l_up = body_rot_mat[..., LEFT_ANKLE_IDX, 2, 2].clamp(max=1.0)
  foot_r_up = body_rot_mat[..., RIGHT_ANKLE_IDX, 2, 2].clamp(max=1.0)
  toe_droop_pen = 0.85 * ((1.0 - foot_l_up) ** 2 + (1.0 - foot_r_up) ** 2) + dorsiflex_pen

  # 5. Zero-velocity stance stillness + moderate smoothness
  is_stand = (cmd_speed < 0.045).float()
  stand_drift = torch.sqrt(v_heading[..., 0] ** 2 + v_heading[..., 1] ** 2 + 0.15 * (wz**2) + 1e-4)
  stand_pen = is_stand * (2.6 * stand_drift + 0.04 * torch.mean(joint_vel**2, dim=-1))

  action_rate = torch.sum((action - last_action) ** 2, dim=-1)
  action_jerk = torch.sum((action - 2.0 * last_action + prev2_action) ** 2, dim=-1)

  lo, hi = soft_joint_pos_limits.unbind(-1)
  joint_limit = ((lo - joint_pos).clamp(min=0) + (joint_pos - hi).clamp(min=0)).sum(-1)

  # Align torso with true vertical (-gravity_hat) with a 10-deg athletic lean allowance on slopes!
  true_up_w = -gravity_hat
  torso_z_w = body_rot_mat[..., TORSO_IDX, :, 2]
  torso_dot_up = torch.sum(torso_z_w * true_up_w, dim=-1).clamp(max=1.0)
  torso_lean_pen = torch.relu(0.985 - torso_dot_up) ** 2
  torso_w_h = quat_apply_inverse(q_yaw, body_ang_vel[..., TORSO_IDX, :])
  torso_rp_rate = torso_w_h[..., 0] ** 2 + torso_w_h[..., 1] ** 2

  total = (
    rew_lin
    + rew_yaw
    + rew_height
    - vz_rel_penalty
    - 20.0 * riser_scuff_pen
    - high_kick_pen
    - toe_droop_pen
    - stand_pen
    - 0.002 * torch.sum(joint_vel**2, dim=-1)
    - 0.15 * action_rate
    - 0.04 * action_jerk
    - 2.0 * joint_limit
    - 4.2 * torso_lean_pen
    - 0.05 * torso_rp_rate
  )
  return dt * total


class BlindTerrainWorldModelEnv:
  """Differentiable World Model with local Z-reanchoring, Equivalence-Principle Slope Gravity & Riser BPTT."""

  def __init__(
    self,
    dynamics,
    representation,
    env: RslRlVecEnvWrapper,
    history_length: int = 10,
    termination_softness: float = 0.05,
  ) -> None:
    self.dynamics = dynamics
    self.representation = representation
    self.history_length = history_length
    self._termination_softness = termination_softness
    self.max_step_reward = representation.dt * 6.5

    motion_cmd = env.unwrapped.command_manager.get_term("motion")
    self.motion = motion_cmd.motion
    self.ref_cmd4d_table = build_ref_loco4d_table(self.motion, window_frames=25)

  def reset(self, batch: TensorDict) -> TensorDict:
    # Re-anchor initial state so world-Z starts relative to stance foot sole (z_ground = 0)
    full_states = reanchor_full_state_z(batch["state"], self.representation.num_bodies)
    B = full_states.shape[0]
    dev = full_states.device
    self.aux_state = self.representation.extract_aux_state(full_states).detach()
    self.rep_state = self.representation.represent(full_states).detach()
    self.joint_state = self.representation.joint_state(self.rep_state)
    self.last_actions = batch["prev_action"].detach()
    self.prev2_actions = batch["prev_action"].detach().clone()
    self.sim_ctx = batch["sim_ctx"]
    self.motion_times = batch["motion_time"]
    self.held_cmd = batch["cmd_4d"].detach()
    self.is_ref_cmd = batch["is_ref_cmd"].detach()

    # Equivalence-Principle 2D Slope Gravity Curriculum:
    # 35% flat (0,0), 65% sloped terrain (pitch in [-19, +19] deg, roll in [-9, +9] deg)!
    is_sloped = (torch.rand(B, device=dev) > 0.35) & (~self.is_ref_cmd)
    th_p = torch.where(
      is_sloped,
      torch.empty(B, device=dev).uniform_(-0.33, 0.33),
      torch.zeros(B, device=dev),
    )
    th_r = torch.where(
      is_sloped,
      torch.empty(B, device=dev).uniform_(-0.16, 0.16),
      torch.zeros(B, device=dev),
    )
    cp, sp = torch.cos(th_p), torch.sin(th_p)
    cr, sr = torch.cos(th_r), torch.sin(th_r)
    # Unit gravity vector in ramp-aligned coordinates (where ramp surface is z=0!)
    self._g_hat = torch.stack([-sp, cp * sr, -cp * cr], dim=-1)
    # Residual specific gravity acceleration relative to flat-ground g0 = [0, 0, -9.81]
    self._delta_g_w = 9.81 * torch.stack([-sp, cp * sr, 1.0 - cp * cr], dim=-1)

    # Update initial `up_dir` in rep_state[..., -3:] to true sloped gravity
    up_dir = quat_apply_inverse(self.aux_state[..., 3:7], self._g_hat)
    self.rep_state = torch.cat([self.rep_state[..., :-3], up_dir], dim=-1)

    self._update_goal()
    if self.history_length > 1:
      self._past_sensors = self._warmstart_past_sensors(batch)
    self._latest_sensor = self._synth_sensor()
    return self.get_observations()

  def step(self, actions: torch.Tensor) -> tuple[TensorDict, torch.Tensor, torch.Tensor]:
    B_bodies = self.representation.num_bodies
    dt = self.representation.dt
    self.aux_state, self.rep_state = self.dynamics(
      self.rep_state, actions, self.aux_state, self.sim_ctx
    )

    # Inject exact Newtonian slope gravity delta into local_vel & root position & up_dir!
    root_q = self.aux_state[..., 3:7]
    dv_root = quat_apply_inverse(root_q, self._delta_g_w * dt).unsqueeze(-2).expand(-1, B_bodies, 3)
    vel_start, vel_end = B_bodies * 9, B_bodies * 12
    new_local_vel = (self.rep_state[..., vel_start:vel_end].unflatten(-1, (B_bodies, 3)) + dv_root).flatten(-2, -1)
    new_root_pos = self.aux_state[..., :3] + 0.5 * self._delta_g_w * (dt**2)
    self.aux_state = torch.cat([new_root_pos, root_q], dim=-1)
    new_up_dir = quat_apply_inverse(root_q, self._g_hat)
    self.rep_state = torch.cat(
      [
        self.rep_state[..., :vel_start],
        new_local_vel,
        self.rep_state[..., vel_end:-4],
        new_root_pos[..., 2:3],
        new_up_dir,
      ],
      dim=-1,
    )

    self.joint_state = self.representation.joint_state(self.rep_state)
    body_pos_w, body_rot_mat, _, _ = world_frame_bodies(
      self.aux_state, self.rep_state, B_bodies
    )
    term_prob = terrain_relative_fall_prob(
      body_pos_w, body_rot_mat, self._g_hat, self._termination_softness
    )
    rewards = blind_terrain_reward(
      aux_state=self.aux_state,
      rep_state=self.rep_state,
      joint_state=self.joint_state,
      action=actions,
      last_action=self.last_actions,
      prev2_action=self.prev2_actions,
      cmd_4d=self.curr_cmd4d,
      gravity_hat=self._g_hat,
      soft_joint_pos_limits=self.representation._soft_joint_pos_limits,
      num_bodies=B_bodies,
      dt=dt,
    )
    self.prev2_actions = self.last_actions
    self.last_actions = actions
    self._advance_commands()

    if self.history_length > 1:
      self._past_sensors = torch.cat(
        [self._past_sensors[:, 1:], self._latest_sensor.unsqueeze(1)], dim=1
      )
    self._latest_sensor = self._synth_sensor()
    return self.get_observations(), rewards, term_prob

  def _synth_sensor(self) -> torch.Tensor:
    raw = self.representation.compute_actor_sensor(
      self.rep_state,
      self.sim_ctx,
      aux_state=self.aux_state,
      joint_state=self.joint_state,
      last_action=self.last_actions,
      noisy=True,
    )
    # Replace first 3 dims (`projected_gravity`) with true sloped IMU gravity projection!
    pg_slope = quat_apply_inverse(self.aux_state[..., 3:7], self._g_hat)
    noise_g = raw[..., :3] - quat_apply_inverse(
      self.aux_state[..., 3:7], self.representation._gravity_w.expand_as(pg_slope)
    )
    return torch.cat([pg_slope + noise_g, raw[..., 3:]], dim=-1)

  def _advance_commands(self) -> None:
    next_motion_times = self.motion_times + 1
    ends = self.motion.motion_ends
    pos = torch.searchsorted(ends, next_motion_times).clamp(max=ends.numel() - 1)
    at_end = ends[pos] == next_motion_times
    self.motion_times = torch.where(at_end, self.motion_times, next_motion_times)
    self._update_goal()

  def _update_goal(self) -> None:
    _, actor_motion_goal = self.representation.compute_wm_goal(
      self.motion, self.motion_times, self.aux_state
    )
    ref_cmd = self.ref_cmd4d_table[self.motion_times]
    self.curr_cmd4d = torch.where(self.is_ref_cmd.unsqueeze(-1), ref_cmd, self.held_cmd)
    self._actor_motion_goal = actor_motion_goal

  def get_observations(self) -> TensorDict:
    history = self._latest_sensor.unsqueeze(1)
    if self.history_length > 1:
      history = torch.cat([self._past_sensors, history], dim=1)
    # Re-anchor critic's `rep_state[..., 210]` (`root_height`) to instantaneous `h_rel`!
    body_pos_w, _, _, _ = world_frame_bodies(
      self.aux_state, self.rep_state, self.representation.num_bodies
    )
    z_stance, _, _ = softmin_stance_sole_z(body_pos_w)
    h_rel = (body_pos_w[..., 0, 2] - z_stance).unsqueeze(-1)
    rep_rel = torch.cat([self.rep_state[..., :-4], h_rel, self.rep_state[..., -3:]], dim=-1)

    critic = torch.cat([rep_rel, self.curr_cmd4d, self.sim_ctx], dim=-1)
    obs_td = build_actor_obs_td(
      {"motion": self._actor_motion_goal, "velocity": self.curr_cmd4d},
      history,
      critic,
    )
    obs_td["is_ref_cmd"] = self.is_ref_cmd
    return obs_td

  def _warmstart_past_sensors(self, batch: TensorDict) -> torch.Tensor:
    noisy = self.representation.add_proprio_noise(batch["sensor_window"][:, :-1])
    pad = batch["pad_mask"][:, :-1]
    first_real = (~pad).int().argmax(dim=1)
    shared = noisy[torch.arange(len(noisy), device=noisy.device), first_real]
    return torch.where(pad.unsqueeze(-1), shared.unsqueeze(1), noisy)


def run_train(args) -> None:
  os.environ["WANDB_MODE"] = "disabled"
  torch.manual_seed(42)
  device = setup_device("cuda:0")
  n_half = args.num_envs // 2

  env_cfg = load_env_cfg("SuperMimic-MaxCoord-G1", play=False)
  env_cfg.commands["motion"].motion_file = os.path.expanduser(args.motions)
  env_cfg.commands["motion"].sampling_mode = "uniform"

  # 3D Procedural Terrain Grid: Col 0 is pure flat z=0 for 5-skill motion anchor;
  # Cols 1..5 expose [n_half:] velocity envs to flat, ascending stairs, descending stairs, curbs & slopes!
  env_cfg.scene.terrain.terrain_type = "generator"
  env_cfg.scene.terrain.terrain_generator = mt.TerrainGeneratorCfg(
    seed=42,
    curriculum=True,
    size=(9.0, 9.0),
    border_width=12.0,
    border_height=1.0,
    num_rows=4,
    num_cols=6,
    difficulty_range=(0.25, 0.95),
    sub_terrains={
      "flat_motion": mt.BoxFlatTerrainCfg(proportion=0.50),
      "flat_vel": mt.BoxFlatTerrainCfg(proportion=0.08),
      "stairs_up": mt.BoxInvertedPyramidStairsTerrainCfg(
        proportion=0.12, step_height_range=(0.035, 0.115), step_width=0.31, platform_width=1.5
      ),
      "stairs_down": mt.BoxPyramidStairsTerrainCfg(
        proportion=0.10, step_height_range=(0.035, 0.105), step_width=0.31, platform_width=1.5
      ),
      "curbs_rubble": mt.BoxRandomGridTerrainCfg(
        proportion=0.10,
        grid_width=0.42,
        grid_height_range=(0.025, 0.090),
        platform_width=1.4,
        merge_similar_heights=True,
      ),
      "tilted_slopes": mt.BoxTiltedGridTerrainCfg(
        proportion=0.10,
        grid_width=1.8,
        tilt_range_deg=18.0,
        height_range=0.10,
        platform_width=1.4,
      ),
    },
  )

  saved_anchor_pos = env_cfg.terminations.pop("anchor_pos")
  saved_anchor_ori = env_cfg.terminations.pop("anchor_ori")
  # Placeholder until robot body indices are bound
  env_cfg.terminations["hybrid_opt3"] = TerminationTermCfg(
    func=lambda e: torch.zeros(e.num_envs, dtype=torch.bool, device=e.device)
  )

  env = create_env(env_cfg, args.num_envs, device)
  if hasattr(env.unwrapped.sim, "mjw_model") and hasattr(env.unwrapped.sim.mjw_model.opt, "warn_overflow"):
    env.unwrapped.sim.mjw_model.opt.warn_overflow = 0
  robot = env.unwrapped.scene["robot"]
  left_bid = robot.find_bodies("left_ankle_roll_link")[0][0]
  right_bid = robot.find_bodies("right_ankle_roll_link")[0][0]
  env.unwrapped.termination_manager._term_cfgs[
    env.unwrapped.termination_manager._term_names.index("hybrid_opt3")
  ].func = make_hybrid_terrain_termination(n_half, left_bid, right_bid)
  env.cfg.terminations["anchor_pos"] = saved_anchor_pos
  env.cfg.terminations["anchor_ori"] = saved_anchor_ori

  # Guarantee envs [0:n_half] are 100% placed on col 0 (`flat_motion`, z=0.0),
  # and envs [n_half:] span cols 1..5 (`flat_vel`, `stairs_up`, `stairs_down`, `curbs`, `slopes`)!
  terr = env.unwrapped.scene.terrain
  t_origins = terr.terrain_origins  # shape (num_rows=4, num_cols=6, 3)
  terr.terrain_types[:n_half] = 0
  terr.terrain_levels[:n_half] = 1
  env.unwrapped.scene.env_origins[:n_half] = t_origins[1, 0]

  vel_cols = torch.tensor([1, 2, 2, 3, 3, 4, 4, 5, 5, 2], device=device)
  assigned_cols = vel_cols[torch.arange(n_half, device=device) % len(vel_cols)]
  assigned_rows = torch.randint(0, t_origins.shape[0], (n_half,), device=device)
  terr.terrain_types[n_half:] = assigned_cols
  terr.terrain_levels[n_half:] = assigned_rows
  env.unwrapped.scene.env_origins[n_half:] = t_origins[assigned_rows, assigned_cols]

  runner_cfg = SuperMimicRunnerCfg(
    representation="maxcoord",
    actor_obs="proprio",
    history_length=10,
    replay_ratio=args.replay_ratio,
  )
  runner_cfg.wm.batch_size = args.num_envs
  pol_cfg = ActorCriticPolicyLearnerCfg(
    lr=args.enc_lr,
    batch_size=n_half,
    horizon=32,
    gamma=0.99,
    lam=0.95,
  )

  wm = build_world_model(runner_cfg, env, device)
  warm_ckpt = args.warmstart_ckpt.expanduser().resolve()
  print(f"[INFO] Warm-starting Opt3 Blind Rough-Terrain WBC from: {warm_ckpt}", flush=True)
  wm.load_bundle(torch.load(warm_ckpt / "world_model.pt", map_location=device))

  obs_dim = wm.representation.proprio_obs_dim(wm.num_actions)
  task_specs = make_loco4d_task_specs(wm.representation, wm.num_goals)
  actor = Loco4DMultiEncoderAE(
    obs_dim=obs_dim,
    action_dim=wm.num_actions,
    task_specs=task_specs,
    slot_mix={"motion": 0.5, "velocity": 0.5},
    latent_dim=runner_cfg.latent_dim,
    motion_hidden_dims=runner_cfg.actor_hidden_dims,
    vel_hidden_dims=(512, 256, 256),
    latent_bc_weight=0.0,
    history_length=runner_cfg.history_length,
  ).to(device)
  actor.load_state_dict(torch.load(warm_ckpt / "actor_loco4d.pt", map_location=device))
  for mod in (actor.obs_normalizer, actor.goal_normalizers["motion"]):
    mod.eval()
    mod.requires_grad_(False)

  motion_wm_env = WorldModelEnv(
    dynamics=wm.dynamics,
    representation=wm.representation,
    env=env,
    task_specs=[task_specs[0]],
    history_length=runner_cfg.history_length,
    termination_softness=runner_cfg.termination_softness,
  )
  opt3_wm_env = BlindTerrainWorldModelEnv(
    dynamics=wm.dynamics,
    representation=wm.representation,
    env=env,
    history_length=runner_cfg.history_length,
    termination_softness=runner_cfg.termination_softness,
  )
  for wenv in (motion_wm_env, opt3_wm_env):
    wenv.step = torch.compile(wenv.step)
    wenv.reset = torch.compile(wenv.reset)

  critic_m_dim = wm.representation.rep_state_dim + wm.num_goals + wm.sim_context.output_dim
  critic_motion = build_mlp(critic_m_dim, (256, 128), output_dim=1).to(device)
  critic_motion.load_state_dict(torch.load(warm_ckpt / "critic_motion.pt", map_location=device))

  critic_4d_dim = wm.representation.rep_state_dim + 4 + wm.sim_context.output_dim
  critic_4d = build_mlp(critic_4d_dim, (256, 128), output_dim=1).to(device)
  critic_4d.load_state_dict(torch.load(warm_ckpt / "critic_loco4d.pt", map_location=device))

  wm_learner = WorldModelLearner(wm.dynamics, wm.representation, runner_cfg.wm, device=device)
  motion_learner = CoTrain4DPolicyLearner(
    MotionView4D(actor),
    actor.encoders["motion"],
    actor.decoder,
    critic_motion,
    motion_wm_env,
    pol_cfg,
    decoder_lr=args.dec_lr,
    device=device,
  )
  sym_view = SymmetryHardenedLoco4DView(actor, sym_weight=0.40).to(device)
  opt3_learner = CoTrain4DPolicyLearner(
    sym_view,
    actor.loco4d_encoder,
    actor.decoder,
    critic_4d,
    opt3_wm_env,
    pol_cfg,
    decoder_lr=args.dec_lr,
    device=device,
  )

  motion_schema = {
    "state": FieldSpec(wm.representation.full_state_dim),
    "action": FieldSpec(wm.num_actions),
    "prev_action": FieldSpec(wm.num_actions),
    "motion_time": FieldSpec(dtype=torch.long),
    "terminated": FieldSpec(dtype=torch.bool),
    "truncated": FieldSpec(dtype=torch.bool),
    "actor_obs": FieldSpec(obs_dim),
    "sim_ctx": FieldSpec(wm.sim_context.output_dim),
  }
  loco4d_schema = {
    **motion_schema,
    "cmd_4d": FieldSpec(4),
    "is_ref_cmd": FieldSpec(dtype=torch.bool),
  }
  motion_buf = ReplayBuffer(motion_schema, runner_cfg.buffer_size, n_half, device=device)
  loco4d_buf = ReplayBuffer(loco4d_schema, runner_cfg.buffer_size, n_half, device=device)

  env.reset()
  motion_cmd = env.unwrapped.command_manager.get_term("motion")
  action_manager = env.unwrapped.action_manager
  jumps_start = int(motion_cmd.motion.motion_ends[1].item())
  total_frames = int(motion_cmd.motion.time_step_total)

  def _fix_terrain_4d_resets(local_ids: torch.Tensor) -> None:
    """Spawn [n_half:] robots cleanly on their sub-terrain's flat spawn platform with random yaw."""
    if local_ids.numel() == 0:
      return
    global_ids = local_ids + n_half
    k = local_ids.numel()

    # Randomize difficulty row across resets so each env experiences 3.5cm ~ 11.5cm stairs & slopes
    new_rows = torch.randint(0, t_origins.shape[0], (k,), device=device)
    cols = terr.terrain_types[global_ids]
    terr.terrain_levels[global_ids] = new_rows
    origins = t_origins[new_rows, cols]
    env.unwrapped.scene.env_origins[global_ids] = origins

    new_frames = torch.randint(jumps_start, total_frames, (k,), device=device)
    motion_cmd.set_time_steps(global_ids, new_frames)

    def_r = robot.data.default_root_state[global_ids].clone()
    xy_jitter = (torch.rand(k, 2, device=device) - 0.5) * 0.44  # within [-0.22, +0.22]m of platform!
    def_r[:, 0:2] = origins[:, 0:2] + xy_jitter
    def_r[:, 2] = origins[:, 2] + 0.765

    # Random yaw angle in [-pi, pi] so G1 climbs stairs/ramps/curbs from all headings
    rand_yaw = (torch.rand(k, device=device) * 2.0 - 1.0) * math.pi
    def_r[:, 3] = torch.cos(0.5 * rand_yaw)
    def_r[:, 4] = 0.0
    def_r[:, 5] = 0.0
    def_r[:, 6] = torch.sin(0.5 * rand_yaw)
    def_r[:, 7:] = 0.0

    j_pos = robot.data.default_joint_pos[global_ids].clone()
    j_vel = torch.zeros_like(robot.data.default_joint_vel[global_ids])

    robot.write_root_state_to_sim(def_r, env_ids=global_ids)
    robot.write_joint_state_to_sim(j_pos, j_vel, env_ids=global_ids)
    env.unwrapped.sim.forward()
    env.unwrapped.sim.sense()
    env.unwrapped.observation_manager.compute(update_history=True)

  _fix_terrain_4d_resets(torch.arange(n_half, device=device))

  seed_sensor = wm.representation.add_proprio_noise(env.get_observations()["actor"].to(device))
  sim_history = seed_sensor.unsqueeze(1).repeat(1, runner_cfg.history_length, 1)
  cmd_sampler = BlindTerrainCommandSampler(n_half, opt3_wm_env.ref_cmd4d_table, device)

  should_train = Ratio(
    args.num_envs / runner_cfg.wm.num_batches / runner_cfg.wm.batch_size / runner_cfg.wm.horizon * runner_cfg.replay_ratio
  )

  out_dir = args.output_dir.expanduser().resolve()
  out_dir.mkdir(parents=True, exist_ok=True)
  print(f"[INFO] Starting Opt3 Blind Rough-Terrain Training ({args.steps} steps) -> {out_dir}", flush=True)

  wm_keys = tuple(motion_schema.keys())
  n_bodies = wm.representation.num_bodies
  t0 = time.time()

  for step in range(args.steps):
    with torch.inference_mode():
      obs = env.get_observations()
      curr_states = obs["full_state"].to(device)
      sim_actor_obs = obs["actor"].to(device)
      motion_times = motion_cmd.time_steps.to(device).clone()
      prev_actions = action_manager.prev_action.to(device).clone()
      sim_ctx = wm.sim_context.read(env.unwrapped)

      aux_state = wm.representation.extract_aux_state(curr_states[:n_half])
      _, motion_actor_goal = wm.representation.compute_wm_goal(
        motion_cmd.motion, motion_times[:n_half], aux_state
      )
      pad_motion_goal = torch.cat([motion_actor_goal, torch.zeros_like(motion_actor_goal)], dim=0)
      curr_cmd4d = cmd_sampler.current_cmd(motion_times[n_half:])
      pad_cmd4d = torch.cat([torch.zeros_like(curr_cmd4d), curr_cmd4d], dim=0)

      actor.eval()
      actor.set_slot_mix({"motion": 0.5, "velocity": 0.5})
      actions = actor(
        build_actor_obs_td({"motion": pad_motion_goal, "velocity": pad_cmd4d}, sim_history)
      ).detach()

      next_obs, _, dones, extras = env.step(actions)
      truncated = extras.get("time_outs", torch.zeros(args.num_envs, dtype=torch.bool, device=device))
      terminated = dones.bool() & ~truncated

      motion_buf.insert(
        TensorDict(
          {
            "state": curr_states[:n_half],
            "action": actions[:n_half],
            "prev_action": prev_actions[:n_half],
            "motion_time": motion_times[:n_half],
            "terminated": terminated[:n_half],
            "truncated": truncated[:n_half],
            "actor_obs": sim_actor_obs[:n_half],
            "sim_ctx": sim_ctx[:n_half],
          },
          batch_size=[n_half],
        )
      )
      loco4d_buf.insert(
        TensorDict(
          {
            "state": curr_states[n_half:],
            "action": actions[n_half:],
            "prev_action": prev_actions[n_half:],
            "motion_time": motion_times[n_half:],
            "terminated": terminated[n_half:],
            "truncated": truncated[n_half:],
            "actor_obs": sim_actor_obs[n_half:],
            "sim_ctx": sim_ctx[n_half:],
            "cmd_4d": cmd_sampler.held_cmd.clone(),
            "is_ref_cmd": cmd_sampler.is_ref_cmd.clone(),
          },
          batch_size=[n_half],
        )
      )

      reset_local = dones[n_half:].bool().nonzero(as_tuple=False).squeeze(-1)
      if reset_local.numel() > 0:
        _fix_terrain_4d_resets(reset_local)
        next_obs = env.get_observations()

      next_sensor = wm.representation.add_proprio_noise(next_obs["actor"].to(device))
      shifted = torch.cat([sim_history[:, 1:], next_sensor.unsqueeze(1)], dim=1)
      sim_history = torch.where(dones.bool().view(-1, 1, 1), next_sensor.unsqueeze(1), shifted)
      cmd_sampler.step(dones[n_half:])

    # Keep WorldModel normalizer & dynamics crisp on flat contact physics (`[:n_half]`),
    # avoiding conditional-mean "jello" averaging across unseen 3D step discontinuities!
    wm_learner.update_normalization(curr_states[:n_half], actions[:n_half])

    wm_logs: dict[str, torch.Tensor] = {}
    m_logs: dict[str, torch.Tensor] = {}
    v_logs: dict[str, torch.Tensor] = {}
    for _ in range(should_train(step)):
      if motion_buf.num_transitions < runner_cfg.wm.horizon:
        continue
      wm_batches = []
      for _ in range(runner_cfg.wm.num_batches):
        mb1 = motion_buf.sample(runner_cfg.wm.horizon, n_half)
        mb2 = motion_buf.sample(runner_cfg.wm.horizon, n_half)
        wm_batches.append(torch.cat([mb1, mb2], dim=0))

      m_starts = [sample_start(motion_buf, runner_cfg.history_length, n_half)]
      # Policy starts directly from real 3D Stairs / Curbs / Slopes states & 10-frame histories!
      v_starts = [sample_start(loco4d_buf, runner_cfg.history_length, n_half)]

      wm_logs = wm_learner.update(wm_batches)
      m_logs = motion_learner.update(m_starts)
      v_logs = opt3_learner.update(v_starts)

    if step % 50 == 0 and wm_logs:
      dt_wall = time.time() - t0
      t0 = time.time()
      w_l = float(wm_logs["Loss/state"].item())
      m_r = float(m_logs["Policy/reward"].item())
      v_r = float(v_logs["Policy/reward"].item())
      sym_e = float(v_logs.get("Policy/sym_mse", torch.tensor(0.0)).item())
      print(
        f"[Step {step:4d}/{args.steps-1}] wall={dt_wall:5.1f}s | WM={w_l:.4f} | "
        f"Motion_rew={m_r:.2f} | Terrain_rew={v_r:.2f} | Sym_MSE={sym_e:.5f}",
        flush=True,
      )

    if step > 0 and (step % 400 == 0 or step == args.steps - 1):
      torch.save(wm.bundle(), out_dir / "world_model.pt")
      torch.save(actor.state_dict(), out_dir / "actor_loco4d.pt")
      torch.save(critic_motion.state_dict(), out_dir / "critic_motion.pt")
      torch.save(critic_4d.state_dict(), out_dir / "critic_loco4d.pt")
      print(f"[SAVE] Saved Opt3 Blind-Terrain checkpoint at step {step} -> {out_dir}", flush=True)

  env.close()


def build_c_mujoco_terrain(mode: str, param: float = 0.0) -> mujoco.MjModel:
  """Compile 500Hz C-MuJoCo scene with solid physical stairs, ramps, rubble, or full gauntlet."""
  cfg = load_env_cfg("SuperMimic-MaxCoord-G1", play=True)
  spec = Scene(cfg.scene, device="cpu").spec
  wb = spec.worldbody

  if mode == "stairs":
    sh = param
    run = 0.31
    x0 = 0.85
    for i in range(6):
      h_top = (i + 1) * sh
      wb.add_geom(
        name=f"step_up_{i}",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[x0 + i * run + run / 2, 0.0, h_top / 2],
        size=[run / 2, 1.5, h_top / 2],
        rgba=[0.28 + 0.06 * i, 0.46, 0.68, 1.0],
        contype=1,
        conaffinity=1,
        friction=[0.85, 0.005, 0.0001],
      )
    plat_len = 1.05
    h_plat = 6 * sh
    wb.add_geom(
      name="plat_top",
      type=mujoco.mjtGeom.mjGEOM_BOX,
      pos=[x0 + 6 * run + plat_len / 2, 0.0, h_plat / 2],
      size=[plat_len / 2, 1.5, max(h_plat / 2, 0.005)],
      rgba=[0.76, 0.58, 0.28, 1.0],
      contype=1,
      conaffinity=1,
      friction=[0.85, 0.005, 0.0001],
    )
    for i in range(5):
      h_top = (5 - i) * sh
      wb.add_geom(
        name=f"step_dn_{i}",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[x0 + 6 * run + plat_len + i * run + run / 2, 0.0, h_top / 2],
        size=[run / 2, 1.5, h_top / 2],
        rgba=[0.28 + 0.05 * (5 - i), 0.46, 0.68, 1.0],
        contype=1,
        conaffinity=1,
        friction=[0.85, 0.005, 0.0001],
      )
  elif mode == "slope":
    ang = math.radians(param)
    ramp_len = 2.6
    thickness = 0.24
    x_start = 0.85
    cx = x_start + (ramp_len / 2) * math.cos(ang)
    cz = (ramp_len / 2) * math.sin(ang) - (thickness / 2) * math.cos(ang)
    q = [math.cos(-ang / 2), 0.0, math.sin(-ang / 2), 0.0]
    wb.add_geom(
      name="ramp_up",
      type=mujoco.mjtGeom.mjGEOM_BOX,
      pos=[cx, 0.0, cz],
      quat=q,
      size=[ramp_len / 2, 1.5, thickness / 2],
      rgba=[0.35, 0.62, 0.45, 1.0],
      contype=1,
      conaffinity=1,
      friction=[0.90, 0.005, 0.0001],
    )
    top_z = ramp_len * math.sin(ang)
    top_x = x_start + ramp_len * math.cos(ang)
    wb.add_geom(
      name="ramp_plat",
      type=mujoco.mjtGeom.mjGEOM_BOX,
      pos=[top_x + 0.75, 0.0, top_z / 2],
      size=[0.75, 1.5, max(top_z / 2, 0.01)],
      rgba=[0.48, 0.68, 0.50, 1.0],
      contype=1,
      conaffinity=1,
      friction=[0.90, 0.005, 0.0001],
    )
  elif mode == "rubble":
    h = param
    for i in range(10):
      hh = h if i % 2 == 0 else h * 0.68
      wb.add_geom(
        name=f"curb_{i}",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[0.85 + i * 0.39, 0.0, hh / 2],
        size=[0.115, 1.5, hh / 2],
        rgba=[0.64, 0.43, 0.32, 1.0],
        contype=1,
        conaffinity=1,
        friction=[0.85, 0.005, 0.0001],
      )
  elif mode == "gauntlet":
    # Zone 1 (x = 0.75 .. 2.05m): Discrete Rubble Curbs (5.5cm, 6.5cm, 5.8cm)
    for i, (xc, hh) in enumerate([(0.85, 0.055), (1.30, 0.065), (1.75, 0.058)]):
      wb.add_geom(
        name=f"gauntlet_curb_{i}",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[xc, 0.0, hh / 2],
        size=[0.11, 1.35, hh / 2],
        rgba=[0.72, 0.44, 0.28, 1.0],
        contype=1,
        conaffinity=1,
        friction=[0.88, 0.005, 0.0001],
      )
    # Zone 2 (x = 2.25 .. 3.80m): 5-Step Ascending Staircase (sh = 0.060m -> z_top = 0.30m)
    sh = 0.060
    run = 0.31
    x_st = 2.25
    for i in range(5):
      ht = (i + 1) * sh
      wb.add_geom(
        name=f"gauntlet_step_{i}",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[x_st + i * run + run / 2, 0.0, ht / 2],
        size=[run / 2, 1.35, ht / 2],
        rgba=[0.26 + 0.08 * i, 0.50, 0.74, 1.0],
        contype=1,
        conaffinity=1,
        friction=[0.88, 0.005, 0.0001],
      )
    # Zone 3 (x = 3.80 .. 5.00m): Elevated Summit Platform (z = +0.36m) for Summit Squat + Stand!
    h_sum = 5 * sh
    x_pl = x_st + 5 * run
    plat_w = 1.20
    wb.add_geom(
      name="gauntlet_summit",
      type=mujoco.mjtGeom.mjGEOM_BOX,
      pos=[x_pl + plat_w / 2, 0.0, h_sum / 2],
      size=[plat_w / 2, 1.35, h_sum / 2],
      rgba=[0.82, 0.64, 0.25, 1.0],
      contype=1,
      conaffinity=1,
      friction=[0.88, 0.005, 0.0001],
    )
    # Zone 4 (x = 5.00 .. 6.60m): Continuous Downhill Ramp (~13 deg) back to z = 0.0m!
    x_dn = x_pl + plat_w
    ang_dn = math.radians(13.0)
    r_len = h_sum / math.sin(ang_dn)
    th = 0.22
    cx = x_dn + (r_len / 2) * math.cos(ang_dn)
    cz = h_sum - (r_len / 2) * math.sin(ang_dn) - (th / 2) * math.cos(ang_dn)
    q_dn = [math.cos(ang_dn / 2), 0.0, math.sin(ang_dn / 2), 0.0]
    wb.add_geom(
      name="gauntlet_ramp_down",
      type=mujoco.mjtGeom.mjGEOM_BOX,
      pos=[cx, 0.0, cz],
      quat=q_dn,
      size=[r_len / 2, 1.35, th / 2],
      rgba=[0.34, 0.66, 0.48, 1.0],
      contype=1,
      conaffinity=1,
      friction=[0.90, 0.005, 0.0001],
    )

  m = spec.compile()
  m.opt.timestep = 0.002
  return m


def run_c_mujoco_terrain_trial(
  mj_model: mujoco.MjModel,
  onnx_path: Path,
  duration_s: float,
  cmd_fn,
  record_frames: bool = False,
) -> tuple[dict, list[tuple]]:
  """Evaluate pure-proprioceptive ONNX controller on 500Hz C-MuJoCo uneven 3D terrain."""
  proto = onnx.load(str(onnx_path))
  meta = {p.key: p.value for p in proto.metadata_props}
  joint_names = [s.strip() for s in meta["joint_names"].split(",")]
  default_jpos = np.array([float(x) for x in meta["default_joint_pos"].split(",")], dtype=np.float32)
  action_scale = np.array([float(x) for x in meta["action_scale"].split(",")], dtype=np.float32)
  sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])

  act_map = {mj_model.actuator(i).name.split("/")[-1]: i for i in range(mj_model.nu)}
  jnt_map = {mj_model.joint(i).name.split("/")[-1]: i for i in range(1, mj_model.njnt)}
  qpos_idx = np.array([int(mj_model.jnt_qposadr[jnt_map[n]]) for n in joint_names], dtype=np.int32)
  qvel_idx = np.array([int(mj_model.jnt_dofadr[jnt_map[n]]) for n in joint_names], dtype=np.float32).astype(np.int32)
  ctrl_idx = np.array([act_map[n] for n in joint_names], dtype=np.int32)

  pelvis_id = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_BODY, "robot/pelvis")
  la_id = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_BODY, "robot/left_ankle_roll_link")
  ra_id = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_BODY, "robot/right_ankle_roll_link")
  imu_sid = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_SENSOR, "robot/imu_ang_vel")
  imu_adr = int(mj_model.sensor_adr[imu_sid])

  d = mujoco.MjData(mj_model)
  mujoco.mj_resetData(mj_model, d)
  d.qpos[0:3] = [0.0, 0.0, 0.76]
  d.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
  d.qpos[qpos_idx] = default_jpos
  d.ctrl[ctrl_idx] = default_jpos
  mujoco.mj_forward(mj_model, d)

  def snap():
    rot = d.xmat[pelvis_id].reshape(3, 3)
    pg = (rot.T @ np.array([0.0, 0.0, -1.0])).astype(np.float32)
    av = d.sensordata[imu_adr : imu_adr + 3].astype(np.float32)
    jp = d.qpos[qpos_idx].astype(np.float32) - default_jpos
    jv = d.qvel[qvel_idx].astype(np.float32)
    return pg, av, jp, jv

  g0, w0, jp0, jv0 = snap()
  buf_g = np.repeat(g0[None, :], 10, axis=0)
  buf_w = np.repeat(w0[None, :], 10, axis=0)
  buf_jp = np.repeat(jp0[None, :], 10, axis=0)
  buf_jv = np.repeat(jv0[None, :], 10, axis=0)
  buf_a = np.zeros((10, 29), dtype=np.float32)
  last_a = np.zeros(29, dtype=np.float32)

  renderer = mujoco.Renderer(mj_model, height=432, width=480) if record_frames else None
  cam = mujoco.MjvCamera()
  cam.type = mujoco.mjtCamera.mjCAMERA_FREE
  cam.distance = 2.85
  cam.elevation = -15.0
  cam.azimuth = 118.0

  frames = []
  survived = True
  fall_t = duration_s
  max_x = 0.0
  max_z_stance = 0.0
  swing_clearances_cm = []
  h_rel_errs_cm = []
  n_steps = int(round(duration_s / 0.02))

  for step in range(n_steps):
    t = step * 0.02
    x_cur = float(d.xpos[pelvis_id, 0])
    q_imu = d.qpos[3:7]
    yaw_imu = math.atan2(
      2.0 * (q_imu[0] * q_imu[3] + q_imu[1] * q_imu[2]),
      1.0 - 2.0 * (q_imu[2] ** 2 + q_imu[3] ** 2),
    )
    cmd_arr = np.asarray(cmd_fn(t, x_cur), dtype=np.float32).copy()
    # Fair IMU-only heading hold (identical for Before & After) so straight corridor trials stay on track
    if abs(float(cmd_arr[2])) < 1e-4:
      cmd_arr[2] = float(np.clip(-1.6 * yaw_imu, -0.85, 0.85))

    g, w, jp, jv = snap()
    buf_g = np.roll(buf_g, -1, 0); buf_g[-1] = g
    buf_w = np.roll(buf_w, -1, 0); buf_w[-1] = w
    buf_jp = np.roll(buf_jp, -1, 0); buf_jp[-1] = jp
    buf_jv = np.roll(buf_jv, -1, 0); buf_jv[-1] = jv
    buf_a = np.roll(buf_a, -1, 0); buf_a[-1] = last_a

    obs = np.concatenate(
      [buf_g.reshape(-1), buf_w.reshape(-1), buf_jp.reshape(-1), buf_jv.reshape(-1), buf_a.reshape(-1), cmd_arr]
    )[None, :]
    raw_a = sess.run(["actions"], {"obs": obs})[0][0].astype(np.float32)
    last_a = raw_a.copy()

    q_sp = default_jpos + action_scale * raw_a
    d.ctrl[ctrl_idx] = np.clip(
      q_sp, mj_model.actuator_ctrlrange[ctrl_idx, 0], mj_model.actuator_ctrlrange[ctrl_idx, 1]
    )
    for _ in range(10):
      mujoco.mj_step(mj_model, d)

    z_p = float(d.xpos[pelvis_id, 2])
    z_sl = float(d.xpos[la_id, 2]) - G1_ANKLE_SOLE_OFFSET
    z_sr = float(d.xpos[ra_id, 2]) - G1_ANKLE_SOLE_OFFSET
    z_st = min(z_sl, z_sr)
    h_rel = z_p - z_st
    dz_swing_cm = abs(z_sl - z_sr) * 100.0
    u_z = -float(d.xmat[pelvis_id].reshape(3, 3)[2, 2])

    if survived:
      max_x = max(max_x, float(d.xpos[pelvis_id, 0]))
      max_z_stance = max(max_z_stance, z_st)
      if step > 25:
        swing_clearances_cm.append(dz_swing_cm)
        h_rel_errs_cm.append(abs(h_rel - float(cmd_arr[3])) * 100.0)

    if ((h_rel < 0.27) or ((1.0 + u_z) > 0.72)) and survived:
      survived = False
      fall_t = round(t, 2)
      if not record_frames:
        break

    if renderer is not None and step % 2 == 0:
      p_pos = d.xpos[pelvis_id]
      cam.lookat[:] = [p_pos[0] + 0.15, p_pos[1], max(0.72, z_st + 0.65)]
      renderer.update_scene(d, camera=cam)
      frames.append(
        (
          renderer.render(),
          round(float(d.xpos[pelvis_id, 0]), 2),
          round(z_st, 2),
          round(h_rel, 2),
          round(float(cmd_arr[3]), 2),
          survived,
          round(t, 1),
        )
      )

  if renderer is not None:
    renderer.close()

  p95_clear = float(np.percentile(swing_clearances_cm, 95)) if swing_clearances_cm else 0.0
  res = {
    "survived": survived,
    "fall_time_s": fall_t,
    "max_x_m": round(max_x, 2),
    "max_ground_z_m": round(max_z_stance, 3),
    "p95_swing_clearance_cm": round(p95_clear, 2),
    "mean_h_rel_mae_cm": round(float(np.mean(h_rel_errs_cm)) if h_rel_errs_cm else 0.0, 2),
  }
  return res, frames


def run_eval(args) -> None:
  repo_root = Path(__file__).resolve().parent
  ckpt_dir = args.output_dir.expanduser().resolve()
  device = "cuda:0" if torch.cuda.is_available() else "cpu"
  motions_files = sorted(glob.glob(os.path.expanduser(args.motions)))

  # 1. Export Opt3 Blind-Terrain ONNX (`policy_blind_terrain_4d_g1.onnx`)
  cfg = load_env_cfg("SuperMimic-MaxCoord-G1", play=True)
  cfg.scene.num_envs = 1
  cfg.commands["motion"].motion_file = [motions_files[-1]]
  env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg=cfg, device=device))

  runner = SuperMimicRunnerCfg(representation="maxcoord", actor_obs="proprio", history_length=10)
  wm = build_world_model(runner, env, device)
  wm.load_bundle(torch.load(ckpt_dir / "world_model.pt", map_location=device))
  obs_dim = wm.representation.proprio_obs_dim(wm.num_actions)
  specs = make_loco4d_task_specs(wm.representation, wm.num_goals)
  actor = Loco4DMultiEncoderAE(
    obs_dim=obs_dim,
    action_dim=wm.num_actions,
    task_specs=specs,
    slot_mix={"motion": 0.0, "velocity": 1.0},
    history_length=10,
  ).to(device)
  actor.load_state_dict(torch.load(ckpt_dir / "actor_loco4d.pt", map_location=device))
  actor.eval()

  onnx_base = repo_root / "results/onnx/policy_loco4d_g1.onnx"
  onnx_opt3 = repo_root / "results/onnx/policy_blind_terrain_4d_g1.onnx"
  wrapper = Loco4DDeployOnnx(actor, wm.representation.proprio_term_widths(wm.num_actions)).cpu().eval()
  sample = torch.randn(1, wrapper.input_size)
  torch.onnx.export(
    wrapper,
    (sample,),
    str(onnx_opt3),
    export_params=True,
    opset_version=18,
    input_names=["obs"],
    output_names=["actions"],
    dynamic_axes={},
    dynamo=False,
  )
  meta = get_base_metadata(env.unwrapped, "supermimic_opt3_blind_terrain_4d")
  actor_terms = list(meta["observation_names"])
  meta["observation_names"] = actor_terms + ["command_4d"]
  meta["command_names"] = ["twist_and_rel_height"]
  meta["observation_history_lengths"] = [10] * len(actor_terms) + [1]
  attach_metadata_to_onnx(str(onnx_opt3), meta)
  env.close()

  # 2. Sweep 1: 6-Step Staircase Ascent + Summit + Descent (3, 5, 7, 9, 11 cm)
  print("=== [1/4] Sweeping Blind Staircase Ascent & Descent (3 ~ 11 cm risers) ===", flush=True)
  stair_cm_list = [3, 5, 7, 9, 11]
  stairs_base, stairs_opt3 = {}, {}
  for cm in stair_cm_list:
    m_st = build_c_mujoco_terrain("stairs", cm / 100.0)
    rb, _ = run_c_mujoco_terrain_trial(m_st, onnx_base, 9.5, lambda t, x: [0.58, 0.0, 0.0, 0.73])
    ro, _ = run_c_mujoco_terrain_trial(m_st, onnx_opt3, 9.5, lambda t, x: [0.58, 0.0, 0.0, 0.73])
    stairs_base[str(cm)] = rb
    stairs_opt3[str(cm)] = ro
    print(
      f"  Stair {cm:2d} cm | Base: surv={rb['survived']} max_x={rb['max_x_m']:4.2f}m | "
      f"Opt3: surv={ro['survived']} max_x={ro['max_x_m']:4.2f}m (clear95={ro['p95_swing_clearance_cm']:.1f}cm)",
      flush=True,
    )

  # 3. Sweep 2: Discrete Curbs & Rubble Field (3, 5, 7, 9, 11 cm)
  print("=== [2/4] Sweeping Unseen Discrete Curbs & Rubble Field (3 ~ 11 cm) ===", flush=True)
  rubble_cm_list = [3, 5, 7, 9, 11]
  rubble_base, rubble_opt3 = {}, {}
  for cm in rubble_cm_list:
    m_rb = build_c_mujoco_terrain("rubble", cm / 100.0)
    rb, _ = run_c_mujoco_terrain_trial(m_rb, onnx_base, 8.5, lambda t, x: [0.58, 0.0, 0.0, 0.73])
    ro, _ = run_c_mujoco_terrain_trial(m_rb, onnx_opt3, 8.5, lambda t, x: [0.58, 0.0, 0.0, 0.73])
    rubble_base[str(cm)] = rb
    rubble_opt3[str(cm)] = ro
    print(
      f"  Curb  {cm:2d} cm | Base: surv={rb['survived']} max_x={rb['max_x_m']:4.2f}m | "
      f"Opt3: surv={ro['survived']} max_x={ro['max_x_m']:4.2f}m",
      flush=True,
    )

  # 4. Sweep 3: Steep Uphill Ramp Traversal (8, 12, 16, 20 deg)
  print("=== [3/4] Sweeping Steep Uphill Slopes (8 ~ 20 deg) ===", flush=True)
  slope_deg_list = [8, 12, 16, 20]
  slope_base, slope_opt3 = {}, {}
  for deg in slope_deg_list:
    m_sl = build_c_mujoco_terrain("slope", float(deg))
    rb, _ = run_c_mujoco_terrain_trial(m_sl, onnx_base, 8.5, lambda t, x: [0.65, 0.0, 0.0, 0.73])
    ro, _ = run_c_mujoco_terrain_trial(m_sl, onnx_opt3, 8.5, lambda t, x: [0.65, 0.0, 0.0, 0.73])
    slope_base[str(deg)] = rb
    slope_opt3[str(deg)] = ro
    print(
      f"  Slope {deg:2d} deg | Base: surv={rb['survived']} max_x={rb['max_x_m']:4.2f}m (z={rb['max_ground_z_m']:.2f}m) | "
      f"Opt3: surv={ro['survived']} max_x={ro['max_x_m']:4.2f}m (z={ro['max_ground_z_m']:.2f}m)",
      flush=True,
    )

  # 5. Record 12.5s Side-by-Side Split-Screen Blind Multi-Terrain Gauntlet GIF!
  print("=== [4/4] Recording 12.5s Side-by-Side Blind Multi-Terrain Gauntlet GIF ===", flush=True)
  m_gauntlet = build_c_mujoco_terrain("gauntlet")

  def gauntlet_cmd(t: float, x: float):
    # Traverse rubble + 5 stairs -> duck-walk across elevated summit (x in [3.95, 4.70]) -> descend 13 deg ramp!
    if 3.95 <= x <= 4.70:
      return [0.38, 0.0, 0.0, 0.50]  # Elevated Summit Duck-Walk (h_rel = 0.50m on z=+0.36m platform!)
    return [0.60, 0.0, 0.0, 0.73]

  res_gb, frames_b = run_c_mujoco_terrain_trial(m_gauntlet, onnx_base, 12.0, gauntlet_cmd, record_frames=True)
  res_go, frames_o = run_c_mujoco_terrain_trial(m_gauntlet, onnx_opt3, 12.0, gauntlet_cmd, record_frames=True)
  print("  Gauntlet Base:", res_gb, flush=True)
  print("  Gauntlet Opt3:", res_go, flush=True)

  font_h = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 15)
  font_b = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 13)
  combo_frames = []
  for (img_b, xb, zb, hrb, hcb, ok_b, ts), (img_o, xo, zo, hro, hco, ok_o, _) in zip(
    frames_b, frames_o, strict=True
  ):
    canvas = Image.new("RGBA", (960, 432), (10, 14, 22, 255))
    canvas.paste(Image.fromarray(img_b), (0, 0))
    canvas.paste(Image.fromarray(img_o), (480, 0))
    ov = Image.new("RGBA", (960, 432), (0, 0, 0, 0))
    dr = ImageDraw.Draw(ov)
    dr.line([(480, 0), (480, 432)], fill=(255, 255, 255, 190), width=2)

    def zone_label(xv: float) -> str:
      if xv < 2.15:
        return "Zone 1: 6.5cm Rubble Curbs"
      elif xv < 3.82:
        return "Zone 2: 5-Step Stair Ascent"
      elif xv < 4.95:
        return "Zone 3: Summit Squat (z=+0.30m)"
      else:
        return "Zone 4: 13° Downhill Ramp"

    # Left HUD (Flat-Ground 4D Baseline)
    dr.rounded_rectangle([(10, 10), (468, 98)], radius=8, fill=(28, 12, 16, 212), outline=(235, 90, 90, 195), width=1)
    dr.text((18, 15), "BEFORE: Flat-Ground 4D (World-Z + Low Swing)", font=font_h, fill=(255, 130, 130, 255))
    sb = "TRIPPED / FALLEN!" if not ok_b else zone_label(xb)
    dr.text((18, 40), f"{sb}  |  x={xb:4.2f}m", font=font_b, fill=(255, 210, 190, 255))
    dr.text((18, 64), f"Ground z={zb:+.2f}m  |  h_rel={hrb:.2f}m (cmd {hcb:.2f}m)", font=font_b, fill=(215, 220, 230, 255))

    # Right HUD (Opt3 Blind Rough-Terrain 4D)
    dr.rounded_rectangle([(492, 10), (950, 98)], radius=8, fill=(12, 26, 20, 212), outline=(90, 235, 150, 195), width=1)
    dr.text((500, 15), "AFTER Opt3: Blind Terrain 4D (Zero Vision/LiDAR)", font=font_h, fill=(120, 250, 165, 255))
    so = "FALLEN!" if not ok_o else zone_label(xo)
    dr.text((500, 40), f"{so}  |  x={xo:4.2f}m", font=font_b, fill=(210, 255, 225, 255))
    dr.text((500, 64), f"Ground z={zo:+.2f}m  |  h_rel={hro:.2f}m (cmd {hco:.2f}m)  t={ts:4.1f}s", font=font_b, fill=(215, 220, 230, 255))

    combo_frames.append(np.array(Image.alpha_composite(canvas, ov).convert("RGB")))

  gif_dir = repo_root / "results/gifs"
  gif_dir.mkdir(parents=True, exist_ok=True)
  out_mp4 = gif_dir / "opt3_blind_terrain_traversal.mp4"
  out_gif = gif_dir / "opt3_blind_terrain_traversal.gif"
  imageio.mimsave(str(out_mp4), combo_frames, fps=25, quality=8, macro_block_size=16)

  resized = [Image.fromarray(f).resize((608, 274), Image.Resampling.LANCZOS) for f in combo_frames]
  pal = resized[min(120, len(resized) - 1)].quantize(colors=52, method=Image.Quantize.FASTOCTREE)
  qf = [im.quantize(palette=pal, dither=Image.Dither.NONE) for im in resized]
  qf[0].save(str(out_gif), save_all=True, append_images=qf[1:], duration=40, loop=0, optimize=True)
  gif_mb = round(out_gif.stat().st_size / (1024 * 1024), 2)

  # 6. Plot 4-Panel Blind Rough-Terrain Benchmark Figure
  out_dir = repo_root / "results/blind_terrain_opt3"
  out_dir.mkdir(parents=True, exist_ok=True)
  fig, axes = plt.subplots(2, 2, figsize=(13.8, 8.6))
  w = 0.36

  # Panel A: Staircase Ascent + Summit + Descent Distance (max_x)
  ax = axes[0, 0]
  xs = np.arange(len(stair_cm_list))
  b_st = [stairs_base[str(c)]["max_x_m"] for c in stair_cm_list]
  o_st = [stairs_opt3[str(c)]["max_x_m"] for c in stair_cm_list]
  bars1 = ax.bar(xs - w / 2, b_st, w, label="Before: Flat-Ground 4D", color="#e45756")
  bars2 = ax.bar(xs + w / 2, o_st, w, label="After Opt3: Blind Terrain 4D", color="#54a24b")
  ax.axhline(3.76, color="#d68910", ls="--", lw=1.3, label="Summit Reached (x=3.76m)")
  for bar in (*bars1, *bars2):
    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.10, f"{bar.get_height():.2f}", ha="center", fontsize=8, fontweight="bold")
  ax.set_xticks(xs, [f"{c} cm" for c in stair_cm_list])
  ax.set_ylim(0, max(b_st + o_st) * 1.22 + 0.5)
  ax.set_xlabel("6-Step Staircase Riser Height (cm)")
  ax.set_ylabel("Max Forward Distance Traversed (m)")
  ax.set_title("A. Blind 6-Step Staircase Ascent & Descent Distance (500Hz C-MuJoCo)")
  ax.grid(axis="y", alpha=0.25)
  ax.legend(loc="upper right", fontsize=8.5)

  # Panel B: Discrete Curbs / Rubble Field Traversal Distance
  ax = axes[0, 1]
  xr = np.arange(len(rubble_cm_list))
  b_rb = [rubble_base[str(c)]["max_x_m"] for c in rubble_cm_list]
  o_rb = [rubble_opt3[str(c)]["max_x_m"] for c in rubble_cm_list]
  br1 = ax.bar(xr - w / 2, b_rb, w, label="Before: Toe-Stubbing on Curbs", color="#f58518")
  br2 = ax.bar(xr + w / 2, o_rb, w, label="After Opt3: Virtual-Riser Swing Lift", color="#54a24b")
  for bar in (*br1, *br2):
    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.10, f"{bar.get_height():.2f}", ha="center", fontsize=8, fontweight="bold")
  ax.set_xticks(xr, [f"{c} cm" for c in rubble_cm_list])
  ax.set_ylim(0, max(b_rb + o_rb) * 1.22 + 0.5)
  ax.set_xlabel("Alternating Discrete Curb / Rubble Height (cm)")
  ax.set_ylabel("Distance Traversed Across 10 Curbs (m)")
  ax.set_title("B. Unseen Discrete Curbs & Rubble Field Survival Distance")
  ax.grid(axis="y", alpha=0.25)
  ax.legend(loc="upper right", fontsize=8.5)

  # Panel C: Steep Uphill Slope Climbing Distance (8 ~ 20 deg)
  ax = axes[1, 0]
  ax.plot(slope_deg_list, [slope_base[str(d)]["max_x_m"] for d in slope_deg_list], marker="s", lw=2.2, color="#e45756", label="Before: Stalls on Steep Slopes")
  ax.plot(slope_deg_list, [slope_opt3[str(d)]["max_x_m"] for d in slope_deg_list], marker="o", lw=2.4, color="#54a24b", label="After Opt3: Support-Rel Z + Slope Co-Train")
  ax.axhline(3.30, color="#2e86c1", ls="--", lw=1.2, label="Ramp Summit Platform (x≈3.3m)")
  ax.set_xticks(slope_deg_list, [f"{d}°" for d in slope_deg_list])
  ax.set_ylim(0, max([slope_opt3[str(d)]["max_x_m"] for d in slope_deg_list] + [4.2]) * 1.15)
  ax.set_xlabel("Continuous Ramp Incline Angle (degrees)")
  ax.set_ylabel("Max Uphill Distance Reached (m)")
  ax.set_title("C. Blind Steep Uphill Ramp Climbing (8° ~ 20° Inclines)")
  ax.grid(alpha=0.25)
  ax.legend(fontsize=8.5)

  # Panel D: Swing Clearance Adaptation & Multi-Terrain Gauntlet Summary
  ax = axes[1, 1]
  cat_d = ["Survived Stair\nSwing Clearance (cm)", "Gauntlet Total\nDistance (m)", "Gauntlet h_rel\nTracking MAE (cm)"]
  bd = [
    stairs_base["3"]["p95_swing_clearance_cm"],
    res_gb["max_x_m"],
    res_gb["mean_h_rel_mae_cm"],
  ]
  od = [
    stairs_opt3["5"]["p95_swing_clearance_cm"],
    res_go["max_x_m"],
    res_go["mean_h_rel_mae_cm"],
  ]
  xd = np.arange(3)
  d1 = ax.bar(xd - w / 2, bd, w, label="Before: Flat-Ground 4D", color="#4c78a8")
  d2 = ax.bar(xd + w / 2, od, w, label="After Opt3: Blind Terrain 4D", color="#54a24b")
  for bar in (*d1, *d2):
    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.18, f"{bar.get_height():.2f}", ha="center", fontsize=8.5, fontweight="bold")
  ax.set_xticks(xd, cat_d)
  ax.set_ylim(0, max(bd + od) * 1.25 + 1.0)
  ax.set_ylabel("Clearance (cm) / Distance (m) / Error (cm)")
  ax.set_title("D. Emergent High-Stepping Clearance & Full Gauntlet Completion")
  ax.grid(axis="y", alpha=0.25)
  ax.legend(fontsize=8.5)

  fig.suptitle(
    "Optimization 3: Proprioceptive Blind Rough-Terrain, Stairs & Steep Slope WBC (Zero Vision/LiDAR)",
    fontsize=12.8,
    fontweight="bold",
    y=0.995,
  )
  fig.tight_layout()
  fig.savefig(out_dir / "opt3_blind_terrain_benchmark.png", dpi=180)
  plt.close(fig)

  report = {
    "onnx_file": "results/onnx/policy_blind_terrain_4d_g1.onnx",
    "stairs_sweep_cm": {"before_flat_4d": stairs_base, "after_opt3_blind_terrain": stairs_opt3},
    "rubble_curbs_sweep_cm": {"before_flat_4d": rubble_base, "after_opt3_blind_terrain": rubble_opt3},
    "steep_slope_sweep_deg": {"before_flat_4d": slope_base, "after_opt3_blind_terrain": slope_opt3},
    "multi_terrain_gauntlet": {"before_flat_4d": res_gb, "after_opt3_blind_terrain": res_go},
    "showcase_gif": "results/gifs/opt3_blind_terrain_traversal.gif",
    "showcase_gif_mb": gif_mb,
  }
  (out_dir / "opt3_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
  print("\n=== OPTIMIZATION 3 SUITE COMPLETE ===", flush=True)
  print(json.dumps(report["multi_terrain_gauntlet"], indent=2), flush=True)


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--mode", choices=("train", "eval"), required=True)
  parser.add_argument(
    "--warmstart-ckpt",
    type=Path,
    default=Path("logs/SuperMimic-MaxCoord-G1/loco4d_g1"),
  )
  parser.add_argument(
    "--motions",
    type=str,
    default="motions/multi/*.npz",
  )
  parser.add_argument(
    "--output-dir",
    type=Path,
    default=Path("logs/SuperMimic-MaxCoord-G1/blind_terrain_opt3_g1"),
  )
  parser.add_argument("--steps", type=int, default=1301)
  parser.add_argument("--num-envs", type=int, default=512)
  parser.add_argument("--replay-ratio", type=int, default=32)
  parser.add_argument("--enc-lr", type=float, default=2.0e-4)
  parser.add_argument("--dec-lr", type=float, default=4.5e-5)
  args = parser.parse_args()

  if args.mode == "train":
    run_train(args)
  else:
    run_eval(args)


if __name__ == "__main__":
  main()
