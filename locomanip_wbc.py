"""18D Upper-Lower Body Decoupled Whole-Body Loco-Manipulation for SuperMimic (Unitree G1).

Command Interface (18 dimensions):
  - Lower-body 4D [0:4]  : [vx_heading (m/s), vy_heading (m/s), wz_world (rad/s), h_pelvis (m)]
  - Upper-body 14D [4:18]: Target joint angles (rad) for left & right 7-DoF arms (joints[15:29])

Key Architectural Innovations:
1. Surgical 4D -> 18D Zero-Column Warm-Start: Preserves converged 4D omnidirectional crouch-walking
   on step 0 while carving out 14-DoF independent upper-body manipulation & whole-body CoM compensation.
2. Adaptive Feedforward + Learned Whole-Body Residual: Combines learnable scaled arm-target feedforward
   with shared-decoder dynamic torque residuals (compensating gravity & handheld payloads under low-Kp PD),
   while legs & waist (joints[0:15]) actively counter-balance upper-body angular momentum shifts.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import torch.nn as nn
from mjlab.utils.lab_api.math import quat_apply_inverse, yaw_quat
from tensordict import TensorDict

from loco4d_wbc import loco4d_fall_term_prob
from supermimic.models import _CudaGraphNormalization, build_mlp
from supermimic.tasks.task_spec import (
  ContinuousGoalSpec,
  TaskSpec,
  build_actor_obs_td,
  make_motion_task,
)
from supermimic.utils.maxcoord_helpers import world_frame_bodies

if TYPE_CHECKING:
  from mjlab.rl import RslRlVecEnvWrapper
  from mjlab.tasks.tracking.mdp.commands import MotionLoader

  from supermimic.models import Dynamics
  from supermimic.representations import StateRepresentation

# Default 14-DoF arm joint positions (joints 15..28: left 7-DoF + right 7-DoF)
DEFAULT_ARM_POS = (
  0.200, 0.200, 0.000, 0.600, 0.000, 0.000, 0.000,
  0.200, -0.200, 0.000, 0.600, 0.000, 0.000, 0.000,
)
# Unitree G1 arm action_scale (5020 shoulder/elbow/wrist_roll = 0.439, 4010 wrist_pitch/yaw = 0.075)
ARM_ACTION_SCALE = (
  0.439, 0.439, 0.439, 0.439, 0.439, 0.075, 0.075,
  0.439, 0.439, 0.439, 0.439, 0.439, 0.075, 0.075,
)

CMD_18D_OFFSET = (0.0, 0.0, 0.0, 0.72) + DEFAULT_ARM_POS
CMD_18D_SCALE = (2.0, 1.32, 3.35, 0.25) + (1.50,) * 14

ARM_JOINT_LABELS = (
  "L Shoulder Pitch", "L Shoulder Roll", "L Shoulder Yaw", "L Elbow",
  "L Wrist Roll", "L Wrist Pitch", "L Wrist Yaw",
  "R Shoulder Pitch", "R Shoulder Roll", "R Shoulder Yaw", "R Elbow",
  "R Wrist Roll", "R Wrist Pitch", "R Wrist Yaw",
)


def build_ref_locomanip18d_table(
  motion: "MotionLoader", window_frames: int = 25
) -> torch.Tensor:
  """Precompute 18D reference commands [vx, vy, wz, h_root, q_arm_14d] from motion dataset."""
  device = motion.root_lin_vel_w.device
  half = window_frames // 2
  offsets = torch.arange(window_frames, device=device) - half

  ends = motion.motion_ends.to(device)
  starts = torch.cat([torch.zeros(1, dtype=ends.dtype, device=device), ends[:-1]])

  lin_mean = torch.empty_like(motion.root_lin_vel_w)
  ang_mean = torch.empty_like(motion.root_ang_vel_w)
  h_mean = torch.empty(motion.root_pos_w.shape[0], device=device)

  for s_t, e_t in zip(starts.tolist(), ends.tolist(), strict=True):
    frames = torch.arange(s_t, e_t, device=device)
    idx = (frames.unsqueeze(-1) + offsets).clamp(min=s_t, max=e_t - 1)
    lin_mean[s_t:e_t] = motion.root_lin_vel_w[idx].mean(dim=1)
    ang_mean[s_t:e_t] = motion.root_ang_vel_w[idx].mean(dim=1)
    h_mean[s_t:e_t] = motion.root_pos_w[idx, 2].mean(dim=1)

  q_yaw = yaw_quat(motion.root_quat_w)
  v_heading = quat_apply_inverse(q_yaw, lin_mean)
  loco_4d = torch.stack(
    [
      v_heading[:, 0].clamp(-1.5, 2.0),
      v_heading[:, 1].clamp(-1.32, 1.32),
      ang_mean[:, 2].clamp(-3.35, 3.35),
      h_mean.clamp(0.45, 0.80),
    ],
    dim=-1,
  )
  arm_14d = motion.joint_pos[:, 15:29].to(device)
  return torch.cat([loco_4d, arm_14d], dim=-1)


def make_locomanip_task_specs(
  representation: "StateRepresentation",
  num_goals: int,
) -> list[TaskSpec]:
  """Task specs exposing 5-skill motion and 18D Loco-Manipulation sliders for Viser 3D."""
  motion_spec = make_motion_task(representation, num_goals)

  def _dummy_extract(motion, motion_times, aux_state):
    out = torch.zeros(aux_state.shape[0], 18, device=aux_state.device)
    out[:, 3] = 0.75
    out[:, 4:] = torch.tensor(DEFAULT_ARM_POS, device=aux_state.device)
    return out

  arm_sliders = tuple(
    ContinuousGoalSpec(f"{lbl} (rad)", -2.4, 2.0, step=0.05, default=dval)
    for lbl, dval in zip(ARM_JOINT_LABELS, DEFAULT_ARM_POS, strict=True)
  )

  locomanip_spec = TaskSpec(
    name="velocity",
    goal_dim=18,
    extract_training_goal=_dummy_extract,
    goal_specs=(
      ContinuousGoalSpec("Lin Vel X (m/s)", -1.2, 1.5, step=0.05, default=0.0),
      ContinuousGoalSpec("Lin Vel Y (m/s)", -0.6, 0.6, step=0.05, default=0.0),
      ContinuousGoalSpec("Ang Vel Z (rad/s)", -2.0, 2.0, step=0.1, default=0.0),
      ContinuousGoalSpec("Pelvis Height Z (m)", 0.46, 0.78, step=0.02, default=0.75),
      *arm_sliders,
    ),
    build_inference_goal_obs=lambda raw: raw,
    raw_goal_dim=18,
    precompute_replay_goal=lambda m: build_ref_locomanip18d_table(m, window_frames=25),
  )
  return [motion_spec, locomanip_spec]


class LocoManip18DMultiEncoderAE(nn.Module):
  """Multi-encoder actor supporting 5-skill motion and 18D Upper-Lower Decoupled Loco-Manipulation."""

  def __init__(
    self,
    obs_dim: int,
    action_dim: int,
    task_specs: list[TaskSpec],
    slot_mix: dict[str, float],
    latent_dim: int = 32,
    motion_hidden_dims: tuple[int, ...] = (2048, 1024, 512, 256),
    vel_hidden_dims: tuple[int, ...] = (512, 256, 256),
    latent_bc_weight: float = 0.04,
    history_length: int = 10,
  ):
    super().__init__()
    self.obs_dim = obs_dim
    self.history_length = history_length
    self.latent_dim = latent_dim
    self.latent_bc_weight = latent_bc_weight
    self.task_specs = task_specs
    self._task_names = [ts.name for ts in task_specs]
    self._aux_loss = torch.zeros(0)

    self.register_buffer(
      "cmd_offset", torch.tensor(CMD_18D_OFFSET, dtype=torch.float32), persistent=True
    )
    self.register_buffer(
      "cmd_scale", torch.tensor(CMD_18D_SCALE, dtype=torch.float32), persistent=True
    )
    self.register_buffer(
      "default_arm_pos", torch.tensor(DEFAULT_ARM_POS, dtype=torch.float32), persistent=True
    )
    self.register_buffer(
      "arm_action_scale", torch.tensor(ARM_ACTION_SCALE, dtype=torch.float32), persistent=True
    )
    # Learnable per-arm-joint feedforward gain (initialized to 0.0 for seamless step-0 continuity!)
    self.arm_ff_gain = nn.Parameter(torch.zeros(14, dtype=torch.float32))

    self.obs_normalizer = _CudaGraphNormalization(obs_dim)
    self.goal_normalizers = nn.ModuleDict(
      {ts.name: _CudaGraphNormalization(ts.goal_dim) for ts in task_specs}
    )
    self.encoders = nn.ModuleDict(
      {
        "motion": build_mlp(
          task_specs[0].goal_dim, motion_hidden_dims, output_dim=latent_dim
        ),
      }
    )
    self.locomanip_encoder = build_mlp(
      18 + history_length * obs_dim, vel_hidden_dims, output_dim=latent_dim
    )
    self.decoder = build_mlp(
      latent_dim + history_length * obs_dim,
      motion_hidden_dims,
      output_dim=action_dim,
    )
    self.set_slot_mix(slot_mix)

  def warmstart_from_4d_actor(self, sd_4d: dict[str, torch.Tensor]) -> None:
    """Surgically transfer 4D [vx,vy,wz,h] actor weights into 18D [vx,vy,wz,h,q_arm_14]."""
    own = self.state_dict()
    for k, v in sd_4d.items():
      if k in own and own[k].shape == v.shape:
        own[k].copy_(v)
      elif k == "loco4d_encoder.0.weight":
        # Expand (512, 4 + 930) -> (512, 18 + 930) with zero columns on [4:18] arm channels!
        w_new = own["locomanip_encoder.0.weight"]
        w_new.zero_()
        w_new[:, :4].copy_(v[:, :4])
        w_new[:, 18:].copy_(v[:, 4:])
      elif k.startswith("loco4d_encoder."):
        tk = k.replace("loco4d_encoder.", "locomanip_encoder.", 1)
        if tk in own and own[tk].shape == v.shape:
          own[tk].copy_(v)
    self.load_state_dict(own)
    # Start arm feedforward gain at 0.35 so arms immediately respond while decoder refines balance
    with torch.no_grad():
      self.arm_ff_gain.fill_(0.35)

  def set_slot_mix(self, slot_mix: dict[str, float]) -> None:
    self._slot_fractions = [slot_mix.get(name, 0.0) for name in self._task_names]

  def slot_ranges(self, batch_size: int) -> list[tuple[int, int]]:
    ranges: list[tuple[int, int]] = []
    off = 0
    last = len(self._slot_fractions) - 1
    for i, frac in enumerate(self._slot_fractions):
      hi = batch_size if i == last else off + int(round(batch_size * frac))
      ranges.append((off, hi))
      off = hi
    return ranges

  def encode_cmd18d(self, cmd_18d: torch.Tensor, history_flat: torch.Tensor) -> torch.Tensor:
    cmd_n = (cmd_18d - self.cmd_offset) / self.cmd_scale
    return torch.tanh(self.locomanip_encoder(torch.cat([cmd_n, history_flat], dim=-1)))

  def apply_arm_ff(self, base_actions: torch.Tensor, cmd_18d: torch.Tensor) -> torch.Tensor:
    arm_ff = self.arm_ff_gain * (cmd_18d[:, 4:18] - self.default_arm_pos) / self.arm_action_scale
    return torch.cat([base_actions[:, :15], base_actions[:, 15:29] + arm_ff], dim=-1)

  def forward(self, obs_td: TensorDict) -> torch.Tensor:
    slots = self.slot_ranges(obs_td.shape[0])
    history_n = self.obs_normalizer(obs_td["history"])
    history_flat = history_n.flatten(start_dim=1)

    out_parts: list[torch.Tensor] = []
    for name, (lo, hi) in zip(self._task_names, slots, strict=True):
      if lo == hi:
        continue
      h_sub = history_flat[lo:hi]
      if name == "motion":
        goal_n = self.goal_normalizers["motion"](obs_td["goal_motion"][lo:hi])
        z_m = torch.tanh(self.encoders["motion"](goal_n))
        out_parts.append(self.decoder(torch.cat([z_m, h_sub], dim=-1)))
      elif name == "velocity":
        c18 = obs_td["goal_velocity"][lo:hi]
        z_v = self.encode_cmd18d(c18, h_sub)
        dec_act = self.decoder(torch.cat([z_v, h_sub], dim=-1))
        out_parts.append(self.apply_arm_ff(dec_act, c18))
      else:
        raise ValueError(f"Unsupported task {name}")

    return torch.cat(out_parts, dim=0)


def locomanip_tracking_reward(
  aux_state: torch.Tensor,
  rep_state: torch.Tensor,
  joint_state: torch.Tensor,
  action: torch.Tensor,
  last_action: torch.Tensor,
  cmd_18d: torch.Tensor,
  soft_joint_pos_limits: torch.Tensor,
  num_bodies: int,
  torso_body_index: int,
  dt: float,
) -> torch.Tensor:
  """Differentiable 18D Loco-Manipulation reward: 4D lower-body + 14D arm pose + posture stability."""
  _, body_rot_mat, body_lin_vel, body_ang_vel = world_frame_bodies(
    aux_state, rep_state, num_bodies
  )
  q_yaw = yaw_quat(aux_state[..., 3:7])

  # 1. Planar root velocity in heading frame (weight 2.0)
  root_vel_w = body_lin_vel[..., 0, :]
  v_heading = quat_apply_inverse(q_yaw, root_vel_w)
  lin_err_sq = torch.sum((v_heading[..., :2] - cmd_18d[..., :2]) ** 2, dim=-1)
  rew_lin = 2.0 * torch.exp(-lin_err_sq / (0.45**2))

  # 2. World yaw rate (weight 1.5)
  wz = body_ang_vel[..., 0, 2]
  rew_yaw = 1.5 * torch.exp(-((wz - cmd_18d[..., 2]) ** 2) / 0.50)

  # 3. Pelvis height tracking (weight 2.2 + global quadratic pull)
  h_root = aux_state[..., 2]
  h_err = h_root - cmd_18d[..., 3]
  rew_height = 2.2 * torch.exp(-(h_err**2) / (0.075**2)) - 5.5 * (h_err**2)
  vz_penalty = 0.10 * (root_vel_w[..., 2] ** 2)

  # 4. Upper-body 14-DoF arm joint tracking (sharp Gaussian + global MSE pull + arm velocity damping)
  joint_pos, joint_vel = joint_state.chunk(2, dim=-1)
  arm_pos = joint_pos[..., 15:29]
  arm_vel = joint_vel[..., 15:29]
  arm_err_sq = torch.mean((arm_pos - cmd_18d[..., 4:18]) ** 2, dim=-1)
  rew_arms = 2.5 * torch.exp(-arm_err_sq / (0.18**2)) - 2.0 * arm_err_sq
  arm_vel_pen = 0.012 * torch.mean(arm_vel**2, dim=-1)

  # 5. Smoothness, soft joint limits & upright torso posture
  action_rate = torch.sum((action - last_action) ** 2, dim=-1)
  lo, hi = soft_joint_pos_limits.unbind(-1)
  joint_limit = ((lo - joint_pos).clamp(min=0) + (joint_pos - hi).clamp(min=0)).sum(-1)

  torso_z_w = body_rot_mat[..., torso_body_index, :, 2]
  torso_z_h = quat_apply_inverse(q_yaw, torso_z_w)
  torso_sideways_lean = torso_z_h[..., 1] ** 2
  torso_pitch_lean = (1.0 - torso_z_w[..., 2].clamp(max=1.0)) ** 2
  torso_w_h = quat_apply_inverse(q_yaw, body_ang_vel[..., torso_body_index, :])
  torso_rp_rate = torso_w_h[..., 0] ** 2 + torso_w_h[..., 1] ** 2

  total = (
    rew_lin
    + rew_yaw
    + rew_height
    + rew_arms
    - vz_penalty
    - arm_vel_pen
    - 0.20 * action_rate
    - 2.0 * joint_limit
    - 3.5 * torso_sideways_lean
    - 2.5 * torso_pitch_lean
    - 0.05 * torso_rp_rate
  )
  return dt * total


class LocoManipWorldModelEnv:
  """Differentiable World Model environment for 18D Upper-Lower Body Decoupled WBC."""

  def __init__(
    self,
    dynamics: "Dynamics",
    representation: "StateRepresentation",
    env: "RslRlVecEnvWrapper",
    history_length: int = 10,
    termination_softness: float = 0.05,
  ) -> None:
    self.dynamics = dynamics
    self.representation = representation
    self.history_length = history_length
    self._termination_softness = termination_softness
    # Max positive step reward: dt * (2.0 + 1.5 + 2.2 + 2.5) = dt * 8.2
    self.max_step_reward = representation.dt * 8.2

    motion_cmd = env.unwrapped.command_manager.get_term("motion")
    self.motion = motion_cmd.motion
    body_names = list(motion_cmd.cfg.body_names)
    self._torso_index = body_names.index("torso_link")
    self.ref_cmd18d_table = build_ref_locomanip18d_table(self.motion, window_frames=25)

  def reset(self, batch: TensorDict) -> TensorDict:
    full_states = batch["state"]
    self.aux_state = self.representation.extract_aux_state(full_states).detach()
    self.rep_state = self.representation.represent(full_states).detach()
    self.joint_state = self.representation.joint_state(self.rep_state)
    self.last_actions = batch["prev_action"].detach()
    self.sim_ctx = batch["sim_ctx"]
    self.motion_times = batch["motion_time"]
    self.held_cmd = batch["cmd_18d"].detach()
    self.is_ref_cmd = batch["is_ref_cmd"].detach()

    self._update_goal()
    if self.history_length > 1:
      self._past_sensors = self._warmstart_past_sensors(batch)
    self._latest_sensor = self._synth_sensor()
    return self.get_observations()

  def step(
    self, actions: torch.Tensor
  ) -> tuple[TensorDict, torch.Tensor, torch.Tensor]:
    self.aux_state, self.rep_state = self.dynamics(
      self.rep_state, actions, self.aux_state, self.sim_ctx
    )
    self.joint_state = self.representation.joint_state(self.rep_state)
    term_prob = loco4d_fall_term_prob(self.aux_state, self._termination_softness)
    rewards = locomanip_tracking_reward(
      aux_state=self.aux_state,
      rep_state=self.rep_state,
      joint_state=self.joint_state,
      action=actions,
      last_action=self.last_actions,
      cmd_18d=self.curr_cmd18d,
      soft_joint_pos_limits=self.representation._soft_joint_pos_limits,
      num_bodies=self.representation.num_bodies,
      torso_body_index=self._torso_index,
      dt=self.representation.dt,
    )
    self.last_actions = actions
    self._advance_commands()

    if self.history_length > 1:
      self._past_sensors = torch.cat(
        [self._past_sensors[:, 1:], self._latest_sensor.unsqueeze(1)], dim=1
      )
    self._latest_sensor = self._synth_sensor()
    return self.get_observations(), rewards, term_prob

  def _synth_sensor(self) -> torch.Tensor:
    return self.representation.compute_actor_sensor(
      self.rep_state,
      self.sim_ctx,
      aux_state=self.aux_state,
      joint_state=self.joint_state,
      last_action=self.last_actions,
      noisy=True,
    )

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
    ref_cmd = self.ref_cmd18d_table[self.motion_times]
    self.curr_cmd18d = torch.where(
      self.is_ref_cmd.unsqueeze(-1), ref_cmd, self.held_cmd
    )
    self._actor_motion_goal = actor_motion_goal

  def get_observations(self) -> TensorDict:
    history = self._latest_sensor.unsqueeze(1)
    if self.history_length > 1:
      history = torch.cat([self._past_sensors, history], dim=1)
    critic = torch.cat([self.rep_state, self.curr_cmd18d, self.sim_ctx], dim=-1)
    obs_td = build_actor_obs_td(
      {"motion": self._actor_motion_goal, "velocity": self.curr_cmd18d},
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
