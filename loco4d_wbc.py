"""4D Omnidirectional + Pelvis-Height Whole-Body Controller for SuperMimic (Unitree G1).

Extends the 3D velocity interface [vx, vy, wz] with a continuous 4th command channel:
  cmd_4d = [vx_heading (m/s), vy_heading (m/s), wz_world (rad/s), h_pelvis (m)]
enabling simultaneous omnidirectional locomotion (walk, sprint, lateral crab-walk, spin)
and continuous knee-bend crouching (h_pelvis in [0.46 m, 0.78 m]) to duck under low-clearance
overhead obstacles while preserving all 5 LAFAN1 whole-body tracking skills.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import torch.nn as nn
from mjlab.utils.lab_api.math import quat_apply_inverse, yaw_quat
from tensordict import TensorDict

from loco4d_policy import encode_cmd4d
from supermimic.models import _CudaGraphNormalization, build_mlp
from supermimic.tasks.task_spec import (
  ContinuousGoalSpec,
  TaskSpec,
  build_actor_obs_td,
  make_motion_task,
)
from supermimic.utils.maxcoord_helpers import world_frame_bodies
from wbc_core import clamp_norm_obs

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.rl import RslRlVecEnvWrapper
  from mjlab.tasks.tracking.mdp.commands import MotionLoader

  from supermimic.models import Dynamics
  from supermimic.representations import StateRepresentation

# Fixed 4D command normalization: (cmd - CMD_4D_OFFSET) / CMD_4D_SCALE
CMD_4D_OFFSET = (0.0, 0.0, 0.0, 0.72)
CMD_4D_SCALE = (2.0, 1.32, 3.35, 0.25)


def fall_termination_4d(env: "ManagerBasedRlEnv") -> torch.Tensor:
  """Simulator fall termination lowered to h_root < 0.26 m to permit deep 0.45 m squats."""
  robot = env.scene["robot"]
  h_root = robot.data.root_link_pos_w[:, 2]
  u_z = robot.data.projected_gravity_b[:, 2]
  return (h_root < 0.26) | ((1.0 + u_z) > 0.70)


def build_ref_loco4d_table(
  motion: "MotionLoader", window_frames: int = 25
) -> torch.Tensor:
  """Precompute per-frame 4D reference commands [vx_h, vy_h, wz_w, h_root] from motion clips."""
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
  cmd = torch.stack(
    [v_heading[:, 0], v_heading[:, 1], ang_mean[:, 2], h_mean], dim=-1
  )

  lo = torch.tensor([-1.5, -1.32, -3.35, 0.45], device=device)
  hi = torch.tensor([2.0, 1.32, 3.35, 0.80], device=device)
  return torch.clamp(cmd, lo, hi)


def make_loco4d_task_specs(
  representation: "StateRepresentation",
  num_goals: int,
) -> list[TaskSpec]:
  """Task specs exposing both 5-skill motion tracking and 4D [vx, vy, wz, h_pelvis] sliders."""
  motion_spec = make_motion_task(representation, num_goals)

  def _dummy_extract(motion, motion_times, aux_state):
    out = torch.zeros(aux_state.shape[0], 4, device=aux_state.device)
    out[:, 3] = 0.75
    return out

  def _precompute_replay(motion):
    return build_ref_loco4d_table(motion, window_frames=25)

  vel4d_spec = TaskSpec(
    name="velocity",
    goal_dim=4,
    extract_training_goal=_dummy_extract,
    goal_specs=(
      ContinuousGoalSpec("Lin Vel X (m/s)", -1.2, 1.6, step=0.05, default=0.0),
      ContinuousGoalSpec("Lin Vel Y (m/s)", -0.6, 0.6, step=0.05, default=0.0),
      ContinuousGoalSpec("Ang Vel Z (rad/s)", -2.0, 2.0, step=0.1, default=0.0),
      ContinuousGoalSpec("Pelvis Height Z (m)", 0.46, 0.78, step=0.02, default=0.75),
    ),
    build_inference_goal_obs=lambda raw: raw,
    raw_goal_dim=4,
    precompute_replay_goal=_precompute_replay,
  )
  return [motion_spec, vel4d_spec]


class _BoundedNormalization(_CudaGraphNormalization):
  """Keep the original state_dict keys and bound every 4D view, including mirrored inputs."""

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    return clamp_norm_obs(super().forward(x))


class Loco4DMultiEncoderAE(nn.Module):
  """Multi-encoder actor with 4D [vx, vy, wz, h_pelvis] history-conditioned encoder."""

  def __init__(
    self,
    obs_dim: int,
    action_dim: int,
    task_specs: list[TaskSpec],
    slot_mix: dict[str, float],
    latent_dim: int = 32,
    motion_hidden_dims: tuple[int, ...] = (2048, 1024, 512, 256),
    vel_hidden_dims: tuple[int, ...] = (512, 256, 256),
    latent_bc_weight: float = 0.05,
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
      "cmd_offset", torch.tensor(CMD_4D_OFFSET, dtype=torch.float32), persistent=True
    )
    self.register_buffer(
      "cmd_scale", torch.tensor(CMD_4D_SCALE, dtype=torch.float32), persistent=True
    )

    self.obs_normalizer = _BoundedNormalization(obs_dim)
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
    self.loco4d_encoder = build_mlp(
      4 + history_length * obs_dim, vel_hidden_dims, output_dim=latent_dim
    )
    self.decoder = build_mlp(
      latent_dim + history_length * obs_dim,
      motion_hidden_dims,
      output_dim=action_dim,
    )
    self.set_slot_mix(slot_mix)

  def warmstart_from_3d_rl_actor(self, sd_3d: dict[str, torch.Tensor]) -> None:
    """Surgically transfer 3D RL velocity encoder + shared decoder + motion encoder into 4D."""
    own_sd = self.state_dict()
    for k, v in sd_3d.items():
      if k in own_sd and own_sd[k].shape == v.shape:
        own_sd[k].copy_(v)
      elif k == "vel_encoder.0.weight":
        # Expand input layer (512, 933) -> (512, 934) by inserting zero column at idx 3 (height channel)!
        w_new = own_sd["loco4d_encoder.0.weight"]
        w_new.zero_()
        w_new[:, :3].copy_(v[:, :3])
        w_new[:, 4:].copy_(v[:, 3:])
      elif k.startswith("vel_encoder."):
        target_k = k.replace("vel_encoder.", "loco4d_encoder.", 1)
        if target_k in own_sd and own_sd[target_k].shape == v.shape:
          own_sd[target_k].copy_(v)
    self.load_state_dict(own_sd)

  def set_slot_mix(self, slot_mix: dict[str, float]) -> None:
    fractions = [slot_mix.get(name, 0.0) for name in self._task_names]
    self._slot_fractions = fractions

  def slot_ranges(self, batch_size: int) -> list[tuple[int, int]]:
    ranges: list[tuple[int, int]] = []
    off = 0
    last = len(self._slot_fractions) - 1
    for i, frac in enumerate(self._slot_fractions):
      hi = batch_size if i == last else off + int(round(batch_size * frac))
      ranges.append((off, hi))
      off = hi
    return ranges

  def encode_cmd4d(self, cmd_4d: torch.Tensor, history_flat: torch.Tensor) -> torch.Tensor:
    return encode_cmd4d(self, cmd_4d, history_flat)

  def forward(self, obs_td: TensorDict) -> torch.Tensor:
    slots = self.slot_ranges(obs_td.shape[0])
    history_n = self.obs_normalizer(obs_td["history"])
    history_flat = history_n.flatten(start_dim=1)

    z_parts: list[torch.Tensor] = []
    for name, (lo, hi) in zip(self._task_names, slots, strict=True):
      if lo == hi:
        continue
      if name == "motion":
        goal_n = self.goal_normalizers["motion"](obs_td["goal_motion"][lo:hi])
        z_parts.append(torch.tanh(self.encoders["motion"](goal_n)))
      elif name == "velocity":
        z_parts.append(self.encode_cmd4d(obs_td["goal_velocity"][lo:hi], history_flat[lo:hi]))
      else:
        raise ValueError(f"Unsupported task {name}")

    z = torch.cat(z_parts, dim=0)
    return self.decoder(torch.cat([z, history_flat], dim=-1))


def loco4d_tracking_reward(
  aux_state: torch.Tensor,
  rep_state: torch.Tensor,
  joint_state: torch.Tensor,
  action: torch.Tensor,
  last_action: torch.Tensor,
  cmd_4d: torch.Tensor,
  soft_joint_pos_limits: torch.Tensor,
  num_bodies: int,
  torso_body_index: int,
  dt: float,
) -> torch.Tensor:
  """Differentiable 4D [vx, vy, wz, h_pelvis] reward with upright-torso squat regularization."""
  _, body_rot_mat, body_lin_vel, body_ang_vel = world_frame_bodies(
    aux_state, rep_state, num_bodies
  )
  q_yaw = yaw_quat(aux_state[..., 3:7])

  # 1. Planar root velocity in heading frame (weight 2.0, std 0.45)
  root_vel_w = body_lin_vel[..., 0, :]
  v_heading = quat_apply_inverse(q_yaw, root_vel_w)
  lin_err_sq = torch.sum((v_heading[..., :2] - cmd_4d[..., :2]) ** 2, dim=-1)
  rew_lin = 2.0 * torch.exp(-lin_err_sq / (0.45**2))

  # 2. World yaw rate (weight 1.5)
  wz = body_ang_vel[..., 0, 2]
  yaw_err_sq = (wz - cmd_4d[..., 2]) ** 2
  rew_yaw = 1.5 * torch.exp(-yaw_err_sq / 0.50)

  # 3. Pelvis height tracking: sharp Gaussian peak (std=0.075m) + global quadratic BPTT pull + vz damping
  h_root = aux_state[..., 2]
  h_err = h_root - cmd_4d[..., 3]
  rew_height = 2.5 * torch.exp(-(h_err**2) / (0.075**2)) - 6.0 * (h_err**2)
  vz_penalty = 0.12 * (root_vel_w[..., 2] ** 2)

  # 4. Action smoothness & soft joint limit penalty
  action_rate = torch.sum((action - last_action) ** 2, dim=-1)
  joint_pos, _ = joint_state.chunk(2, dim=-1)
  lo, hi = soft_joint_pos_limits.unbind(-1)
  joint_limit = ((lo - joint_pos).clamp(min=0) + (joint_pos - hi).clamp(min=0)).sum(-1)

  # 5. Keep torso upright during deep squats so head height drops cleanly under low beams!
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
    - vz_penalty
    - 0.25 * action_rate
    - 2.0 * joint_limit
    - 4.0 * torso_sideways_lean
    - 3.0 * torso_pitch_lean
    - 0.05 * torso_rp_rate
  )
  return dt * total


def loco4d_fall_term_prob(
  aux_state: torch.Tensor, termination_softness: float = 0.05
) -> torch.Tensor:
  """Differentiable soft fall termination with 0.26 m floor so 0.46 m deep squats are unrestricted."""
  h_root = aux_state[..., 2]
  root_quat = aux_state[..., 3:7]
  one_plus_uz = 2.0 * (root_quat[..., 1:3] ** 2).sum(-1)
  height_ratio = (0.52 - h_root) / 0.26
  tilt_ratio = one_plus_uz / 0.70
  fall_norm = torch.maximum(height_ratio, tilt_ratio)
  return torch.sigmoid((fall_norm - 1.0) / termination_softness)


class Loco4DWorldModelEnv:
  """Differentiable World Model environment for 4D [vx, vy, wz, h_pelvis] RL optimization."""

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
    # Max positive step reward: dt * (2.0 + 1.5 + 2.5) = dt * 6.0
    self.max_step_reward = representation.dt * 6.0

    motion_cmd = env.unwrapped.command_manager.get_term("motion")
    self.motion = motion_cmd.motion
    body_names = list(motion_cmd.cfg.body_names)
    self._torso_index = body_names.index("torso_link")
    self.ref_cmd4d_table = build_ref_loco4d_table(self.motion, window_frames=25)

  def reset(self, batch: TensorDict) -> TensorDict:
    full_states = batch["state"]
    self.aux_state = self.representation.extract_aux_state(full_states).detach()
    self.rep_state = self.representation.represent(full_states).detach()
    self.joint_state = self.representation.joint_state(self.rep_state)
    self.last_actions = batch["prev_action"].detach()
    self.sim_ctx = batch["sim_ctx"]
    self.motion_times = batch["motion_time"]
    self.held_cmd = batch["cmd_4d"].detach()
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
    rewards = loco4d_tracking_reward(
      aux_state=self.aux_state,
      rep_state=self.rep_state,
      joint_state=self.joint_state,
      action=actions,
      last_action=self.last_actions,
      cmd_4d=self.curr_cmd4d,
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
    ref_cmd = self.ref_cmd4d_table[self.motion_times]
    self.curr_cmd4d = torch.where(
      self.is_ref_cmd.unsqueeze(-1), ref_cmd, self.held_cmd
    )
    self._actor_motion_goal = actor_motion_goal

  def get_observations(self) -> TensorDict:
    history = self._latest_sensor.unsqueeze(1)
    if self.history_length > 1:
      history = torch.cat([self._past_sensors, history], dim=1)
    critic = torch.cat([self.rep_state, self.curr_cmd4d, self.sim_ctx], dim=-1)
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
