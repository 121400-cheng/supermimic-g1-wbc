"""Paper-faithful RL Velocity Interface for SuperMimic (§4.5, Table A.4, Table A.6, Appendix B & G).

Implements:
1. History-conditioned Velocity Encoder: (cmd_norm(3), obs_history_norm(10*obs_dim)) -> tanh(z(32))
   with stop-gradient on shared decoder weights (Appendix B) and 0.1 MSE latent alignment
   only on reference-command rollouts (Appendix G.1).
2. Differentiable Velocity-Tracking Reward & Soft Fall Termination (Table A.6) in MaxCoord.
3. RLVelocityWorldModelEnv & RLVelocityPolicyLearner (CUDA-graph & torch.compile compatible).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import torch.nn as nn
from mjlab.utils.lab_api.math import quat_apply_inverse, yaw_quat
from tensordict import TensorDict

from supermimic.learners.learner_utils import build_optimizers, graph_state
from supermimic.learners.policy_learner import (
  ActorCriticPolicyLearner,
  ActorCriticPolicyLearnerCfg,
)
from supermimic.models import _CudaGraphNormalization, build_mlp
from supermimic.tasks.task_spec import (
  ContinuousGoalSpec,
  TaskSpec,
  build_actor_obs_td,
  make_motion_task,
)
from supermimic.utils.maxcoord_helpers import world_frame_bodies

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.rl import RslRlVecEnvWrapper
  from mjlab.tasks.tracking.mdp.commands import MotionLoader

  from supermimic.models import Dynamics
  from supermimic.representations import StateRepresentation

# Appendix G.1 uniform command bounds used for fixed command normalization.
CMD_SCALE = (2.0, 1.32, 3.35)


def fall_termination(env: "ManagerBasedRlEnv") -> torch.Tensor:
  """Simulator fall-only termination matching Table A.6: h_root < 0.35 m or 1 + u_z > 0.7."""
  robot = env.scene["robot"]
  h_root = robot.data.root_link_pos_w[:, 2]
  u_z = robot.data.projected_gravity_b[:, 2]
  return (h_root < 0.35) | ((1.0 + u_z) > 0.7)


def build_ref_velocity_table(
  motion: "MotionLoader", window_frames: int = 25
) -> torch.Tensor:
  """Precompute per-frame 25-frame centered heading-frame velocity commands (Appendix G.1).

  Clamps windows strictly within each clip's boundaries [clip_start, clip_end - 1].
  Returns shape (total_frames, 3): [vx_heading, vy_heading, wz_world].
  """
  device = motion.root_lin_vel_w.device
  total = motion.root_lin_vel_w.shape[0]
  half = window_frames // 2
  offsets = torch.arange(window_frames, device=device) - half

  ends = motion.motion_ends.to(device)
  starts = torch.cat([torch.zeros(1, dtype=ends.dtype, device=device), ends[:-1]])

  lin_mean = torch.empty_like(motion.root_lin_vel_w)
  ang_mean = torch.empty_like(motion.root_ang_vel_w)

  for s_t, e_t in zip(starts.tolist(), ends.tolist(), strict=True):
    frames = torch.arange(s_t, e_t, device=device)
    idx = (frames.unsqueeze(-1) + offsets).clamp(min=s_t, max=e_t - 1)
    lin_mean[s_t:e_t] = motion.root_lin_vel_w[idx].mean(dim=1)
    ang_mean[s_t:e_t] = motion.root_ang_vel_w[idx].mean(dim=1)

  q_yaw = yaw_quat(motion.root_quat_w)
  v_heading = quat_apply_inverse(q_yaw, lin_mean)
  cmd = torch.stack([v_heading[:, 0], v_heading[:, 1], ang_mean[:, 2]], dim=-1)

  lo = torch.tensor([-1.5, -1.32, -3.35], device=device)
  hi = torch.tensor([2.0, 1.32, 3.35], device=device)
  return torch.clamp(cmd, lo, hi)


def make_rl_velocity_task_specs(
  representation: "StateRepresentation",
  num_goals: int,
) -> list[TaskSpec]:
  """Task specs for Viser viewer & actor routing (motion + RL velocity)."""
  motion_spec = make_motion_task(representation, num_goals)

  def _dummy_extract(motion, motion_times, aux_state):
    return torch.zeros(aux_state.shape[0], 3, device=aux_state.device)

  def _precompute_replay(motion):
    return build_ref_velocity_table(motion, window_frames=25)

  vel_spec = TaskSpec(
    name="velocity",
    goal_dim=3,
    extract_training_goal=_dummy_extract,
    goal_specs=(
      ContinuousGoalSpec("Lin Vel X (m/s)", -1.5, 2.0, step=0.05, default=0.0),
      ContinuousGoalSpec("Lin Vel Y (m/s)", -1.3, 1.3, step=0.05, default=0.0),
      ContinuousGoalSpec("Ang Vel Z (rad/s)", -3.0, 3.0, step=0.1, default=0.0),
    ),
    build_inference_goal_obs=lambda raw: raw,
    raw_goal_dim=3,
    precompute_replay_goal=_precompute_replay,
  )
  return [motion_spec, vel_spec]


class RLVelocityMultiEncoderAE(nn.Module):
  """Multi-encoder actor where the velocity encoder receives (cmd_norm, history_norm).

  State-dict compatible with MultiEncoderAE for obs_normalizer, goal_normalizers.motion,
  encoders.motion, and decoder, while adding history-conditioned vel_encoder (Table A.4).
  """

  def __init__(
    self,
    obs_dim: int,
    action_dim: int,
    task_specs: list[TaskSpec],
    slot_mix: dict[str, float],
    latent_dim: int = 32,
    motion_hidden_dims: tuple[int, ...] = (2048, 1024, 512, 256),
    vel_hidden_dims: tuple[int, ...] = (512, 256, 256),
    latent_bc_weight: float = 0.1,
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
      "cmd_scale", torch.tensor(CMD_SCALE, dtype=torch.float32), persistent=True
    )

    # Preserve exact parameter/buffer paths of MultiEncoderAE for pretrained motion + decoder
    self.obs_normalizer = _CudaGraphNormalization(obs_dim)
    self.goal_normalizers = nn.ModuleDict(
      {ts.name: _CudaGraphNormalization(ts.goal_dim) for ts in task_specs}
    )
    self.encoders = nn.ModuleDict(
      {
        "motion": build_mlp(
          task_specs[0].goal_dim, motion_hidden_dims, output_dim=latent_dim
        ),
        # Keep unused legacy key only if someone inspects ModuleDict; actual velocity path uses vel_encoder
      }
    )
    self.vel_encoder = build_mlp(
      3 + history_length * obs_dim, vel_hidden_dims, output_dim=latent_dim
    )
    self.decoder = build_mlp(
      latent_dim + history_length * obs_dim,
      motion_hidden_dims,
      output_dim=action_dim,
    )
    self.set_slot_mix(slot_mix)

  def load_pretrained_motion_actor(self, state_dict: dict[str, torch.Tensor]) -> None:
    """Load pretrained motion encoder, obs/goal normalizers, and shared decoder."""
    filtered = {
      k: v
      for k, v in state_dict.items()
      if not k.startswith("encoders.velocity.")
      and not k.startswith("goal_normalizers.velocity.")
    }
    missing, unexpected = self.load_state_dict(filtered, strict=False)
    expected_missing = {
      k
      for k in missing
      if k.startswith("vel_encoder.")
      or k.startswith("goal_normalizers.velocity.")
      or k == "cmd_scale"
    }
    other_missing = set(missing) - expected_missing
    if other_missing or unexpected:
      raise RuntimeError(
        f"Unexpected state_dict mismatch: missing={other_missing}, unexpected={unexpected}"
      )

  def freeze_motion_and_decoder(self) -> None:
    """Stop-gradient on shared decoder & motion encoder weights (Appendix B)."""
    for mod in (
      self.obs_normalizer,
      self.goal_normalizers["motion"],
      self.encoders["motion"],
      self.decoder,
    ):
      mod.eval()
      mod.requires_grad_(False)
    self.vel_encoder.train()
    self.vel_encoder.requires_grad_(True)

  def set_slot_mix(self, slot_mix: dict[str, float]) -> None:
    unknown = set(slot_mix) - set(self._task_names)
    if unknown:
      raise ValueError(f"slot_mix has unknown tasks {sorted(unknown)}")
    fractions = [slot_mix.get(name, 0.0) for name in self._task_names]
    total = sum(fractions)
    if abs(total - 1.0) > 1e-6:
      raise ValueError(f"slot_mix must sum to 1.0; got {total}")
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
        cmd_n = obs_td["goal_velocity"][lo:hi] / self.cmd_scale
        vel_in = torch.cat([cmd_n, history_flat[lo:hi]], dim=-1)
        z_parts.append(torch.tanh(self.vel_encoder(vel_in)))
      else:
        raise ValueError(f"Unsupported task {name}")

    self._aux_loss = self._compute_aux_loss(obs_td, history_flat, slots)
    z = torch.cat(z_parts, dim=0)
    return self.decoder(torch.cat([z, history_flat], dim=-1))

  def _compute_aux_loss(
    self,
    obs_td: TensorDict,
    history_flat: torch.Tensor,
    slots: list[tuple[int, int]],
  ) -> torch.Tensor:
    """0.1 MSE latent alignment toward frozen motion encoder ONLY on reference-cmd rollouts."""
    out = torch.zeros(obs_td.shape[0], device=obs_td.device)
    if (
      not self.training
      or self.latent_bc_weight == 0.0
      or "goal_motion" not in obs_td.keys()
    ):
      return out

    is_ref = obs_td.get("is_ref_cmd", None)
    for name, (lo, hi) in zip(self._task_names, slots, strict=True):
      if name != "velocity" or lo == hi:
        continue
      with torch.no_grad():
        motion_g = self.goal_normalizers["motion"](obs_td["goal_motion"][lo:hi])
        z_motion = torch.tanh(self.encoders["motion"](motion_g))
      cmd_d = (obs_td["goal_velocity"][lo:hi] / self.cmd_scale).detach()
      vel_in_d = torch.cat([cmd_d, history_flat[lo:hi].detach()], dim=-1)
      z_vel = torch.tanh(self.vel_encoder(vel_in_d))
      mse = ((z_vel - z_motion) ** 2).mean(dim=-1)
      if is_ref is not None:
        mse = mse * is_ref[lo:hi].float()
      out[lo:hi] = self.latent_bc_weight * mse
    return out

  def auxiliary_loss(self) -> torch.Tensor:
    return self._aux_loss

  def auxiliary_stats(self) -> dict[str, torch.Tensor]:
    if self._aux_loss.numel() == 0:
      return {}
    return {"bc_loss": self._aux_loss.mean().detach()}


def velocity_tracking_reward(
  aux_state: torch.Tensor,
  rep_state: torch.Tensor,
  joint_state: torch.Tensor,
  action: torch.Tensor,
  last_action: torch.Tensor,
  vel_cmd: torch.Tensor,
  soft_joint_pos_limits: torch.Tensor,
  num_bodies: int,
  torso_body_index: int,
  dt: float,
) -> torch.Tensor:
  """Differentiable velocity-tracking reward matching Table A.6 (page 16)."""
  _, body_rot_mat, body_lin_vel, body_ang_vel = world_frame_bodies(
    aux_state, rep_state, num_bodies
  )
  q_yaw = yaw_quat(aux_state[..., 3:7])

  # 1. Planar root velocity in heading frame: weight 2.0, std 0.5
  v_heading = quat_apply_inverse(q_yaw, body_lin_vel[..., 0, :])
  lin_err_sq = torch.sum((v_heading[..., :2] - vel_cmd[..., :2]) ** 2, dim=-1)
  rew_lin = 2.0 * torch.exp(-lin_err_sq / (0.5**2))

  # 2. World yaw rate: exp(-(wz - wz_cmd)^2 / 0.5), weight 2.0
  wz = body_ang_vel[..., 0, 2]
  yaw_err_sq = (wz - vel_cmd[..., 2]) ** 2
  rew_yaw = 2.0 * torch.exp(-yaw_err_sq / 0.5)

  # 3. Regularization: action smoothness (-0.3) & joint limit (-2.0)
  action_rate = torch.sum((action - last_action) ** 2, dim=-1)
  joint_pos, _ = joint_state.chunk(2, dim=-1)
  lo, hi = soft_joint_pos_limits.unbind(-1)
  joint_limit = ((lo - joint_pos).clamp(min=0) + (joint_pos - hi).clamp(min=0)).sum(-1)

  # 4. Torso sideways lean sin^2(phi_torso) in heading frame (-4.0)
  torso_z_w = body_rot_mat[..., torso_body_index, :, 2]
  torso_z_h = quat_apply_inverse(q_yaw, torso_z_w)
  torso_sideways_lean = torso_z_h[..., 1] ** 2

  # 5. Torso roll and pitch rate in heading frame (-0.05)
  torso_w_h = quat_apply_inverse(q_yaw, body_ang_vel[..., torso_body_index, :])
  torso_rp_rate = torso_w_h[..., 0] ** 2 + torso_w_h[..., 1] ** 2

  total = (
    rew_lin
    + rew_yaw
    - 0.3 * action_rate
    - 2.0 * joint_limit
    - 4.0 * torso_sideways_lean
    - 0.05 * torso_rp_rate
  )
  return dt * total


def velocity_fall_term_prob(
  aux_state: torch.Tensor, termination_softness: float = 0.05
) -> torch.Tensor:
  """Differentiable soft fall termination matching Table A.6: h_root < 0.35 or 1 + u_z > 0.7."""
  h_root = aux_state[..., 2]
  root_quat = aux_state[..., 3:7]
  one_plus_uz = 2.0 * (root_quat[..., 1:3] ** 2).sum(-1)
  height_ratio = (0.70 - h_root) / 0.35
  tilt_ratio = one_plus_uz / 0.70
  fall_norm = torch.maximum(height_ratio, tilt_ratio)
  return torch.sigmoid((fall_norm - 1.0) / termination_softness)


class RLVelocityWorldModelEnv:
  """Differentiable World Model environment for RL velocity-encoder optimization."""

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

    # Max positive step reward from Table A.6: dt * (2.0 + 2.0)
    self.max_step_reward = representation.dt * 4.0

    motion_cmd = env.unwrapped.command_manager.get_term("motion")
    self.motion = motion_cmd.motion
    body_names = list(motion_cmd.cfg.body_names)
    self._torso_index = body_names.index("torso_link")
    self.ref_vel_table = build_ref_velocity_table(self.motion, window_frames=25)

  def reset(self, batch: TensorDict) -> TensorDict:
    full_states = batch["state"]
    self.aux_state = self.representation.extract_aux_state(full_states).detach()
    self.rep_state = self.representation.represent(full_states).detach()
    self.joint_state = self.representation.joint_state(self.rep_state)
    self.last_actions = batch["prev_action"].detach()
    self.sim_ctx = batch["sim_ctx"]
    self.motion_times = batch["motion_time"]
    self.held_cmd = batch["vel_cmd"].detach()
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
    term_prob = velocity_fall_term_prob(self.aux_state, self._termination_softness)
    rewards = velocity_tracking_reward(
      aux_state=self.aux_state,
      rep_state=self.rep_state,
      joint_state=self.joint_state,
      action=actions,
      last_action=self.last_actions,
      vel_cmd=self.curr_vel_cmd,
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
    ref_cmd = self.ref_vel_table[self.motion_times]
    self.curr_vel_cmd = torch.where(
      self.is_ref_cmd.unsqueeze(-1), ref_cmd, self.held_cmd
    )
    self._actor_motion_goal = actor_motion_goal

  def get_observations(self) -> TensorDict:
    history = self._latest_sensor.unsqueeze(1)
    if self.history_length > 1:
      history = torch.cat([self._past_sensors, history], dim=1)
    critic = torch.cat([self.rep_state, self.curr_vel_cmd, self.sim_ctx], dim=-1)
    obs_td = build_actor_obs_td(
      {"motion": self._actor_motion_goal, "velocity": self.curr_vel_cmd},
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


class RLVelocityPolicyLearner(ActorCriticPolicyLearner):
  """Actor-Critic BPTT learner updating ONLY vel_encoder (decoder stop-grad) + vel_critic."""

  def __init__(
    self,
    policy: RLVelocityMultiEncoderAE,
    critic: nn.Module,
    wm_env: RLVelocityWorldModelEnv,
    cfg: ActorCriticPolicyLearnerCfg,
    device: str = "cuda:0",
  ):
    self.actor = policy
    self.wm_env = wm_env
    self.cfg = cfg
    self.actor.freeze_motion_and_decoder()

    # Optimize ONLY vel_encoder parameters; shared decoder & motion encoder stay frozen!
    self.actor_params = list(self.actor.vel_encoder.parameters())
    self.actor_optimizers = build_optimizers(
      [self.actor.vel_encoder], self.cfg.lr, betas=(0.9, self.cfg.beta2), device=device
    )
    self._rollout_actor = (
      torch.compile(self.actor) if torch.device(device).type == "cuda" else self.actor
    )

    self.critic = critic
    self.critic_optimizers = build_optimizers([critic], self.cfg.lr, device=device)
    self._v_max = self.wm_env.max_step_reward / (1 - self.cfg.gamma)

    from supermimic.learners.learner_utils import CapturedUpdate

    self._captured_update = CapturedUpdate(self._update_from, self._graph_state)

  def update(self, starts) -> dict[str, torch.Tensor]:
    self.actor.train()
    self.actor.freeze_motion_and_decoder()
    for module in (self.wm_env.dynamics, self.wm_env.representation):
      module.eval()
      module.requires_grad_(False)
    return self._captured_update(torch.stack(list(starts)))

  def _graph_state(self) -> list[torch.Tensor]:
    wm = self.wm_env
    modules = [self.actor, wm.dynamics, wm.representation, self.critic]
    return graph_state(modules, [*self.actor_optimizers, *self.critic_optimizers])
