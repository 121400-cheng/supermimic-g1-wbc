"""Core Differentiable World-Model WBC Primitives & Unified Dual-Buffer Learner.

Resolves the structural gradient-explosion, encoder-starvation, `torch.compile`
side-effect, `yaw_quat` singularity, and duplicate-decoder-optimizer bugs across
multi-task SuperMimic extensions:

1. Singularity-Free Kinematics & Bounded Far-Field Penalties:
   - `safe_yaw_quat`: Adds `eps^2` inside `w^2 + z^2` before normalization so 90-deg
     pitch/roll inversions never trigger `(w^2 + z^2)^{-3/2} -> NaN` Jacobians.
   - `charbonnier_penalty`: Smooth-L1 / Charbonnier `sqrt(x^2 + eps^2) - eps` with
     strictly bounded `[-1, +1]` first derivatives even on OOD imagination rollouts.
   - `clamp_norm_obs`: Clamps normalized observations to `[-10, +10]` so frozen
     normalizers never inject >10-sigma activations on extreme squat/arm postures.

2. Temporal BPTT Jacobian Decay (`bptt_decay = 0.92`):
   - `scale_grad(x, alpha)` applies Straight-Through Estimator gradient damping
     `alpha * x + (1 - alpha) * x.detach()` on recurrent state & action-history
     transitions, bounding 32-step Jacobian product growth by `0.92^32 ≈ 0.069`
     while preserving exact forward physics and crisp near-horizon gradients.

3. `UnifiedDualBufferLearner` (Single Shared-Decoder Optimizer + Independent Clipping):
   - Instantiates EXACTLY ONE `Adam + Muon` optimizer pair on `shared_decoder`,
     eliminating the competing-momentum tug-of-war and 2x VRAM overhead of running
     two separate learners over the same decoder.
   - Computes pure functional `(actions, step_aux_loss)` tuples with zero Python
     attribute side-effects inside `torch.compile`, and weights `step_aux_loss` by
     `gamma^t * survival.detach() * dt` (fixing the 50x missing-`dt` inflation and
     masking out post-fall corpse states).
   - Clips `motion_encoder`, `task_encoder`, and `shared_decoder` INDEPENDENTLY so
     decoder contact-gradient spikes never starve the `tanh`-bounded encoders, plus
     CUDA-Graph-safe in-place `nan_to_num_` sanitization.
   - Uses `SmoothTwinCritic` (`LayerNorm` + twin `min(V1, V2)`) to suppress value
     overestimation cliffs at the H=32 bootstrap boundary.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
import torch.nn as nn

if TYPE_CHECKING:
  from tensordict import TensorDict


def scale_grad(x: torch.Tensor, alpha: float) -> torch.Tensor:
  """Straight-Through Estimator scaling backward gradients by `alpha` without altering forward values."""
  if alpha >= 1.0:
    return x
  if alpha <= 0.0:
    return x.detach()
  return alpha * x + (1.0 - alpha) * x.detach()


def safe_yaw_quat(quat: torch.Tensor, eps: float = 0.05) -> torch.Tensor:
  """Singularity-free yaw quaternion `[w, 0, 0, z] / sqrt(w^2 + z^2 + eps^2)`.

  Near 90-deg pitch/roll flips (`w -> 0, z -> 0`), standard `yaw_quat` has Jacobian
  `d/dz (z / sqrt(w^2 + z^2)) = 1/|w| -> 1e7+` (gimbal-lock gradient explosion!).
  Smooth Tikhonov damping `eps=0.05` caps worst-case gimbal Jacobian <= 20 while
  perturbing upright quaternions (`w^2+z^2 ≈ 1`) by < 0.12%.
  """
  w = quat[..., 0]
  z = quat[..., 3]
  norm_sq = w * w + z * z
  w_reg = w + eps * torch.exp(-norm_sq / (eps * eps))
  inv_norm = torch.rsqrt(w_reg * w_reg + z * z + eps * eps)
  zeros = torch.zeros_like(w)
  return torch.stack([w_reg * inv_norm, zeros, zeros, z * inv_norm], dim=-1)


def charbonnier_penalty(err: torch.Tensor, delta: float = 0.10) -> torch.Tensor:
  """Bounded-gradient Smooth-L1 / Charbonnier loss: quadratic near 0, linear slope 1 far away."""
  return delta * (torch.sqrt((err / delta) ** 2 + 1.0) - 1.0)


def clamp_norm_obs(obs_n: torch.Tensor, limit: float = 10.0) -> torch.Tensor:
  """Sanitize NaN/Inf and prevent frozen empirical normalizers from emitting extreme OOD activations."""
  return torch.nan_to_num(obs_n, nan=0.0, posinf=limit, neginf=-limit).clamp(-limit, limit)


def sanitize_and_clip_grads_(
  params: list[torch.Tensor],
  max_norm: float = 1.0,
  clip_value: float = 0.10,
) -> tuple[torch.Tensor, torch.Tensor]:
  """Capture-safe NaN/Inf sanitization + independent L2 norm & elementwise clipping.

  Returns `(raw_pre_clip_norm, post_clip_norm)` as device scalar tensors (zero host sync).
  """
  grads = [p.grad for p in params if p.grad is not None]
  if not grads:
    z = torch.zeros((), device=params[0].device if params else "cpu")
    return z, z
  for g in grads:
    torch.nan_to_num_(g, nan=0.0, posinf=0.0, neginf=0.0)

  raw_norm = torch.nn.utils.clip_grad_norm_(params, max_norm=max_norm)
  if clip_value > 0.0:
    torch.nn.utils.clip_grad_value_(params, clip_value=clip_value)

  post_norms = torch.stack([torch.linalg.vector_norm(p.grad.detach()) for p in params if p.grad is not None])
  post_norm = torch.linalg.vector_norm(post_norms)
  return raw_norm.detach(), post_norm.detach()


class SmoothTwinCritic(nn.Module):
  """LayerNorm-stabilized Twin Value Network returning `min(V1, V2)` at bootstrap."""

  def __init__(self, input_dim: int, hidden_dims: tuple[int, ...] = (256, 128)):
    super().__init__()
    self.v1 = self._make_net(input_dim, hidden_dims)
    self.v2 = self._make_net(input_dim, hidden_dims)

  @staticmethod
  def _make_net(in_dim: int, hidden_dims: tuple[int, ...]) -> nn.Sequential:
    layers: list[nn.Module] = []
    d = in_dim
    for h in hidden_dims:
      layers.extend([nn.Linear(d, h), nn.LayerNorm(h), nn.SiLU()])
      d = h
    layers.append(nn.Linear(d, 1))
    return nn.Sequential(*layers)

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    x_safe = x.clamp(-15.0, 15.0)
    return torch.minimum(self.v1(x_safe), self.v2(x_safe))

  def both(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    x_safe = x.clamp(-15.0, 15.0)
    return self.v1(x_safe), self.v2(x_safe)


@dataclass
class UnifiedCoTrainCfg:
  enc_lr: float = 1.8e-4
  dec_lr: float = 4.0e-5
  critic_lr: float = 2.0e-4
  horizon: int = 32
  gamma: float = 0.99
  lam: float = 0.95
  beta2: float = 0.95
  bptt_decay: float = 0.92
  enc_max_norm: float = 1.0
  dec_max_norm: float = 1.0
  grad_clip_value: float = 0.10
  motion_loss_weight: float = 0.50
  task_loss_weight: float = 0.50


class PureMotionRolloutFn(nn.Module):
  """Pure functional motion forward `(obs_td) -> (actions, zero_aux)` with clamped normalizers."""

  def __init__(self, base_actor: nn.Module):
    super().__init__()
    self.base = base_actor

  def forward(self, obs_td: TensorDict) -> tuple[torch.Tensor, torch.Tensor]:
    b = self.base
    hist_n = clamp_norm_obs(b.obs_normalizer(obs_td["history"]))
    hist_flat = hist_n.flatten(start_dim=1)
    goal_n = clamp_norm_obs(b.goal_normalizers["motion"](obs_td["goal_motion"]))
    z = torch.tanh(b.encoders["motion"](goal_n))
    act = b.decoder(torch.cat([z, hist_flat], dim=-1))
    return act, torch.zeros(obs_td.shape[0], device=act.device, dtype=torch.float32)


class UnifiedDualBufferLearner:
  """Joint Single-Backward Dual-Buffer BPTT Learner with independent module grad clipping.

  Fixes:
  1. Single `shared_decoder` optimizer (no competing Adam/Muon momentum tug-of-war).
  2. Independent `clip_grad_norm_` on `motion_encoder`, `task_encoder`, and `decoder`
     (decoder spikes never starve encoder updates).
  3. Pure functional `(actions, step_aux)` weighted by `gamma^t * survival.detach() * dt`
     (no `torch.compile` attribute side-effects, exact `dt` scaling, zero corpse penalty).
  4. Smooth LayerNorm Twin-Critic (`min(V1, V2)`) suppressing terminal value cliffs.
  """

  def __init__(
    self,
    base_actor: nn.Module,
    motion_rollout_fn: nn.Module,
    task_rollout_fn: nn.Module,
    motion_encoder: nn.Module,
    task_encoder: nn.Module,
    shared_decoder: nn.Module,
    critic_motion: SmoothTwinCritic,
    critic_task: SmoothTwinCritic,
    motion_wm_env,
    task_wm_env,
    cfg: UnifiedCoTrainCfg,
    device: str = "cuda:0",
  ):
    from supermimic.learners.learner_utils import CapturedUpdate, build_optimizers

    self.base_actor = base_actor
    self.motion_fn = motion_rollout_fn
    self.task_fn = task_rollout_fn
    self.motion_encoder = motion_encoder
    self.task_encoder = task_encoder
    self.shared_decoder = shared_decoder
    self.critic_motion = critic_motion
    self.critic_task = critic_task
    self.motion_wm_env = motion_wm_env
    self.task_wm_env = task_wm_env
    self.cfg = cfg
    self.device = device

    self.mot_enc_params = list(motion_encoder.parameters())
    self.task_enc_params = list(task_encoder.parameters())
    self.dec_params = list(shared_decoder.parameters())

    betas = (0.9, cfg.beta2)
    self.mot_enc_opts = build_optimizers([motion_encoder], cfg.enc_lr, betas=betas, device=device)
    self.task_enc_opts = build_optimizers([task_encoder], cfg.enc_lr, betas=betas, device=device)
    # EXACTLY ONE optimizer set for the shared decoder!
    self.dec_opts = build_optimizers([shared_decoder], cfg.dec_lr, betas=betas, device=device)
    self.actor_optimizers = [*self.mot_enc_opts, *self.task_enc_opts, *self.dec_opts]

    self.critic_m_opts = build_optimizers([critic_motion], cfg.critic_lr, device=device)
    self.critic_t_opts = build_optimizers([critic_task], cfg.critic_lr, device=device)

    is_cuda = torch.device(device).type == "cuda"
    self._compiled_motion_fn = torch.compile(self.motion_fn) if is_cuda else self.motion_fn
    self._compiled_task_fn = torch.compile(self.task_fn) if is_cuda else self.task_fn

    self._vmax_m = self.motion_wm_env.max_step_reward / (1.0 - cfg.gamma)
    self._vmax_t = self.task_wm_env.max_step_reward / (1.0 - cfg.gamma)
    self._captured_update = CapturedUpdate(self._update_joint, self._graph_state)

  def _rollout_branch(
    self,
    wm_env,
    compiled_fn,
    critic: SmoothTwinCritic,
    v_max: float,
    start: TensorDict,
  ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[TensorDict], TensorDict]:
    from tensordict import TensorDict

    cfg = self.cfg
    dev = self.device
    dt = wm_env.representation.dt
    obs = wm_env.reset(start)
    B = obs["history"].shape[0]
    ret = torch.zeros(B, device=dev)
    aux_total = torch.zeros(B, device=dev)
    survival = torch.ones(B, device=dev)
    rollout: list[TensorDict] = []

    for t in range(cfg.horizon):
      with torch.autocast("cuda", torch.bfloat16, enabled=obs.is_cuda):
        actions_bf16, step_aux_bf16 = compiled_fn(obs)
      actions = actions_bf16.float()
      step_aux = step_aux_bf16.float()

      next_obs, reward, term_prob = wm_env.step(actions)
      # Apply single-stage temporal BPTT Jacobian decay on world-model recurrent state!
      if cfg.bptt_decay < 1.0:
        wm_env.rep_state = scale_grad(wm_env.rep_state, cfg.bptt_decay)
        wm_env.aux_state = scale_grad(wm_env.aux_state, cfg.bptt_decay)

      disc = cfg.gamma**t
      ret = ret + disc * survival * reward
      # Multiply auxiliary loss by `dt` AND detached `survival` (zero corpse penalty!)
      aux_total = aux_total + disc * survival.detach() * dt * step_aux

      step_td = {"critic": obs["critic"], "reward": reward, "done": term_prob}
      rollout.append(TensorDict(step_td, batch_size=reward.shape).detach())
      survival = survival * (1.0 - term_prob)
      obs = next_obs

    critic.requires_grad_(False)
    v_boot = critic(obs["critic"]).clamp(max=v_max).squeeze(-1)
    ret = ret + (cfg.gamma**cfg.horizon) * v_boot * survival
    branch_loss = (-ret + aux_total).mean()
    return branch_loss, ret.mean().detach(), aux_total.mean().detach(), rollout, obs

  @staticmethod
  def _fit_twin_critic(
    critic: SmoothTwinCritic,
    opts: Sequence[torch.optim.Optimizer],
    rollout: list[TensorDict],
    last_obs: TensorDict,
    gamma: float,
    lam: float,
    v_max: float,
  ) -> torch.Tensor:
    from supermimic.learners.policy_learner import gae_returns

    steps = torch.stack(rollout)
    with torch.no_grad():
      values = critic(steps["critic"])
      last_value = critic(last_obs["critic"])
    returns = gae_returns(
      values,
      last_value,
      steps["reward"].unsqueeze(-1),
      steps["done"].unsqueeze(-1),
      gamma,
      lam,
    ).clamp(min=-v_max, max=v_max)

    obs_flat = steps["critic"].flatten(0, 1).detach()
    ret_flat = returns.flatten(0, 1).detach()
    n_aligned = (len(ret_flat) // 4) * 4
    perm = torch.randperm(n_aligned, device=ret_flat.device)

    critic.requires_grad_(True)
    c_params = list(critic.parameters())
    losses = []
    for _ in range(4):
      for idx in perm.view(4, -1):
        for opt in opts:
          opt.zero_grad(set_to_none=True)
        v1, v2 = critic.both(obs_flat[idx])
        # Huber loss on Twin Critics prevents outlier returns from creating value cliffs
        c_loss = (
          nn.functional.smooth_l1_loss(v1, ret_flat[idx], beta=2.0)
          + nn.functional.smooth_l1_loss(v2, ret_flat[idx], beta=2.0)
        )
        c_loss.backward()
        sanitize_and_clip_grads_(c_params, max_norm=1.0, clip_value=0.25)
        for opt in opts:
          opt.step()
        losses.append(c_loss.detach())
    return torch.stack(losses).mean()

  def _update_joint(self, packed_starts: TensorDict) -> dict[str, torch.Tensor]:
    from tensordict import TensorDict

    cfg = self.cfg
    dt = self.motion_wm_env.representation.dt
    m_start = TensorDict(
      {k[2:]: v for k, v in packed_starts.items() if k.startswith("m_")},
      batch_size=packed_starts.batch_size,
      device=self.device,
    )
    t_start = TensorDict(
      {k[2:]: v for k, v in packed_starts.items() if k.startswith("t_")},
      batch_size=packed_starts.batch_size,
      device=self.device,
    )

    loss_m, ret_m, _, roll_m, last_m = self._rollout_branch(
      self.motion_wm_env, self._compiled_motion_fn, self.critic_motion, self._vmax_m, m_start
    )
    loss_t, ret_t, aux_t, roll_t, last_t = self._rollout_branch(
      self.task_wm_env, self._compiled_task_fn, self.critic_task, self._vmax_t, t_start
    )

    joint_loss = cfg.motion_loss_weight * loss_m + cfg.task_loss_weight * loss_t
    for opt in self.actor_optimizers:
      opt.zero_grad(set_to_none=True)
    joint_loss.backward()

    # Independent per-module sanitization & gradient clipping!
    m_enc_raw, m_enc_post = sanitize_and_clip_grads_(
      self.mot_enc_params, cfg.enc_max_norm, cfg.grad_clip_value
    )
    t_enc_raw, t_enc_post = sanitize_and_clip_grads_(
      self.task_enc_params, cfg.enc_max_norm, cfg.grad_clip_value
    )
    dec_raw, dec_post = sanitize_and_clip_grads_(
      self.dec_params, cfg.dec_max_norm, cfg.grad_clip_value
    )

    for opt in self.actor_optimizers:
      opt.step()

    vf_m = self._fit_twin_critic(
      self.critic_motion, self.critic_m_opts, roll_m, last_m, cfg.gamma, cfg.lam, self._vmax_m
    )
    vf_t = self._fit_twin_critic(
      self.critic_task, self.critic_t_opts, roll_t, last_t, cfg.gamma, cfg.lam, self._vmax_t
    )

    scale = cfg.horizon * dt
    return {
      "Policy/motion_reward": ret_m / scale,
      "Policy/task_reward": ret_t / scale,
      "Policy/task_aux": aux_t / scale,
      "Grad/dec_raw_norm": dec_raw,
      "Grad/dec_post_norm": dec_post,
      "Grad/task_enc_raw_norm": t_enc_raw,
      "Grad/task_enc_post_norm": t_enc_post,
      "Grad/mot_enc_raw_norm": m_enc_raw,
      "Critic/vf_motion": vf_m,
      "Critic/vf_task": vf_t,
    }

  def update(self, motion_start: TensorDict, task_start: TensorDict) -> dict[str, torch.Tensor]:
    from tensordict import TensorDict

    self.base_actor.train()
    self.motion_encoder.train()
    self.task_encoder.train()
    self.shared_decoder.train()
    self.motion_encoder.requires_grad_(True)
    self.task_encoder.requires_grad_(True)
    self.shared_decoder.requires_grad_(True)

    for mod in (self.base_actor.obs_normalizer, self.base_actor.goal_normalizers["motion"]):
      mod.eval()
      mod.requires_grad_(False)
    for wenv in (self.motion_wm_env, self.task_wm_env):
      for mod in (wenv.dynamics, wenv.representation):
        mod.eval()
        mod.requires_grad_(False)

    flat_dict = {f"m_{k}": v for k, v in motion_start.items()}
    flat_dict.update({f"t_{k}": v for k, v in task_start.items()})
    packed = TensorDict(flat_dict, batch_size=motion_start.batch_size, device=self.device)
    return self._captured_update(packed)

  def _graph_state(self) -> list[torch.Tensor]:
    from supermimic.learners.learner_utils import graph_state

    modules = [
      self.base_actor,
      self.motion_wm_env.dynamics,
      self.motion_wm_env.representation,
      self.critic_motion,
      self.critic_task,
    ]
    opts = [*self.actor_optimizers, *self.critic_m_opts, *self.critic_t_opts]
    return graph_state(modules, opts)
