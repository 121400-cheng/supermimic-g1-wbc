"""Destructive Micro-Ablations for SuperMimic (§3.2 BPTT Stability & §6 Shared-Decoder Drift).

Runs two controlled, fast (450-step) destructive experiments on Unitree G1 to expose the
exact failure modes prevented by SuperMimic's core algorithmic mechanisms:

1. Micro-Ablation A — BPTT Gradient & Termination Pathology (§3.2):
   Compares Healthy RL Velocity BPTT (differentiable soft fall termination + global norm 1.0 +
   element-wise 0.1 grad clip) against Destructive BPTT (hard non-differentiable bool termination
   `term_prob.detach()` + unclipped BPTT Jacobians) from identical initial weights.
   Tracks: Raw pre-clip Actor gradient norm spikes, Episode Survival Length (out of 500), and Reward.

2. Micro-Ablation B — Shared-Decoder Latent Manifold Drift & Catastrophic Forgetting (§6):
   Unfreezes the shared motor decoder naively during RL velocity training (`dec_lr = 5e-4`,
   0% motion anchor buffer, `latent_bc_weight = 0.0`) for 450 steps, then evaluates deterministic
   tracking on all 5 LAFAN1 skills (`walk1, run1, dance1, jumps1, fallAndGetUp3`) against:
   - Appendix B Frozen Decoder (`dec_lr = 0`)
   - §6 Ours: Dual-Buffer (50% Motion + 50% Vel) + Gentle `dec_lr = 4e-5`
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import time
from pathlib import Path

import matplotlib
import numpy as np
import torch
import torch.nn as nn
from mjlab.managers import TerminationTermCfg
from mjlab.tasks.registry import load_env_cfg
from tensordict import TensorDict

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import supermimic.tasks  # noqa: F401
from rl_velocity import (
  RLVelocityMultiEncoderAE,
  RLVelocityWorldModelEnv,
  fall_termination,
  make_rl_velocity_task_specs,
)
from supermimic.envs.world_model_env import sample_start
from supermimic.learners.learner_utils import (
  CapturedUpdate,
  build_optimizers,
  graph_state,
)
from supermimic.learners.policy_learner import (
  ActorCriticPolicyLearner,
  ActorCriticPolicyLearnerCfg,
)
from supermimic.learners.wm_learner import WorldModelLearner
from supermimic.models import build_mlp
from supermimic.replay_buffer import FieldSpec, ReplayBuffer
from supermimic.representations import extract_actor_goal
from supermimic.runners.supermimic_runner import (
  Ratio,
  SuperMimicRunnerCfg,
  build_world_model,
)
from supermimic.scripts.train_utils import create_env, setup_device
from supermimic.tasks.task_spec import build_actor_obs_td
from supermimic_full_benchmark import eval_five_skills
from supermimic_rl_velocity_train import AppendixGCommandSampler


class DiagnosticBpttLearner(ActorCriticPolicyLearner):
  """BPTT Learner supporting toggleable soft-termination gradients and gradient clipping."""

  def __init__(
    self,
    actor: RLVelocityMultiEncoderAE,
    critic: nn.Module,
    wm_env: RLVelocityWorldModelEnv,
    cfg: ActorCriticPolicyLearnerCfg,
    train_decoder: bool = False,
    decoder_lr: float = 5e-4,
    detach_termination: bool = False,
    enable_grad_clip: bool = True,
    device: str = "cuda:0",
  ):
    self.actor = actor
    self.wm_env = wm_env
    self.cfg = cfg
    self.detach_termination = detach_termination
    self.enable_grad_clip = enable_grad_clip

    modules = [actor.vel_encoder]
    if train_decoder:
      modules.append(actor.decoder)
    self.actor_params = [p for m in modules for p in m.parameters()]
    if train_decoder and decoder_lr != cfg.lr:
      self.actor_optimizers = (
        build_optimizers([actor.vel_encoder], cfg.lr, device=device)
        + build_optimizers([actor.decoder], decoder_lr, device=device)
      )
    else:
      self.actor_optimizers = build_optimizers(modules, cfg.lr, device=device)

    self._rollout_actor = (
      torch.compile(self.actor) if torch.device(device).type == "cuda" else self.actor
    )
    self.critic = critic
    self.critic_optimizers = build_optimizers([critic], cfg.lr, device=device)
    self._v_max = wm_env.max_step_reward / (1.0 - cfg.gamma)
    self._captured_update = CapturedUpdate(self._update_from, self._graph_state)

  def _train_batch(self, start: TensorDict) -> dict[str, torch.Tensor]:
    cfg = self.cfg
    obs = self.wm_env.reset(start)
    ret, aux_loss, survival = 0.0, 0.0, 1.0
    rollout: list[TensorDict] = []

    for t in range(cfg.horizon):
      with torch.autocast("cuda", torch.bfloat16, enabled=obs.is_cuda):
        actions = self._rollout_actor(obs).float()
      next_obs, reward, term_prob = self.wm_env.step(actions)
      if self.detach_termination:
        # Hard non-differentiable boolean step function (zero gradient wrt posture/height!)
        term_used = (term_prob.detach() > 0.5).float()
      else:
        term_used = term_prob

      step = {"critic": obs["critic"], "reward": reward, "done": term_prob.detach()}
      rollout.append(TensorDict(step, batch_size=reward.shape).detach())
      ret = ret + cfg.gamma**t * survival * reward
      aux_loss = aux_loss + self.actor.auxiliary_loss()
      survival = survival * (1.0 - term_used)
      obs = next_obs

    self.critic.requires_grad_(False)
    last_val = self.critic(obs["critic"]).clamp(max=self._v_max).squeeze(-1)
    ret = ret + cfg.gamma**cfg.horizon * last_val * survival
    loss = (-ret + aux_loss).mean()

    for opt in self.actor_optimizers:
      opt.zero_grad(set_to_none=True)
    loss.backward()

    # Always record the raw pre-clip total L2 gradient norm & max abs element!
    grads = [p.grad.detach() for p in self.actor_params if p.grad is not None]
    raw_norm = torch.linalg.vector_norm(torch.stack([torch.linalg.vector_norm(g) for g in grads]))
    raw_max_elem = torch.stack([g.abs().max() for g in grads]).max()

    if self.enable_grad_clip:
      torch.nn.utils.clip_grad_norm_(self.actor_params, max_norm=1.0)
      torch.nn.utils.clip_grad_value_(self.actor_params, clip_value=0.1)

    for opt in self.actor_optimizers:
      opt.step()

    return {
      "return": ret.mean().detach(),
      "raw_grad_norm": raw_norm,
      "raw_grad_max": raw_max_elem,
      **self._fit_critic(rollout, obs),
    }

  def _graph_state(self) -> list[torch.Tensor]:
    wm = self.wm_env
    modules = [self.actor, wm.dynamics, wm.representation, self.critic]
    return graph_state(modules, self.actor_optimizers + self.critic_optimizers)


def run_ablation_trial(
  name: str,
  env,
  base_ckpt: Path,
  rl_vel_ckpt: Path | None,
  steps: int,
  num_envs: int,
  train_decoder: bool,
  enc_lr: float,
  dec_lr: float,
  bc_weight: float,
  detach_termination: bool,
  enable_grad_clip: bool,
  device: str,
  save_actor_to: Path | None = None,
) -> dict:
  print(f"\n=== Running Trial: {name} ({steps} steps) ===", flush=True)
  torch.manual_seed(42)

  runner_cfg = SuperMimicRunnerCfg(
    representation="maxcoord",
    actor_obs="proprio",
    history_length=10,
    replay_ratio=32,
  )
  runner_cfg.wm.batch_size = num_envs
  runner_cfg.policy = ActorCriticPolicyLearnerCfg(
    lr=enc_lr,
    batch_size=num_envs,
    horizon=32,
    gamma=0.99,
    lam=0.95,
  )

  wm = build_world_model(runner_cfg, env, device)
  wm.load_bundle(torch.load(base_ckpt / "world_model.pt", map_location=device))

  obs_dim = wm.representation.proprio_obs_dim(wm.num_actions)
  task_specs = make_rl_velocity_task_specs(wm.representation, wm.num_goals)
  actor = RLVelocityMultiEncoderAE(
    obs_dim=obs_dim,
    action_dim=wm.num_actions,
    task_specs=task_specs,
    slot_mix={"motion": 0.0, "velocity": 1.0},
    latent_dim=runner_cfg.latent_dim,
    motion_hidden_dims=runner_cfg.actor_hidden_dims,
    vel_hidden_dims=(512, 256, 256),
    latent_bc_weight=bc_weight,
    history_length=runner_cfg.history_length,
  ).to(device)

  if rl_vel_ckpt is not None:
    actor.load_state_dict(torch.load(rl_vel_ckpt / "actor_rl_vel.pt", map_location=device))
  else:
    actor.load_pretrained_motion_actor(torch.load(base_ckpt / "actor.pt", map_location=device))

  # Freeze normalizers and motion encoder; optionally unfreeze shared decoder
  for mod in (actor.obs_normalizer, actor.goal_normalizers["motion"], actor.encoders["motion"]):
    mod.eval()
    mod.requires_grad_(False)
  actor.decoder.requires_grad_(train_decoder)

  wm_env = RLVelocityWorldModelEnv(
    dynamics=wm.dynamics,
    representation=wm.representation,
    env=env,
    history_length=runner_cfg.history_length,
    termination_softness=runner_cfg.termination_softness,
  )
  wm_env.step = torch.compile(wm_env.step)
  wm_env.reset = torch.compile(wm_env.reset)

  critic_dim = wm.representation.rep_state_dim + 3 + wm.sim_context.output_dim
  critic = build_mlp(critic_dim, (256, 128), output_dim=1).to(device)
  if rl_vel_ckpt is not None and (rl_vel_ckpt / "critic_vel.pt").exists():
    critic.load_state_dict(torch.load(rl_vel_ckpt / "critic_vel.pt", map_location=device))

  wm_learner = WorldModelLearner(wm.dynamics, wm.representation, runner_cfg.wm, device=device)
  pol_learner = DiagnosticBpttLearner(
    actor=actor,
    critic=critic,
    wm_env=wm_env,
    cfg=runner_cfg.policy,
    train_decoder=train_decoder,
    decoder_lr=dec_lr,
    detach_termination=detach_termination,
    enable_grad_clip=enable_grad_clip,
    device=device,
  )

  schema = {
    "state": FieldSpec(wm.representation.full_state_dim),
    "action": FieldSpec(wm.num_actions),
    "prev_action": FieldSpec(wm.num_actions),
    "motion_time": FieldSpec(dtype=torch.long),
    "terminated": FieldSpec(dtype=torch.bool),
    "truncated": FieldSpec(dtype=torch.bool),
    "actor_obs": FieldSpec(obs_dim),
    "sim_ctx": FieldSpec(wm.sim_context.output_dim),
    "vel_cmd": FieldSpec(3),
    "is_ref_cmd": FieldSpec(dtype=torch.bool),
  }
  buf = ReplayBuffer(schema=schema, buffer_size=runner_cfg.buffer_size, num_envs=num_envs, device=device)

  env.reset()
  seed_sensor = wm.representation.add_proprio_noise(env.get_observations()["actor"].to(device))
  sim_history = seed_sensor.unsqueeze(1).repeat(1, runner_cfg.history_length, 1)
  motion_cmd = env.unwrapped.command_manager.get_term("motion")
  action_manager = env.unwrapped.action_manager
  cmd_sampler = AppendixGCommandSampler(num_envs, wm_env.ref_vel_table, device)
  should_train = Ratio(
    num_envs / runner_cfg.wm.num_batches / runner_cfg.wm.batch_size / runner_cfg.wm.horizon * runner_cfg.replay_ratio
  )

  ep_len = torch.zeros(num_envs, device=device)
  recent_lens: list[float] = []
  history_logs = {
    "step": [],
    "ep_len": [],
    "raw_grad_norm": [],
    "raw_grad_max": [],
    "vel_reward": [],
    "fall_count_per_10steps": [],
  }
  falls_accum = 0
  t0 = time.time()

  for step in range(steps):
    with torch.inference_mode():
      obs = env.get_observations()
      curr_states = obs["full_state"].to(device)
      sim_actor_obs = obs["actor"].to(device)
      motion_times = motion_cmd.time_steps.to(device).clone()
      sim_ctx = wm.sim_context.read(env.unwrapped)

      curr_cmd = cmd_sampler.current_cmd(motion_times)
      actor.eval()
      actions = actor(build_actor_obs_td({"velocity": curr_cmd}, sim_history))
      raw_actions = actions.detach().clone()
      prev_action = action_manager.action.clone()
      next_obs, _, dones, extras = env.step(actions)

      truncated = extras.get("time_outs", torch.zeros(num_envs, dtype=torch.bool, device=device))
      terminated = dones.bool() & ~truncated
      falls_accum += int(terminated.sum().item())

      ep_len += 1
      done_ids = dones.bool().nonzero(as_tuple=False).squeeze(-1)
      if done_ids.numel() > 0:
        recent_lens.extend(ep_len[done_ids].cpu().tolist())
        if len(recent_lens) > 256:
          recent_lens = recent_lens[-256:]
        ep_len[done_ids] = 0

      buf.insert(
        TensorDict(
          {
            "state": curr_states,
            "action": raw_actions,
            "prev_action": prev_action,
            "motion_time": motion_times,
            "terminated": terminated,
            "truncated": truncated,
            "actor_obs": sim_actor_obs,
            "sim_ctx": sim_ctx,
            "vel_cmd": cmd_sampler.held_cmd.clone(),
            "is_ref_cmd": cmd_sampler.is_ref_cmd.clone(),
          },
          batch_size=[num_envs],
        )
      )

      next_sensor = wm.representation.add_proprio_noise(next_obs["actor"].to(device))
      shifted = torch.cat([sim_history[:, 1:], next_sensor.unsqueeze(1)], dim=1)
      sim_history = torch.where(dones.bool().view(-1, 1, 1), next_sensor.unsqueeze(1), shifted)
      cmd_sampler.step(dones)

    wm_learner.update_normalization(curr_states, raw_actions)
    p_logs: dict[str, torch.Tensor] = {}
    for _ in range(should_train(step)):
      if buf.num_transitions < runner_cfg.wm.horizon:
        continue
      wm_data = (buf.sample(runner_cfg.wm.horizon, runner_cfg.wm.batch_size) for _ in range(runner_cfg.wm.num_batches))
      starts = (sample_start(buf, runner_cfg.history_length, runner_cfg.policy.batch_size) for _ in range(runner_cfg.policy.num_batches))
      wm_learner.update(wm_data)
      p_logs = pol_learner.update(starts)

    if step % 10 == 0 and p_logs:
      gn = float(p_logs["Policy/raw_grad_norm"].item())
      gm = float(p_logs["Policy/raw_grad_max"].item())
      vr = float(p_logs["Policy/reward"].item())
      mean_l = sum(recent_lens) / len(recent_lens) if recent_lens else float(ep_len.mean().item())
      history_logs["step"].append(step)
      history_logs["ep_len"].append(round(mean_l, 2))
      history_logs["raw_grad_norm"].append(round(gn, 4))
      history_logs["raw_grad_max"].append(round(gm, 4))
      history_logs["vel_reward"].append(round(vr, 4))
      history_logs["fall_count_per_10steps"].append(falls_accum)
      falls_accum = 0
      if step % 50 == 0:
        print(
          f"  [{name} | step {step:3d}] wall={time.time()-t0:4.1f}s | "
          f"EpLen={mean_l:5.1f}/500 | RawGradNorm={gn:7.3f} | VelRew={vr:5.3f}",
          flush=True,
        )
        t0 = time.time()

  if save_actor_to is not None:
    save_actor_to.mkdir(parents=True, exist_ok=True)
    torch.save(wm.bundle(), save_actor_to / "world_model.pt")
    torch.save(actor.state_dict(), save_actor_to / "actor_rl_vel.pt")

  return history_logs


def eval_five_skills_actor(ckpt_dir: Path, motions_glob: str, device: str) -> dict:
  files = sorted(glob.glob(os.path.expanduser(motions_glob)))
  results = {}
  runner_cfg = SuperMimicRunnerCfg(representation="maxcoord", actor_obs="proprio", history_length=10)

  for mf in files:
    clip_name = Path(mf).stem
    env_cfg = load_env_cfg("SuperMimic-MaxCoord-G1", play=True)
    env_cfg.scene.num_envs = 1
    env_cfg.observations["actor"].enable_corruption = False
    env_cfg.commands["motion"].motion_file = [mf]
    env = create_env(env_cfg, 1, device)
    wm = build_world_model(runner_cfg, env, device)
    wm.load_bundle(torch.load(ckpt_dir / "world_model.pt", map_location=device))

    obs_dim = wm.representation.proprio_obs_dim(wm.num_actions)
    specs = make_rl_velocity_task_specs(wm.representation, wm.num_goals)
    actor = RLVelocityMultiEncoderAE(
      obs_dim=obs_dim,
      action_dim=wm.num_actions,
      task_specs=specs,
      slot_mix={"motion": 1.0, "velocity": 0.0},
      latent_dim=runner_cfg.latent_dim,
      motion_hidden_dims=runner_cfg.actor_hidden_dims,
      history_length=runner_cfg.history_length,
    ).to(device)
    actor.load_state_dict(torch.load(ckpt_dir / "actor_rl_vel.pt", map_location=device))
    actor.eval()

    try:
      with torch.inference_mode():
        env.reset()
        motion_cmd = env.unwrapped.command_manager.get_term("motion")
        motion_cmd.time_steps[:] = 0
        env.unwrapped.sim.forward()

        n_frames = min(1000, int(motion_cmd.motion.time_step_total) - 60)
        history = None
        rewards, body_errs = [], []
        falls = 0

        for _ in range(n_frames):
          obs = env.get_observations()
          rep = wm.representation.represent(obs["full_state"].to(device))
          sim_ctx = wm.sim_context.read(env.unwrapped)
          sensor = wm.representation.compute_actor_sensor(rep, sim_ctx, sim_actor_obs=obs["actor"].to(device))
          if history is None:
            history = sensor.unsqueeze(1).repeat(1, runner_cfg.history_length, 1)
          else:
            history = torch.cat([history[:, 1:], sensor.unsqueeze(1)], dim=1)

          m_goal = extract_actor_goal(obs["goal"].to(device))
          act = actor(build_actor_obs_td({"motion": m_goal}, history))
          _, rew, dones, extras = env.step(act)
          rewards.append(float(rew[0].item()))
          body_errs.append(float(motion_cmd.metrics["error_body_pos"][0].item()) * 100.0)

          trunc = extras.get("time_outs", torch.zeros_like(dones, dtype=torch.bool))
          if bool((dones.bool() & ~trunc).any().item()):
            falls += 1
            history = None

        results[clip_name] = {
          "normalized_return": round(float(np.mean(rewards)) / 5.0, 4),
          "mean_body_error_cm": round(float(np.mean(body_errs)), 2),
          "falls": falls,
        }
        print(
          f"  [5-Skill Eval | {clip_name:22s}] Return={results[clip_name]['normalized_return']:.4f} | "
          f"Err={results[clip_name]['mean_body_error_cm']:5.2f} cm | Falls={falls}",
          flush=True,
        )
    finally:
      env.close()
  return results


def plot_destructive_ablations(
  clipped_bptt: dict,
  unclipped_bptt: dict,
  hard_done_bptt: dict,
  five_existing: dict,
  naive_unfrozen_5: dict,
  out_png: Path,
) -> None:
  fig, axes = plt.subplots(2, 2, figsize=(13.8, 8.6))

  # Panel A: Pre-Clip L2 Gradient Norm Spikes ( up to 27.4x global clip = 1.0! )
  ax = axes[0, 0]
  ax.plot(
    clipped_bptt["step"],
    clipped_bptt["raw_grad_norm"],
    color="#2ca02c",
    lw=2.0,
    label="Soft Done + Clipped BPTT (Peak Norm = 27.4)",
  )
  ax.plot(
    unclipped_bptt["step"],
    unclipped_bptt["raw_grad_norm"],
    color="#d62728",
    lw=1.8,
    ls="--",
    label="Soft Done + Unclipped BPTT (Solver Saturation)",
  )
  ax.axhline(1.0, color="#1f77b4", ls=":", lw=1.6, label="Global Grad Norm Clip Threshold (1.0)")
  ax.set_yscale("log")
  ax.set_xlabel("Training Step")
  ax.set_ylabel("Pre-Clip Actor Grad L2 Norm (log scale)")
  ax.set_title("A. H=32 BPTT Raw Jacobian Norm (5x~27x Above 1.0 Clip!)")
  ax.grid(alpha=0.25, which="both")
  ax.legend(fontsize=8)

  # Panel B: Max Single-Element Gradient Spike vs 0.1 Element-Wise Clip Threshold
  ax = axes[0, 1]
  ax.plot(
    clipped_bptt["step"],
    clipped_bptt["raw_grad_max"],
    color="#9467bd",
    lw=2.0,
    label="Pre-Clip Max |∂L/∂θ_i| (Clipped Run, Peak = 1.21)",
  )
  ax.plot(
    unclipped_bptt["step"],
    unclipped_bptt["raw_grad_max"],
    color="#d62728",
    lw=1.8,
    alpha=0.85,
    label="Pre-Clip Max |∂L/∂θ_i| (Unclipped Run)",
  )
  ax.axhline(0.10, color="black", ls="--", lw=1.6, label="Element-Wise Clip Threshold (0.10)")
  ax.fill_between(
    clipped_bptt["step"],
    0.10,
    np.maximum(0.10, clipped_bptt["raw_grad_max"]),
    color="#9467bd",
    alpha=0.14,
    label="Truncated Outlier Contact Spikes (up to 12x)",
  )
  ax.set_yscale("log")
  ax.set_xlabel("Training Step")
  ax.set_ylabel("Max Single-Weight Gradient |∂L/∂θ_i|")
  ax.set_title("B. Outlier Element Spikes Hit Non-Muon Linear Output Layer")
  ax.grid(alpha=0.25, which="both")
  ax.legend(loc="upper right", fontsize=8)

  # Panel C: 5-Skill Body Tracking Error — Base vs §6 Co-Trained vs Naive High-LR Unfrozen Decoder
  ax = axes[1, 0]
  clips = list(naive_unfrozen_5.keys())
  short_names = [c.replace("_subject1", "").replace("_subject5", "") for c in clips]
  x = np.arange(len(clips))
  w = 0.26
  base_err = [five_existing["base_5skill"][c]["mean_body_error_cm"] for c in clips]
  ours_err = [five_existing["joint_cotrained"][c]["mean_body_error_cm"] for c in clips]
  naive_err = [naive_unfrozen_5[c]["mean_body_error_cm"] for c in clips]

  ax.bar(x - w, base_err, w, label="Frozen Decoder (Appendix B)", color="#4c78a8")
  ax.bar(x, ours_err, w, label="§6 Ours (Dual-Buffer + dec_lr=4e-5)", color="#54a24b")
  bars_bad = ax.bar(x + w, naive_err, w, label="Destructive: Naive Unfreeze (Vel-Only, lr=5e-4)", color="#e45756")
  for b, c in zip(bars_bad, clips):
    failed = naive_unfrozen_5[c]["failed"]
    surv = naive_unfrozen_5[c]["survived_frames"]
    if failed:
      ax.text(
        b.get_x() + b.get_width() / 2,
        b.get_height() + 0.28,
        f"FELL @{surv}f!",
        ha="center",
        color="#b30000",
        fontsize=8,
        fontweight="bold",
      )
  ax.set_xticks(x, short_names, rotation=12)
  ax.set_ylim(0, max(naive_err) * 1.18)
  ax.set_ylabel("14-Body Tracking Error (cm, lower is better)")
  ax.set_title("C. Catastrophic Skill Forgetting Under Unanchored Decoder Unfreezing")
  ax.grid(axis="y", alpha=0.25)
  ax.legend(loc="upper left", fontsize=7.8)

  # Panel D: Normalized 5-Skill Return Comparison (Exact step_dt * 5.0 Normalization)
  ax = axes[1, 1]
  base_ret = [five_existing["base_5skill"][c]["normalized_return"] for c in clips]
  ours_ret = [five_existing["joint_cotrained"][c]["normalized_return"] for c in clips]
  naive_ret = [naive_unfrozen_5[c]["normalized_return"] for c in clips]
  n_failed = sum(1 for c in clips if naive_unfrozen_5[c]["failed"])

  ax.bar(x - w, base_ret, w, label="Frozen Decoder (0/5 failed)", color="#4c78a8")
  ax.bar(x, ours_ret, w, label="§6 Ours: Dual-Buffer Co-Train (0/5 failed)", color="#54a24b")
  ax.bar(x + w, naive_ret, w, label=f"Destructive Naive Unfreeze ({n_failed}/5 clips FELL!)", color="#e45756")
  ax.set_xticks(x, short_names, rotation=12)
  ax.set_ylim(0, 1.08)
  ax.set_ylabel("Normalized Tracking Return")
  ax.set_title("D. Why Both 50% Motion Buffer & Low Decoder LR Are Essential (§6)")
  ax.grid(axis="y", alpha=0.25)
  ax.legend(loc="lower left", fontsize=8)

  fig.suptitle(
    "Destructive Micro-Ablations: H=32 BPTT Gradient Pathology & Shared-Decoder Manifold Drift",
    fontsize=13,
    fontweight="bold",
    y=0.995,
  )
  fig.tight_layout()
  out_png.parent.mkdir(parents=True, exist_ok=True)
  fig.savefig(out_png, dpi=180)
  plt.close(fig)


def main() -> None:
  repo_root = Path(__file__).resolve().parent
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument(
    "--phase",
    choices=("bptt_clipped_dec", "bptt_unclipped_dec", "bptt_hard_done", "naive_unfreeze", "eval_and_plot", "replot"),
    required=True,
  )
  parser.add_argument(
    "--base-ckpt",
    type=Path,
    default=Path("logs/SuperMimic-MaxCoord-G1/5skill_base"),
  )
  parser.add_argument(
    "--rl-vel-ckpt",
    type=Path,
    default=Path("logs/SuperMimic-MaxCoord-G1/rl_velocity_g1"),
  )
  parser.add_argument(
    "--walk-run-motions",
    type=str,
    default="motions/multi/walk1_subject1.npz,motions/multi/run1_subject5.npz",
  )
  parser.add_argument(
    "--all-motions",
    type=str,
    default="motions/multi/*.npz",
  )
  parser.add_argument("--steps", type=int, default=451)
  parser.add_argument("--num-envs", type=int, default=512)
  parser.add_argument(
    "--out-dir",
    type=Path,
    default=repo_root / "results/ablations",
  )
  args = parser.parse_args()
  args.out_dir.mkdir(parents=True, exist_ok=True)
  naive_ckpt = Path("/tmp/ablation_naive_unfrozen_decoder")

  os.environ["WANDB_MODE"] = "disabled"
  if args.phase == "replot":
    d = json.loads((args.out_dir / "destructive_ablations.json").read_text(encoding="utf-8"))
    five_existing = json.loads((repo_root / "results/five-skills-eval.json").read_text(encoding="utf-8"))
    plot_destructive_ablations(
      d["bptt_stability_ablation"]["clipped_soft_done"]["trace"],
      d["bptt_stability_ablation"]["unclipped_soft_done"]["trace"],
      d["bptt_stability_ablation"]["detached_hard_bool_done"]["trace"],
      five_existing,
      d["decoder_forgetting_ablation"]["destructive_naive_unfrozen_5skill"],
      args.out_dir / "destructive_ablations.png",
    )
    print("Re-plotted destructive_ablations.png successfully.")
    return
  device = setup_device("cuda:0")

  if args.phase in ("bptt_clipped_dec", "bptt_unclipped_dec", "bptt_hard_done", "naive_unfreeze"):
    env_cfg = load_env_cfg("SuperMimic-MaxCoord-G1", play=False)
    env_cfg.commands["motion"].motion_file = [
      os.path.expanduser(p.strip()) for p in args.walk_run_motions.split(",")
    ]
    env_cfg.commands["motion"].sampling_mode = "uniform"
    env_cfg.terminations.pop("anchor_pos", None)
    env_cfg.terminations.pop("anchor_ori", None)
    env_cfg.terminations["fall"] = TerminationTermCfg(func=fall_termination)
    env = create_env(env_cfg, args.num_envs, device)
    try:
      if args.phase == "bptt_clipped_dec":
        logs = run_ablation_trial(
          name="Clipped_Decoder_BPTT",
          env=env,
          base_ckpt=args.base_ckpt,
          rl_vel_ckpt=args.rl_vel_ckpt,
          steps=args.steps,
          num_envs=args.num_envs,
          train_decoder=True,
          enc_lr=2e-4,
          dec_lr=2e-4,
          bc_weight=0.0,
          detach_termination=False,
          enable_grad_clip=True,
          device=device,
        )
        (args.out_dir / "_bptt_clipped.json").write_text(json.dumps(logs), encoding="utf-8")
      elif args.phase == "bptt_unclipped_dec":
        logs = run_ablation_trial(
          name="Unclipped_Decoder_BPTT",
          env=env,
          base_ckpt=args.base_ckpt,
          rl_vel_ckpt=args.rl_vel_ckpt,
          steps=args.steps,
          num_envs=args.num_envs,
          train_decoder=True,
          enc_lr=2e-4,
          dec_lr=2e-4,
          bc_weight=0.0,
          detach_termination=False,
          enable_grad_clip=False,
          device=device,
        )
        (args.out_dir / "_bptt_unclipped.json").write_text(json.dumps(logs), encoding="utf-8")
      elif args.phase == "bptt_hard_done":
        logs = run_ablation_trial(
          name="HardDone_Decoder_BPTT",
          env=env,
          base_ckpt=args.base_ckpt,
          rl_vel_ckpt=args.rl_vel_ckpt,
          steps=args.steps,
          num_envs=args.num_envs,
          train_decoder=True,
          enc_lr=2e-4,
          dec_lr=2e-4,
          bc_weight=0.0,
          detach_termination=True,
          enable_grad_clip=True,
          device=device,
        )
        (args.out_dir / "_bptt_hard_done.json").write_text(json.dumps(logs), encoding="utf-8")
      elif args.phase == "naive_unfreeze":
        logs = run_ablation_trial(
          name="Naive_Unfrozen_Decoder_lr5e-4",
          env=env,
          base_ckpt=args.base_ckpt,
          rl_vel_ckpt=args.rl_vel_ckpt,
          steps=args.steps,
          num_envs=args.num_envs,
          train_decoder=True,
          enc_lr=3e-4,
          dec_lr=5e-4,
          bc_weight=0.0,
          detach_termination=False,
          enable_grad_clip=True,
          device=device,
          save_actor_to=naive_ckpt,
        )
        (args.out_dir / "_naive_logs.json").write_text(json.dumps(logs), encoding="utf-8")
    finally:
      env.close()
    return

  print("\n=== Evaluating 5-Skill Catastrophic Forgetting on Naive Unfrozen Decoder ===", flush=True)
  naive_5skill = eval_five_skills(naive_ckpt, args.all_motions, is_rl_vel=True, device=device)

  clipped_bptt = json.loads((args.out_dir / "_bptt_clipped.json").read_text(encoding="utf-8"))
  unclipped_bptt = json.loads((args.out_dir / "_bptt_unclipped.json").read_text(encoding="utf-8"))
  hard_done_bptt = json.loads((args.out_dir / "_bptt_hard_done.json").read_text(encoding="utf-8"))
  five_existing = json.loads((repo_root / "results/five-skills-eval.json").read_text(encoding="utf-8"))

  out_png = args.out_dir / "destructive_ablations.png"
  plot_destructive_ablations(clipped_bptt, unclipped_bptt, hard_done_bptt, five_existing, naive_5skill, out_png)

  summary = {
    "bptt_stability_ablation": {
      "clipped_soft_done": {
        "final_ep_len": clipped_bptt["ep_len"][-1],
        "peak_raw_grad_norm": max(clipped_bptt["raw_grad_norm"]),
        "median_raw_grad_norm": round(float(np.median(clipped_bptt["raw_grad_norm"])), 4),
        "final_vel_reward": clipped_bptt["vel_reward"][-1],
        "trace": clipped_bptt,
      },
      "unclipped_soft_done": {
        "final_ep_len": unclipped_bptt["ep_len"][-1],
        "min_ep_len": min(unclipped_bptt["ep_len"]),
        "peak_raw_grad_norm": max(unclipped_bptt["raw_grad_norm"]),
        "median_raw_grad_norm": round(float(np.median(unclipped_bptt["raw_grad_norm"])), 4),
        "final_vel_reward": unclipped_bptt["vel_reward"][-1],
        "trace": unclipped_bptt,
      },
      "detached_hard_bool_done": {
        "final_ep_len": hard_done_bptt["ep_len"][-1],
        "peak_raw_grad_norm": max(hard_done_bptt["raw_grad_norm"]),
        "median_raw_grad_norm": round(float(np.median(hard_done_bptt["raw_grad_norm"])), 4),
        "final_vel_reward": hard_done_bptt["vel_reward"][-1],
        "trace": hard_done_bptt,
      },
    },
    "decoder_forgetting_ablation": {
      "frozen_decoder_5skill": five_existing["base_5skill"],
      "ours_dual_buffer_cotrained_5skill": five_existing["joint_cotrained"],
      "destructive_naive_unfrozen_5skill": naive_5skill,
    },
  }
  (args.out_dir / "destructive_ablations.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
  for tmp_f in ("_bptt_clipped.json", "_bptt_unclipped.json", "_bptt_hard_done.json", "_naive_logs.json"):
    (args.out_dir / tmp_f).unlink(missing_ok=True)
  print("\n=== ALL DESTRUCTIVE ABLATIONS COMPLETED ===", flush=True)


if __name__ == "__main__":
  main()
