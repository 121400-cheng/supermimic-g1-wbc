"""Train the paper-faithful RL Velocity Encoder (§4.5, Table A.4, Table A.6, Appendix G).

Warm-starts world model, obs normalizer, motion encoder, and shared decoder from a
converged motion-tracking checkpoint on the walk + run library, freezes the shared
decoder & motion encoder (Appendix B), and trains the history-conditioned RL velocity
encoder + velocity critic while continuing to refine the world model on velocity rollouts.
"""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

import torch
from mjlab.managers import TerminationTermCfg
from mjlab.tasks.registry import load_env_cfg
from mjlab.utils.lab_api.math import quat_apply_inverse, yaw_quat
from tensordict import TensorDict

import supermimic.tasks  # noqa: F401
from rl_velocity import (
  RLVelocityMultiEncoderAE,
  RLVelocityPolicyLearner,
  RLVelocityWorldModelEnv,
  fall_termination,
  make_rl_velocity_task_specs,
)
from supermimic.envs.world_model_env import sample_start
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


class AppendixGCommandSampler:
  """Per-env command sampler matching Appendix G.1:
  Resamples at reset and every 250 steps (5 s):
    - 50% probability: reads reference clip's 25-frame centered heading velocity at every step
    - 50% probability: holds uniform command vx in [-1.5, 2.0], vy in [-1.32, 1.32],
      wz in [-3.35, 3.35], zeroed (standing) with probability 0.15.
  """

  def __init__(self, num_envs: int, ref_vel_table: torch.Tensor, device: str):
    self.num_envs = num_envs
    self.ref_vel_table = ref_vel_table
    self.device = device
    self.steps_since_resample = torch.zeros(num_envs, dtype=torch.long, device=device)
    self.is_ref_cmd = torch.zeros(num_envs, dtype=torch.bool, device=device)
    self.held_cmd = torch.zeros(num_envs, 3, device=device)
    self.resample(torch.ones(num_envs, dtype=torch.bool, device=device))

  def resample(self, mask: torch.Tensor) -> None:
    n = int(mask.sum().item())
    if n == 0:
      return
    is_ref = torch.rand(n, device=self.device) < 0.5
    vx = torch.empty(n, device=self.device).uniform_(-1.2, 2.0)
    vy = torch.empty(n, device=self.device).uniform_(-1.0, 1.0)
    wz = torch.empty(n, device=self.device).uniform_(-2.5, 2.5)
    cmd = torch.stack([vx, vy, wz], dim=-1)
    stand = (torch.rand(n, 1, device=self.device) < 0.15).float()
    cmd = cmd * (1.0 - stand)

    self.is_ref_cmd[mask] = is_ref
    self.held_cmd[mask] = cmd
    self.steps_since_resample[mask] = 0

  def current_cmd(self, motion_times: torch.Tensor) -> torch.Tensor:
    ref_cmd = self.ref_vel_table[motion_times]
    return torch.where(self.is_ref_cmd.unsqueeze(-1), ref_cmd, self.held_cmd)

  def step(self, dones: torch.Tensor) -> None:
    self.steps_since_resample += 1
    need = dones.bool() | (self.steps_since_resample >= 250)
    if need.any():
      self.resample(need)


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--checkpoint", type=Path, required=True)
  parser.add_argument(
    "--motions",
    type=str,
    default="motions/multi/walk1_subject1.npz,motions/multi/run1_subject5.npz",
  )
  parser.add_argument(
    "--output-dir",
    type=Path,
    default=Path("logs/SuperMimic-MaxCoord-G1/rl_velocity_g1"),
  )
  parser.add_argument("--steps", type=int, default=3001)
  parser.add_argument("--num-envs", type=int, default=512)
  parser.add_argument("--replay-ratio", type=int, default=32)
  parser.add_argument("--lr", type=float, default=2e-4)
  args = parser.parse_args()

  os.environ["WANDB_MODE"] = "disabled"
  torch.manual_seed(42)
  device = setup_device("cuda:0")
  task_id = "SuperMimic-MaxCoord-G1"

  env_cfg = load_env_cfg(task_id, play=False)
  motion_files = [os.path.expanduser(p.strip()) for p in args.motions.split(",")]
  env_cfg.commands["motion"].motion_file = motion_files
  env_cfg.commands["motion"].sampling_mode = "uniform"

  # Replace reference-deviation terminations with Table A.6 fall-only termination!
  env_cfg.terminations.pop("anchor_pos", None)
  env_cfg.terminations.pop("anchor_ori", None)
  env_cfg.terminations["fall"] = TerminationTermCfg(func=fall_termination)

  env = create_env(env_cfg, args.num_envs, device)

  runner_cfg = SuperMimicRunnerCfg(
    representation="maxcoord",
    actor_obs="proprio",
    history_length=10,
    replay_ratio=args.replay_ratio,
  )
  runner_cfg.wm.batch_size = args.num_envs
  runner_cfg.policy = ActorCriticPolicyLearnerCfg(
    lr=args.lr,
    batch_size=args.num_envs,
    horizon=32,
    gamma=0.99,
    lam=0.95,
  )

  wm = build_world_model(runner_cfg, env, device)
  ckpt_dir = args.checkpoint.expanduser().resolve()
  print(f"[INFO] Loading base World Model & Motion Actor from: {ckpt_dir}")
  wm.load_bundle(torch.load(ckpt_dir / "world_model.pt", map_location=device))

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
    latent_bc_weight=0.1,
    history_length=runner_cfg.history_length,
  ).to(device)
  actor.load_pretrained_motion_actor(
    torch.load(ckpt_dir / "actor.pt", map_location=device)
  )
  actor.freeze_motion_and_decoder()

  wm_env = RLVelocityWorldModelEnv(
    dynamics=wm.dynamics,
    representation=wm.representation,
    env=env,
    history_length=runner_cfg.history_length,
    termination_softness=runner_cfg.termination_softness,
  )
  if torch.cuda.is_available():
    wm_env.step = torch.compile(wm_env.step)
    wm_env.reset = torch.compile(wm_env.reset)

  critic_input_dim = wm.representation.rep_state_dim + 3 + wm.sim_context.output_dim
  critic = build_mlp(critic_input_dim, (256, 128), output_dim=1).to(device)

  wm_learner = WorldModelLearner(
    wm.dynamics, wm.representation, runner_cfg.wm, device=device
  )
  policy_learner = RLVelocityPolicyLearner(
    actor, critic, wm_env, runner_cfg.policy, device=device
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
  replay_buffer = ReplayBuffer(
    schema=schema,
    buffer_size=runner_cfg.buffer_size,
    num_envs=args.num_envs,
    device=device,
  )

  env.reset()
  seed_sensor = wm.representation.add_proprio_noise(
    env.get_observations()["actor"].to(device)
  )
  sim_history = seed_sensor.unsqueeze(1).repeat(1, runner_cfg.history_length, 1)

  motion_cmd = env.unwrapped.command_manager.get_term("motion")
  action_manager = env.unwrapped.action_manager
  cmd_sampler = AppendixGCommandSampler(args.num_envs, wm_env.ref_vel_table, device)

  should_train = Ratio(
    args.num_envs
    / runner_cfg.wm.num_batches
    / runner_cfg.wm.batch_size
    / runner_cfg.wm.horizon
    * runner_cfg.replay_ratio
  )

  out_dir = args.output_dir.expanduser().resolve()
  out_dir.mkdir(parents=True, exist_ok=True)
  print(f"[INFO] Starting RL Velocity training for {args.steps} steps -> {out_dir}")

  ep_len = torch.zeros(args.num_envs, device=device)
  recent_lens: list[float] = []
  recent_vel_err: list[float] = []
  t0 = time.time()

  for step in range(args.steps):
    with torch.inference_mode():
      obs = env.get_observations()
      curr_states = obs["full_state"].to(device)
      sim_actor_obs = obs["actor"].to(device)
      motion_times = motion_cmd.time_steps.to(device).clone()
      sim_ctx = wm.sim_context.read(env.unwrapped)

      curr_cmd = cmd_sampler.current_cmd(motion_times)
      actor.eval()
      actor_td = build_actor_obs_td({"velocity": curr_cmd}, sim_history)
      actions = actor(actor_td)

      raw_actions = actions.detach().clone()
      prev_action = action_manager.action.clone()
      next_obs, _, dones, extras = env.step(actions)

      # Track real-sim heading velocity tracking error on non-ref commands
      robot = env.unwrapped.scene["robot"]
      q_yaw = yaw_quat(robot.data.root_link_quat_w)
      v_h = quat_apply_inverse(q_yaw, robot.data.root_link_lin_vel_w)
      actual_cmd = torch.stack(
        [v_h[:, 0], v_h[:, 1], robot.data.root_link_ang_vel_w[:, 2]], dim=-1
      )
      held_mask = ~cmd_sampler.is_ref_cmd
      if held_mask.any():
        err = (actual_cmd[held_mask, :2] - curr_cmd[held_mask, :2]).norm(dim=-1).mean()
        recent_vel_err.append(float(err.item()))

      truncated = extras.get(
        "time_outs", torch.zeros(args.num_envs, dtype=torch.bool, device=device)
      )
      terminated = dones.bool() & ~truncated

      ep_len += 1
      done_ids = dones.bool().nonzero(as_tuple=False).squeeze(-1)
      if done_ids.numel() > 0:
        recent_lens.extend(ep_len[done_ids].cpu().tolist())
        if len(recent_lens) > 200:
          recent_lens = recent_lens[-200:]
        ep_len[done_ids] = 0

      replay_buffer.insert(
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
          batch_size=[args.num_envs],
        )
      )

      next_sensor = wm.representation.add_proprio_noise(next_obs["actor"].to(device))
      shifted = torch.cat([sim_history[:, 1:], next_sensor.unsqueeze(1)], dim=1)
      sim_history = torch.where(
        dones.bool().view(-1, 1, 1), next_sensor.unsqueeze(1), shifted
      )
      cmd_sampler.step(dones)

    wm_learner.update_normalization(curr_states, raw_actions)

    loss_dict: dict[str, torch.Tensor] = {}
    for _ in range(should_train(step)):
      if replay_buffer.num_transitions < runner_cfg.wm.horizon:
        continue
      wm_data = (
        replay_buffer.sample(runner_cfg.wm.horizon, runner_cfg.wm.batch_size)
        for _ in range(runner_cfg.wm.num_batches)
      )
      starts = (
        sample_start(
          replay_buffer, runner_cfg.history_length, runner_cfg.policy.batch_size
        )
        for _ in range(runner_cfg.policy.num_batches)
      )
      loss_dict.update(wm_learner.update(wm_data))
      loss_dict.update(policy_learner.update(starts))

    if step % 50 == 0 and loss_dict:
      dt_wall = time.time() - t0
      t0 = time.time()
      wm_loss = float(loss_dict.get("Loss/state", torch.tensor(0.0)).item())
      pol_rew = float(loss_dict.get("Policy/reward", torch.tensor(0.0)).item())
      bc_loss = float(loss_dict.get("Policy/bc_loss", torch.tensor(0.0)).item())
      vf_loss = float(loss_dict.get("Policy/value_function", torch.tensor(0.0)).item())
      mean_l = sum(recent_lens) / len(recent_lens) if recent_lens else 0.0
      mean_ve = (
        sum(recent_vel_err[-50:]) / len(recent_vel_err[-50:])
        if recent_vel_err
        else 0.0
      )
      print(
        f"[Step {step:4d}/{args.steps - 1}] wall={dt_wall:5.1f}s | "
        f"WM_loss={wm_loss:.4f} | Vel_rew={pol_rew:.3f}/4.0 | BC={bc_loss:.4f} | "
        f"VF={vf_loss:.4f} | EpLen={mean_l:5.1f}/500 | Held_vxy_err={mean_ve:.3f} m/s",
        flush=True,
      )

    if step > 0 and (step % 500 == 0 or step == args.steps - 1):
      torch.save(wm.bundle(), out_dir / "world_model.pt")
      torch.save(actor.state_dict(), out_dir / "actor_rl_vel.pt")
      torch.save(critic.state_dict(), out_dir / "critic_vel.pt")
      print(f"[SAVE] Saved RL velocity checkpoint at step {step} -> {out_dir}", flush=True)

  env.close()


if __name__ == "__main__":
  main()
