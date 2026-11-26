"""Beyond-Paper Experiment (§6 Open Question): Concurrent Motion + RL Velocity Co-Training.

Tests the untested hypothesis in SuperMimic §6 Limitations:
  "Whether concurrent training helps once the velocity-tracking reward also
   updates the decoder is untested."

Runs 50% 5-skill motion tracking (dance, fallAndGetUp, jumps, run, walk) and
50% omnidirectional RL velocity control concurrently, allowing the velocity-tracking
reward to co-adapt the shared motor decoder (at a gentle lr = 5e-5) so the robot
synthesizes out-of-dataset lateral crab-stepping (vy) while preserving all 5 skills.
"""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

import torch
import torch.nn as nn
from mjlab.managers import TerminationTermCfg
from mjlab.tasks.registry import load_env_cfg
from mjlab.utils.lab_api.math import quat_apply_inverse, yaw_quat
from tensordict import TensorDict

import supermimic.tasks  # noqa: F401
from rl_velocity import (
  RLVelocityMultiEncoderAE,
  RLVelocityWorldModelEnv,
  make_rl_velocity_task_specs,
)
from supermimic.envs.world_model_env import WorldModelEnv, sample_start
from supermimic.learners.learner_utils import (
  CapturedUpdate,
  _optimize_step,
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
from supermimic.runners.supermimic_runner import (
  Ratio,
  SuperMimicRunnerCfg,
  build_world_model,
)
from supermimic.scripts.train_utils import create_env, setup_device
from supermimic.tasks.task_spec import build_actor_obs_td


class MotionActorView(nn.Module):
  """Static-graph view for motion slot (zero Python state mutation inside torch.compile)."""

  def __init__(self, base: RLVelocityMultiEncoderAE):
    super().__init__()
    self.base = base

  def forward(self, obs_td: TensorDict) -> torch.Tensor:
    b = self.base
    history_n = b.obs_normalizer(obs_td["history"])
    history_flat = history_n.flatten(start_dim=1)
    goal_n = b.goal_normalizers["motion"](obs_td["goal_motion"])
    z = torch.tanh(b.encoders["motion"](goal_n))
    return b.decoder(torch.cat([z, history_flat], dim=-1))


class VelocityActorView(nn.Module):
  """Static-graph view for velocity slot with conditional ref-command BC loss."""

  def __init__(self, base: RLVelocityMultiEncoderAE):
    super().__init__()
    self.base = base
    self._aux_loss = torch.zeros(0)

  def forward(self, obs_td: TensorDict) -> torch.Tensor:
    b = self.base
    history_n = b.obs_normalizer(obs_td["history"])
    history_flat = history_n.flatten(start_dim=1)
    cmd_n = obs_td["goal_velocity"] / b.cmd_scale
    z = torch.tanh(b.vel_encoder(torch.cat([cmd_n, history_flat], dim=-1)))

    if self.training and b.latent_bc_weight > 0.0 and "goal_motion" in obs_td.keys():
      with torch.no_grad():
        mg = b.goal_normalizers["motion"](obs_td["goal_motion"])
        z_motion = torch.tanh(b.encoders["motion"](mg))
      vel_in_d = torch.cat([cmd_n.detach(), history_flat.detach()], dim=-1)
      z_bc = torch.tanh(b.vel_encoder(vel_in_d))
      mse = ((z_bc - z_motion) ** 2).mean(dim=-1)
      is_ref = obs_td.get("is_ref_cmd", None)
      if is_ref is not None:
        mse = mse * is_ref.float()
      self._aux_loss = b.latent_bc_weight * mse
    else:
      self._aux_loss = torch.zeros(obs_td.shape[0], device=obs_td.device)

    return b.decoder(torch.cat([z, history_flat], dim=-1))

  def auxiliary_loss(self) -> torch.Tensor:
    return self._aux_loss

  def auxiliary_stats(self) -> dict[str, torch.Tensor]:
    if self._aux_loss.numel() == 0:
      return {}
    return {"bc_loss": self._aux_loss.mean().detach()}


class CoTrainPolicyLearner(ActorCriticPolicyLearner):
  """Actor-Critic BPTT learner with separate encoder lr and shared decoder lr."""

  def __init__(
    self,
    view: nn.Module,
    encoder_module: nn.Module,
    decoder_module: nn.Module,
    critic: nn.Module,
    wm_env,
    cfg: ActorCriticPolicyLearnerCfg,
    decoder_lr: float,
    device: str = "cuda:0",
  ):
    self.actor = view
    self.encoder_module = encoder_module
    self.decoder_module = decoder_module
    self.wm_env = wm_env
    self.cfg = cfg

    self.actor_params = [
      *encoder_module.parameters(),
      *decoder_module.parameters(),
    ]
    enc_opts = build_optimizers(
      [encoder_module], cfg.lr, betas=(0.9, cfg.beta2), device=device
    )
    dec_opts = build_optimizers(
      [decoder_module], decoder_lr, betas=(0.9, cfg.beta2), device=device
    )
    self.actor_optimizers = [*enc_opts, *dec_opts]
    self._rollout_actor = torch.compile(self.actor)

    self.critic = critic
    self.critic_optimizers = build_optimizers([critic], cfg.lr, device=device)
    self._v_max = self.wm_env.max_step_reward / (1 - self.cfg.gamma)
    self._captured_update = CapturedUpdate(self._update_from, self._graph_state)

  def update(self, starts) -> dict[str, torch.Tensor]:
    self.actor.train()
    self.encoder_module.train()
    self.decoder_module.train()
    self.encoder_module.requires_grad_(True)
    self.decoder_module.requires_grad_(True)
    for mod in (
      self.actor.base.obs_normalizer,
      self.actor.base.goal_normalizers["motion"],
    ):
      mod.eval()
      mod.requires_grad_(False)
    for module in (self.wm_env.dynamics, self.wm_env.representation):
      module.eval()
      module.requires_grad_(False)
    return self._captured_update(torch.stack(list(starts)))

  def _graph_state(self) -> list[torch.Tensor]:
    wm = self.wm_env
    modules = [self.actor.base, wm.dynamics, wm.representation, self.critic]
    return graph_state(modules, [*self.actor_optimizers, *self.critic_optimizers])


class OmnidirectionalCommandSampler:
  """Samples reference commands (30%) and held omnidirectional commands (70%),
  with dedicated lateral crab-walk coverage (vy in [-0.6, 0.6]) to test §6 decoder adaptation.
  """

  def __init__(self, num_vel_envs: int, ref_vel_table: torch.Tensor, device: str):
    self.n = num_vel_envs
    self.ref_vel_table = ref_vel_table
    self.device = device
    self.steps = torch.zeros(num_vel_envs, dtype=torch.long, device=device)
    self.is_ref_cmd = torch.zeros(num_vel_envs, dtype=torch.bool, device=device)
    self.held_cmd = torch.zeros(num_vel_envs, 3, device=device)
    self.resample(torch.ones(num_vel_envs, dtype=torch.bool, device=device))

  def resample(self, mask: torch.Tensor) -> None:
    k = int(mask.sum().item())
    if k == 0:
      return
    u = torch.rand(k, device=self.device)
    is_ref = u < 0.25

    # General omnidirectional commands
    vx = torch.empty(k, device=self.device).uniform_(-0.8, 1.8)
    vy = torch.empty(k, device=self.device).uniform_(-0.7, 0.7)
    wz = torch.empty(k, device=self.device).uniform_(-2.0, 2.0)
    cmd = torch.stack([vx, vy, wz], dim=-1)

    # 30% pure/focused lateral crab-stepping commands: small vx/wz, strong vy!
    lat_mask = (u >= 0.25) & (u < 0.55)
    if lat_mask.any():
      m = int(lat_mask.sum().item())
      lat_vy = torch.empty(m, device=self.device).uniform_(0.20, 0.60)
      lat_sign = torch.where(
        torch.rand(m, device=self.device) < 0.5, -1.0, 1.0
      )
      cmd[lat_mask, 0] = torch.empty(m, device=self.device).uniform_(-0.1, 0.1)
      cmd[lat_mask, 1] = lat_vy * lat_sign
      cmd[lat_mask, 2] = torch.empty(m, device=self.device).uniform_(-0.15, 0.15)

    # 10% pure standing (0, 0, 0)
    stand_mask = u >= 0.90
    cmd[stand_mask] = 0.0

    self.is_ref_cmd[mask] = is_ref
    self.held_cmd[mask] = cmd
    self.steps[mask] = 0

  def current_cmd(self, motion_times: torch.Tensor) -> torch.Tensor:
    ref_cmd = self.ref_vel_table[motion_times]
    return torch.where(self.is_ref_cmd.unsqueeze(-1), ref_cmd, self.held_cmd)

  def step(self, dones: torch.Tensor) -> None:
    self.steps += 1
    need = dones.bool() | (self.steps >= 200)
    if need.any():
      self.resample(need)


def make_hybrid_termination(n_motion: int):
  def _fn(env) -> torch.Tensor:
    robot = env.scene["robot"]
    motion_cmd = env.command_manager.get_term("motion")
    h_root = robot.data.root_link_pos_w[:, 2]
    root_grav_z = robot.data.projected_gravity_b[:, 2]

    # Motion envs [0 : n_motion): anchor height (0.25m) or tilt (0.8) error
    ref_z = motion_cmd.anchor_pos_w[:n_motion, 2]
    ref_q = motion_cmd.anchor_quat_w[:n_motion]
    ref_grav_z = 2.0 * (ref_q[:, 1:3] ** 2).sum(-1) - 1.0
    m_term = ((ref_z - h_root[:n_motion]).abs() > 0.25) | (
      (ref_grav_z - root_grav_z[:n_motion]).abs() > 0.8
    )

    # Velocity envs [n_motion : ]: fall-only (Table A.6)
    v_term = (h_root[n_motion:] < 0.35) | ((1.0 + root_grav_z[n_motion:]) > 0.7)
    return torch.cat([m_term, v_term], dim=0)

  return _fn


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument(
    "--rl-vel-ckpt",
    type=Path,
    default=Path("logs/SuperMimic-MaxCoord-G1/rl_velocity_g1"),
  )
  parser.add_argument(
    "--motion-ckpt",
    type=Path,
    default=Path("logs/SuperMimic-MaxCoord-G1/5skill_base"),
  )
  parser.add_argument(
    "--motions",
    type=str,
    default="motions/multi/*.npz",
  )
  parser.add_argument(
    "--output-dir",
    type=Path,
    default=Path("logs/SuperMimic-MaxCoord-G1/joint_motion_vel_g1"),
  )
  parser.add_argument("--steps", type=int, default=2001)
  parser.add_argument("--num-envs", type=int, default=512)
  parser.add_argument("--replay-ratio", type=int, default=32)
  parser.add_argument("--enc-lr", type=float, default=1.5e-4)
  parser.add_argument("--dec-lr", type=float, default=4e-5)
  args = parser.parse_args()

  os.environ["WANDB_MODE"] = "disabled"
  torch.manual_seed(42)
  device = setup_device("cuda:0")
  task_id = "SuperMimic-MaxCoord-G1"
  n_half = args.num_envs // 2

  env_cfg = load_env_cfg(task_id, play=False)
  env_cfg.commands["motion"].motion_file = os.path.expanduser(args.motions)
  env_cfg.commands["motion"].sampling_mode = "uniform"
  saved_anchor_pos = env_cfg.terminations.pop("anchor_pos")
  saved_anchor_ori = env_cfg.terminations.pop("anchor_ori")
  env_cfg.terminations["hybrid"] = TerminationTermCfg(
    func=make_hybrid_termination(n_half)
  )

  env = create_env(env_cfg, args.num_envs, device)
  # Restore config entries after TerminationManager is built so WorldModelEnv reads thresholds
  env.cfg.terminations["anchor_pos"] = saved_anchor_pos
  env.cfg.terminations["anchor_ori"] = saved_anchor_ori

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
  rl_ckpt = args.rl_vel_ckpt.expanduser().resolve()
  m_ckpt = args.motion_ckpt.expanduser().resolve()
  print(f"[INFO] Warm-starting from RL-Vel ckpt: {rl_ckpt} & Motion ckpt: {m_ckpt}")
  wm.load_bundle(torch.load(rl_ckpt / "world_model.pt", map_location=device))

  obs_dim = wm.representation.proprio_obs_dim(wm.num_actions)
  task_specs = make_rl_velocity_task_specs(wm.representation, wm.num_goals)
  actor = RLVelocityMultiEncoderAE(
    obs_dim=obs_dim,
    action_dim=wm.num_actions,
    task_specs=task_specs,
    slot_mix={"motion": 0.5, "velocity": 0.5},
    latent_dim=runner_cfg.latent_dim,
    motion_hidden_dims=runner_cfg.actor_hidden_dims,
    vel_hidden_dims=(512, 256, 256),
    latent_bc_weight=0.1,
    history_length=runner_cfg.history_length,
  ).to(device)
  actor.load_state_dict(torch.load(rl_ckpt / "actor_rl_vel.pt", map_location=device))
  for mod in (actor.obs_normalizer, actor.goal_normalizers["motion"]):
    mod.eval()
    mod.requires_grad_(False)

  # Build BOTH differentiable world-model environments sharing wm.dynamics!
  motion_wm_env = WorldModelEnv(
    dynamics=wm.dynamics,
    representation=wm.representation,
    env=env,
    task_specs=[task_specs[0]],
    history_length=runner_cfg.history_length,
    termination_softness=runner_cfg.termination_softness,
  )
  vel_wm_env = RLVelocityWorldModelEnv(
    dynamics=wm.dynamics,
    representation=wm.representation,
    env=env,
    history_length=runner_cfg.history_length,
    termination_softness=runner_cfg.termination_softness,
  )
  for wenv in (motion_wm_env, vel_wm_env):
    wenv.step = torch.compile(wenv.step)
    wenv.reset = torch.compile(wenv.reset)

  critic_m_dim = (
    wm.representation.rep_state_dim + wm.num_goals + wm.sim_context.output_dim
  )
  critic_motion = build_mlp(critic_m_dim, (256, 128), output_dim=1).to(device)
  critic_motion.load_state_dict(torch.load(m_ckpt / "critic.pt", map_location=device))

  critic_v_dim = wm.representation.rep_state_dim + 3 + wm.sim_context.output_dim
  critic_vel = build_mlp(critic_v_dim, (256, 128), output_dim=1).to(device)
  critic_vel.load_state_dict(torch.load(rl_ckpt / "critic_vel.pt", map_location=device))

  wm_learner = WorldModelLearner(
    wm.dynamics, wm.representation, runner_cfg.wm, device=device
  )
  motion_learner = CoTrainPolicyLearner(
    MotionActorView(actor),
    actor.encoders["motion"],
    actor.decoder,
    critic_motion,
    motion_wm_env,
    pol_cfg,
    decoder_lr=args.dec_lr,
    device=device,
  )
  vel_learner = CoTrainPolicyLearner(
    VelocityActorView(actor),
    actor.vel_encoder,
    actor.decoder,
    critic_vel,
    vel_wm_env,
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
  vel_schema = {
    **motion_schema,
    "vel_cmd": FieldSpec(3),
    "is_ref_cmd": FieldSpec(dtype=torch.bool),
  }
  motion_buf = ReplayBuffer(
    schema=motion_schema,
    buffer_size=runner_cfg.buffer_size,
    num_envs=n_half,
    device=device,
  )
  vel_buf = ReplayBuffer(
    schema=vel_schema,
    buffer_size=runner_cfg.buffer_size,
    num_envs=n_half,
    device=device,
  )

  env.reset()
  motion_cmd = env.unwrapped.command_manager.get_term("motion")
  action_manager = env.unwrapped.action_manager
  robot = env.unwrapped.scene["robot"]

  # Clips sorted alphabetically: 0=dance1, 1=fallAndGetUp3, 2=jumps1, 3=run1, 4=walk1
  # Velocity envs [n_half:] reset into upright run1/walk1 frames or default standing!
  walk_run_start = int(motion_cmd.motion.motion_ends[2].item())
  total_frames = int(motion_cmd.motion.time_step_total)

  def _fix_vel_resets(vel_local_ids: torch.Tensor) -> None:
    if vel_local_ids.numel() == 0:
      return
    global_ids = vel_local_ids + n_half
    k = vel_local_ids.numel()
    new_frames = torch.randint(walk_run_start, total_frames, (k,), device=device)
    motion_cmd.set_time_steps(global_ids, new_frames)

    mot = motion_cmd.motion
    root_s = torch.cat(
      [
        mot.root_pos_w[new_frames] + env.unwrapped.scene.env_origins[global_ids],
        mot.root_quat_w[new_frames],
        mot.root_lin_vel_w[new_frames],
        mot.root_ang_vel_w[new_frames],
      ],
      dim=-1,
    )
    j_pos = mot.joint_pos[new_frames].clone()
    j_vel = mot.joint_vel[new_frames].clone()

    stand_sel = torch.rand(k, device=device) < 0.5
    if stand_sel.any():
      s_ids = global_ids[stand_sel]
      def_r = robot.data.default_root_state[s_ids].clone()
      def_r[:, :3] += env.unwrapped.scene.env_origins[s_ids]
      root_s[stand_sel] = def_r
      j_pos[stand_sel] = robot.data.default_joint_pos[s_ids]
      j_vel[stand_sel] = robot.data.default_joint_vel[s_ids]

    robot.write_root_state_to_sim(root_s, env_ids=global_ids)
    robot.write_joint_state_to_sim(j_pos, j_vel, env_ids=global_ids)
    env.unwrapped.sim.forward()
    env.unwrapped.sim.sense()
    env.unwrapped.observation_manager.compute(update_history=True)

  _fix_vel_resets(torch.arange(n_half, device=device))

  seed_sensor = wm.representation.add_proprio_noise(
    env.get_observations()["actor"].to(device)
  )
  sim_history = seed_sensor.unsqueeze(1).repeat(1, runner_cfg.history_length, 1)
  cmd_sampler = OmnidirectionalCommandSampler(n_half, vel_wm_env.ref_vel_table, device)

  should_train = Ratio(
    args.num_envs
    / runner_cfg.wm.num_batches
    / runner_cfg.wm.batch_size
    / runner_cfg.wm.horizon
    * runner_cfg.replay_ratio
  )

  out_dir = args.output_dir.expanduser().resolve()
  out_dir.mkdir(parents=True, exist_ok=True)
  print(f"[INFO] Starting §6 Joint Motion+Velocity Co-Training ({args.steps} steps) -> {out_dir}")

  recent_lat_vy: list[float] = []
  t0 = time.time()

  for step in range(args.steps):
    with torch.inference_mode():
      obs = env.get_observations()
      curr_states = obs["full_state"].to(device)
      sim_actor_obs = obs["actor"].to(device)
      motion_times = motion_cmd.time_steps.to(device).clone()
      sim_ctx = wm.sim_context.read(env.unwrapped)

      aux_state = wm.representation.extract_aux_state(curr_states[:n_half])
      _, motion_actor_goal = wm.representation.compute_wm_goal(
        motion_cmd.motion, motion_times[:n_half], aux_state
      )
      pad_motion_goal = torch.cat(
        [motion_actor_goal, torch.zeros_like(motion_actor_goal)], dim=0
      )
      curr_vel_cmd = cmd_sampler.current_cmd(motion_times[n_half:])
      pad_vel_cmd = torch.cat([torch.zeros_like(curr_vel_cmd), curr_vel_cmd], dim=0)

      actor.eval()
      actor.set_slot_mix({"motion": 0.5, "velocity": 0.5})
      actor_td = build_actor_obs_td(
        {"motion": pad_motion_goal, "velocity": pad_vel_cmd}, sim_history
      )
      actions = actor(actor_td)

      raw_actions = actions.detach().clone()
      prev_action = action_manager.action.clone()
      next_obs, _, dones, extras = env.step(actions)

      # Measure actual lateral speed achievement when |vy_cmd| >= 0.20 m/s
      q_yaw = yaw_quat(robot.data.root_link_quat_w[n_half:])
      v_h = quat_apply_inverse(q_yaw, robot.data.root_link_lin_vel_w[n_half:])
      lat_active = (~cmd_sampler.is_ref_cmd) & (curr_vel_cmd[:, 1].abs() >= 0.20)
      if lat_active.any():
        ratio = (
          v_h[lat_active, 1] * curr_vel_cmd[lat_active, 1].sign()
        ).mean().item()
        recent_lat_vy.append(ratio)

      truncated = extras.get(
        "time_outs", torch.zeros(args.num_envs, dtype=torch.bool, device=device)
      )
      terminated = dones.bool() & ~truncated

      motion_buf.insert(
        TensorDict(
          {
            "state": curr_states[:n_half],
            "action": raw_actions[:n_half],
            "prev_action": prev_action[:n_half],
            "motion_time": motion_times[:n_half],
            "terminated": terminated[:n_half],
            "truncated": truncated[:n_half],
            "actor_obs": sim_actor_obs[:n_half],
            "sim_ctx": sim_ctx[:n_half],
          },
          batch_size=[n_half],
        )
      )
      vel_buf.insert(
        TensorDict(
          {
            "state": curr_states[n_half:],
            "action": raw_actions[n_half:],
            "prev_action": prev_action[n_half:],
            "motion_time": motion_times[n_half:],
            "terminated": terminated[n_half:],
            "truncated": truncated[n_half:],
            "actor_obs": sim_actor_obs[n_half:],
            "sim_ctx": sim_ctx[n_half:],
            "vel_cmd": cmd_sampler.held_cmd.clone(),
            "is_ref_cmd": cmd_sampler.is_ref_cmd.clone(),
          },
          batch_size=[n_half],
        )
      )

      vel_reset_local = dones[n_half:].bool().nonzero(as_tuple=False).squeeze(-1)
      if vel_reset_local.numel() > 0:
        _fix_vel_resets(vel_reset_local)
        next_obs = env.get_observations()

      next_sensor = wm.representation.add_proprio_noise(next_obs["actor"].to(device))
      shifted = torch.cat([sim_history[:, 1:], next_sensor.unsqueeze(1)], dim=1)
      sim_history = torch.where(
        dones.bool().view(-1, 1, 1), next_sensor.unsqueeze(1), shifted
      )
      cmd_sampler.step(dones[n_half:])

    wm_learner.update_normalization(curr_states, raw_actions)

    wm_logs: dict[str, torch.Tensor] = {}
    m_logs: dict[str, torch.Tensor] = {}
    v_logs: dict[str, torch.Tensor] = {}
    wm_keys = tuple(motion_schema.keys())

    for _ in range(should_train(step)):
      if motion_buf.num_transitions < runner_cfg.wm.horizon:
        continue
      wm_batches = []
      for _ in range(runner_cfg.wm.num_batches):
        mb = motion_buf.sample(runner_cfg.wm.horizon, n_half)
        vb = vel_buf.sample(runner_cfg.wm.horizon, n_half).select(*wm_keys)
        wm_batches.append(torch.cat([mb, vb], dim=0))

      m_starts = [
        sample_start(motion_buf, runner_cfg.history_length, n_half)
      ]
      v_starts = [
        sample_start(vel_buf, runner_cfg.history_length, n_half)
      ]

      wm_logs = wm_learner.update(wm_batches)
      m_logs = motion_learner.update(m_starts)
      v_logs = vel_learner.update(v_starts)

    if step % 50 == 0 and wm_logs:
      dt_wall = time.time() - t0
      t0 = time.time()
      w_l = float(wm_logs["Loss/state"].item())
      m_r = float(m_logs["Policy/reward"].item())
      v_r = float(v_logs["Policy/reward"].item())
      lat_v = (
        sum(recent_lat_vy[-50:]) / len(recent_lat_vy[-50:])
        if recent_lat_vy
        else 0.0
      )
      print(
        f"[Step {step:4d}/{args.steps - 1}] wall={dt_wall:5.1f}s | WM={w_l:.4f} | "
        f"Motion_rew={m_r:.2f} | Vel_rew={v_r:.2f} | Signed_lat_vy={lat_v:+.3f} m/s",
        flush=True,
      )

    if step > 0 and (step % 500 == 0 or step == args.steps - 1):
      torch.save(wm.bundle(), out_dir / "world_model.pt")
      torch.save(actor.state_dict(), out_dir / "actor_rl_vel.pt")
      torch.save(critic_motion.state_dict(), out_dir / "critic_motion.pt")
      torch.save(critic_vel.state_dict(), out_dir / "critic_vel.pt")
      print(f"[SAVE] Saved Joint Co-Trained checkpoint at step {step} -> {out_dir}", flush=True)

  env.close()


if __name__ == "__main__":
  main()
