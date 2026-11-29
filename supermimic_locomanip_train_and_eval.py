"""Train, Benchmark, Export 18D ONNX & Record Showcase GIF for Upper-Lower Body Decoupled Loco-Manipulation WBC.

Modes:
  --mode train : Dual-buffer co-training (50% 5-skill motion + 50% 18D [vx,vy,wz,h,q_arm_14] RL),
                 surgically warm-started from 4D `loco4d_g1`.
  --mode eval  : 1) 4 coupled upper-lower body loco-manipulation benchmarks (Overhead Wave + Crouch Crab-Walk,
                    Bimanual Carry + Duck-Walk, Wide T-Pose + Spin, Dance Arm Teleop + Commanded Walk);
                 2) Physical handheld payload sweep (0 ~ 8 kg attached to wrists in 500Hz C-MuJoCo);
                 3) 5-skill motion tracking retention check & 18D ONNX export (`policy_locomanip_g1.onnx`, 948->29);
                 4) 10s (<10MB) Loco-Manipulation Showcase GIF & 4-panel figure.
"""

from __future__ import annotations

import argparse
import copy
import glob
import json
import math
import os
import time
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import imageio.v2 as imageio
import matplotlib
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
from mjlab.tasks.registry import load_env_cfg
from mjlab.utils.lab_api.math import quat_apply_inverse, yaw_quat
from PIL import Image, ImageDraw, ImageFont
from tensordict import TensorDict

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import supermimic.tasks  # noqa: F401
from locomanip_wbc import (
  DEFAULT_ARM_POS,
  LocoManip18DMultiEncoderAE,
  LocoManipWorldModelEnv,
  make_locomanip_task_specs,
)
from supermimic.envs.world_model_env import WorldModelEnv, sample_start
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
from supermimic.representations import extract_actor_goal, term_major_to_temporal
from supermimic.runners.supermimic_runner import (
  Ratio,
  SuperMimicRunnerCfg,
  build_world_model,
)
from supermimic.scripts.train_utils import create_env, setup_device
from supermimic.tasks.task_spec import build_actor_obs_td
from supermimic_loco4d_train_and_eval import make_hybrid_4d_termination


class MotionView18D(nn.Module):
  def __init__(self, base: LocoManip18DMultiEncoderAE):
    super().__init__()
    self.base = base

  def forward(self, obs_td: TensorDict) -> torch.Tensor:
    b = self.base
    history_n = b.obs_normalizer(obs_td["history"])
    history_flat = history_n.flatten(start_dim=1)
    goal_n = b.goal_normalizers["motion"](obs_td["goal_motion"])
    z = torch.tanh(b.encoders["motion"](goal_n))
    return b.decoder(torch.cat([z, history_flat], dim=-1))


class LocoManipView18D(nn.Module):
  def __init__(self, base: LocoManip18DMultiEncoderAE):
    super().__init__()
    self.base = base
    self._aux_loss = torch.zeros(0)

  def forward(self, obs_td: TensorDict) -> torch.Tensor:
    b = self.base
    history_n = b.obs_normalizer(obs_td["history"])
    history_flat = history_n.flatten(start_dim=1)
    cmd_18d = obs_td["goal_velocity"]
    z = b.encode_cmd18d(cmd_18d, history_flat)

    if self.training and b.latent_bc_weight > 0.0 and "goal_motion" in obs_td.keys():
      with torch.no_grad():
        mg = b.goal_normalizers["motion"](obs_td["goal_motion"])
        z_motion = torch.tanh(b.encoders["motion"](mg))
      cmd_d = ((cmd_18d - b.cmd_offset) / b.cmd_scale).detach()
      z_bc = torch.tanh(b.locomanip_encoder(torch.cat([cmd_d, history_flat.detach()], dim=-1)))
      mse = ((z_bc - z_motion) ** 2).mean(dim=-1)
      is_ref = obs_td.get("is_ref_cmd", None)
      if is_ref is not None:
        mse = mse * is_ref.float()
      self._aux_loss = b.latent_bc_weight * mse
    else:
      self._aux_loss = torch.zeros(obs_td.shape[0], device=obs_td.device)

    dec_act = b.decoder(torch.cat([z, history_flat], dim=-1))
    return b.apply_arm_ff(dec_act, cmd_18d)

  def auxiliary_loss(self) -> torch.Tensor:
    return self._aux_loss

  def auxiliary_stats(self) -> dict[str, torch.Tensor]:
    if self._aux_loss.numel() == 0:
      return {}
    return {"bc_loss": self._aux_loss.mean().detach()}


class EncoderWithFFBundle(nn.Module):
  """Bundles locomanip_encoder MLP + arm_ff_gain vector for build_optimizers."""

  def __init__(self, encoder_mlp: nn.Module, arm_ff_gain: nn.Parameter):
    super().__init__()
    self.encoder_mlp = encoder_mlp
    self.arm_ff_gain = arm_ff_gain


class CoTrain18DPolicyLearner(ActorCriticPolicyLearner):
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

    self.actor_params = [*encoder_module.parameters(), *decoder_module.parameters()]
    enc_opts = build_optimizers([encoder_module], cfg.lr, betas=(0.9, cfg.beta2), device=device)
    dec_opts = build_optimizers([decoder_module], decoder_lr, betas=(0.9, cfg.beta2), device=device)
    self.actor_optimizers = [*enc_opts, *dec_opts]
    self._rollout_actor = torch.compile(self.actor)

    self.critic = critic
    self.critic_optimizers = build_optimizers([critic], cfg.lr, device=device)
    self._v_max = self.wm_env.max_step_reward / (1.0 - self.cfg.gamma)
    self._captured_update = CapturedUpdate(self._update_from, self._graph_state)

  def update(self, starts) -> dict[str, torch.Tensor]:
    self.actor.train()
    self.encoder_module.train()
    self.decoder_module.train()
    self.encoder_module.requires_grad_(True)
    self.decoder_module.requires_grad_(True)
    for mod in (self.actor.base.obs_normalizer, self.actor.base.goal_normalizers["motion"]):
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


class LocoManip18DSampler:
  """Generates collision-free 18D [vx, vy, wz, h_pelvis, q_arm_14d] combinations:
  - 15% Reference motion 18D
  - 25% Random collision-free anatomical dual-arm workspace reaches
  - 20% Bimanual forward box/tray carry poses + squat/walk
  - 25% Asymmetric overhead wave / single-arm high reach + crab-walk/squat
  - 15% Wide outstretched T-pose + spin/walk
  """

  def __init__(self, n_envs: int, ref_table: torch.Tensor, device: str):
    self.n = n_envs
    self.ref_table = ref_table
    self.device = device
    self.default_arm = torch.tensor(DEFAULT_ARM_POS, dtype=torch.float32, device=device)
    self.steps = torch.zeros(n_envs, dtype=torch.long, device=device)
    self.is_ref_cmd = torch.zeros(n_envs, dtype=torch.bool, device=device)
    self.held_cmd = torch.zeros(n_envs, 18, device=device)
    self.held_cmd[:, 3] = 0.75
    self.held_cmd[:, 4:] = self.default_arm
    self.resample(torch.ones(n_envs, dtype=torch.bool, device=device))

  def _sample_lower4d(self, k: int) -> torch.Tensor:
    u = torch.rand(k, device=self.device)
    loco = torch.zeros(k, 4, device=self.device)
    loco[:, 3] = 0.75

    # 30% Squat / Stand in place across full height range
    m0 = u < 0.30
    if m0.any():
      c = int(m0.sum().item())
      loco[m0, 3] = torch.empty(c, device=self.device).uniform_(0.46, 0.78)

    # 40% Duck-walk & crouch crab-walk
    m1 = (u >= 0.30) & (u < 0.70)
    if m1.any():
      c = int(m1.sum().item())
      loco[m1, 0] = torch.empty(c, device=self.device).uniform_(-0.40, 0.70)
      loco[m1, 1] = torch.empty(c, device=self.device).uniform_(-0.40, 0.40)
      loco[m1, 2] = torch.empty(c, device=self.device).uniform_(-0.80, 0.80)
      loco[m1, 3] = torch.empty(c, device=self.device).uniform_(0.47, 0.64)

    # 30% Upright agile walk/run/spin
    m2 = u >= 0.70
    if m2.any():
      c = int(m2.sum().item())
      loco[m2, 0] = torch.empty(c, device=self.device).uniform_(-0.70, 1.30)
      loco[m2, 1] = torch.empty(c, device=self.device).uniform_(-0.50, 0.50)
      loco[m2, 2] = torch.empty(c, device=self.device).uniform_(-1.40, 1.40)
      loco[m2, 3] = torch.empty(c, device=self.device).uniform_(0.66, 0.78)
    return loco

  def _sample_arms14d(self, k: int) -> torch.Tensor:
    u = torch.rand(k, device=self.device)
    arms = self.default_arm.unsqueeze(0).repeat(k, 1)

    # 1. General anatomical collision-free workspace (u < 0.35):
    # Left roll >= 0.05 (outward +), Right roll <= -0.05 (outward -) prevents self-collision!
    m_gen = u < 0.35
    if m_gen.any():
      c = int(m_gen.sum().item())
      arms[m_gen, 0] = torch.empty(c, device=self.device).uniform_(-2.1, 0.5)   # L sp
      arms[m_gen, 1] = torch.empty(c, device=self.device).uniform_(0.05, 1.55)  # L sr (outward)
      arms[m_gen, 2] = torch.empty(c, device=self.device).uniform_(-0.9, 0.9)   # L sy
      arms[m_gen, 3] = torch.empty(c, device=self.device).uniform_(-0.2, 1.45)  # L elbow
      arms[m_gen, 4:7] = torch.empty(c, 3, device=self.device).uniform_(-0.7, 0.7)
      arms[m_gen, 7] = torch.empty(c, device=self.device).uniform_(-2.1, 0.5)   # R sp
      arms[m_gen, 8] = torch.empty(c, device=self.device).uniform_(-1.55, -0.05)  # R sr (outward)
      arms[m_gen, 9] = torch.empty(c, device=self.device).uniform_(-0.9, 0.9)   # R sy
      arms[m_gen, 10] = torch.empty(c, device=self.device).uniform_(-0.2, 1.45) # R elbow
      arms[m_gen, 11:14] = torch.empty(c, 3, device=self.device).uniform_(-0.7, 0.7)

    # 2. Bimanual Box / Tray Carry (0.35 <= u < 0.60)
    m_box = (u >= 0.35) & (u < 0.60)
    if m_box.any():
      c = int(m_box.sum().item())
      sp = torch.empty(c, device=self.device).uniform_(-1.25, -0.65)
      sr = torch.empty(c, device=self.device).uniform_(0.08, 0.28)
      el = torch.empty(c, device=self.device).uniform_(0.35, 1.05)
      arms[m_box, 0] = sp; arms[m_box, 1] = sr; arms[m_box, 2] = -0.15; arms[m_box, 3] = el
      arms[m_box, 7] = sp; arms[m_box, 8] = -sr; arms[m_box, 9] = 0.15; arms[m_box, 10] = el

    # 3. Asymmetric High Overhead Wave / Reach (0.60 <= u < 0.85)
    m_wave = (u >= 0.60) & (u < 0.85)
    if m_wave.any():
      c = int(m_wave.sum().item())
      right_side = torch.rand(c, device=self.device) < 0.5
      idx_all = m_wave.nonzero(as_tuple=False).squeeze(-1)
      r_ids = idx_all[right_side]
      l_ids = idx_all[~right_side]
      if r_ids.numel() > 0:
        nr = r_ids.numel()
        arms[r_ids, 7] = torch.empty(nr, device=self.device).uniform_(-2.35, -1.55)
        arms[r_ids, 8] = torch.empty(nr, device=self.device).uniform_(-1.30, -0.35)
        arms[r_ids, 10] = torch.empty(nr, device=self.device).uniform_(0.15, 1.25)
      if l_ids.numel() > 0:
        nl = l_ids.numel()
        arms[l_ids, 0] = torch.empty(nl, device=self.device).uniform_(-2.35, -1.55)
        arms[l_ids, 1] = torch.empty(nl, device=self.device).uniform_(0.35, 1.30)
        arms[l_ids, 3] = torch.empty(nl, device=self.device).uniform_(0.15, 1.25)

    # 4. Wide T-Pose Outstretched Balance (u >= 0.85)
    m_tpose = u >= 0.85
    if m_tpose.any():
      c = int(m_tpose.sum().item())
      sr_w = torch.empty(c, device=self.device).uniform_(1.10, 1.65)
      sp_w = torch.empty(c, device=self.device).uniform_(-0.35, 0.20)
      el_w = torch.empty(c, device=self.device).uniform_(0.0, 0.35)
      arms[m_tpose, 0] = sp_w; arms[m_tpose, 1] = sr_w; arms[m_tpose, 3] = el_w
      arms[m_tpose, 7] = sp_w; arms[m_tpose, 8] = -sr_w; arms[m_tpose, 10] = el_w

    return arms

  def resample(self, mask: torch.Tensor) -> None:
    k = int(mask.sum().item())
    if k == 0:
      return
    is_ref = torch.rand(k, device=self.device) < 0.15
    loco4d = self._sample_lower4d(k)
    arms14d = self._sample_arms14d(k)
    self.is_ref_cmd[mask] = is_ref
    self.held_cmd[mask] = torch.cat([loco4d, arms14d], dim=-1)
    self.steps[mask] = 0

  def current_cmd(self, motion_times: torch.Tensor) -> torch.Tensor:
    ref_cmd = self.ref_table[motion_times]
    return torch.where(self.is_ref_cmd.unsqueeze(-1), ref_cmd, self.held_cmd)

  def step(self, dones: torch.Tensor) -> None:
    self.steps += 1
    need = dones.bool() | (self.steps >= 100)
    if need.any():
      self.resample(need)


def warmstart_18d_critic(critic_18d: nn.Module, sd_4d: dict[str, torch.Tensor], rep_dim: int) -> None:
  """Expand 4D critic first layer (256, rep+4+ctx) -> (256, rep+18+ctx)."""
  own = critic_18d.state_dict()
  for k, v in sd_4d.items():
    if k in own and own[k].shape == v.shape:
      own[k].copy_(v)
    elif k == "0.weight":
      w_new = own["0.weight"]
      w_new.zero_()
      split = rep_dim + 4
      w_new[:, :split].copy_(v[:, :split])
      w_new[:, rep_dim + 18 :].copy_(v[:, split:])
  critic_18d.load_state_dict(own)


def run_train(args) -> None:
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
  env_cfg.terminations["hybrid_18d"] = TerminationTermCfg(func=make_hybrid_4d_termination(n_half))

  env = create_env(env_cfg, args.num_envs, device)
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
  warm_ckpt = args.warmstart_ckpt.expanduser().resolve()
  print(f"[INFO] Surgically warm-starting 18D Loco-Manipulation WBC from 4D ckpt: {warm_ckpt}", flush=True)
  wm.load_bundle(torch.load(warm_ckpt / "world_model.pt", map_location=device))

  obs_dim = wm.representation.proprio_obs_dim(wm.num_actions)
  task_specs = make_locomanip_task_specs(wm.representation, wm.num_goals)
  actor = LocoManip18DMultiEncoderAE(
    obs_dim=obs_dim,
    action_dim=wm.num_actions,
    task_specs=task_specs,
    slot_mix={"motion": 0.5, "velocity": 0.5},
    latent_dim=runner_cfg.latent_dim,
    motion_hidden_dims=runner_cfg.actor_hidden_dims,
    vel_hidden_dims=(512, 256, 256),
    latent_bc_weight=0.04,
    history_length=runner_cfg.history_length,
  ).to(device)
  actor.warmstart_from_4d_actor(torch.load(warm_ckpt / "actor_loco4d.pt", map_location=device))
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
  lm_wm_env = LocoManipWorldModelEnv(
    dynamics=wm.dynamics,
    representation=wm.representation,
    env=env,
    history_length=runner_cfg.history_length,
    termination_softness=runner_cfg.termination_softness,
  )
  for wenv in (motion_wm_env, lm_wm_env):
    wenv.step = torch.compile(wenv.step)
    wenv.reset = torch.compile(wenv.reset)

  critic_m_dim = wm.representation.rep_state_dim + wm.num_goals + wm.sim_context.output_dim
  critic_motion = build_mlp(critic_m_dim, (256, 128), output_dim=1).to(device)
  critic_motion.load_state_dict(torch.load(warm_ckpt / "critic_motion.pt", map_location=device))

  critic_18d_dim = wm.representation.rep_state_dim + 18 + wm.sim_context.output_dim
  critic_18d = build_mlp(critic_18d_dim, (256, 128), output_dim=1).to(device)
  warmstart_18d_critic(
    critic_18d,
    torch.load(warm_ckpt / "critic_loco4d.pt", map_location=device),
    wm.representation.rep_state_dim,
  )

  wm_learner = WorldModelLearner(wm.dynamics, wm.representation, runner_cfg.wm, device=device)
  motion_learner = CoTrain18DPolicyLearner(
    MotionView18D(actor),
    actor.encoders["motion"],
    actor.decoder,
    critic_motion,
    motion_wm_env,
    pol_cfg,
    decoder_lr=args.dec_lr,
    device=device,
  )
  enc_bundle = EncoderWithFFBundle(actor.locomanip_encoder, actor.arm_ff_gain)
  lm_learner = CoTrain18DPolicyLearner(
    LocoManipView18D(actor),
    enc_bundle,
    actor.decoder,
    critic_18d,
    lm_wm_env,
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
  lm_schema = {
    **motion_schema,
    "cmd_18d": FieldSpec(18),
    "is_ref_cmd": FieldSpec(dtype=torch.bool),
  }
  motion_buf = ReplayBuffer(motion_schema, runner_cfg.buffer_size, n_half, device=device)
  lm_buf = ReplayBuffer(lm_schema, runner_cfg.buffer_size, n_half, device=device)

  env.reset()
  motion_cmd = env.unwrapped.command_manager.get_term("motion")
  action_manager = env.unwrapped.action_manager
  robot = env.unwrapped.scene["robot"]

  jumps_start = int(motion_cmd.motion.motion_ends[1].item())
  total_frames = int(motion_cmd.motion.time_step_total)

  def _fix_resets(local_ids: torch.Tensor) -> None:
    if local_ids.numel() == 0:
      return
    global_ids = local_ids + n_half
    k = local_ids.numel()
    new_frames = torch.randint(jumps_start, total_frames, (k,), device=device)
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

    stand_sel = torch.rand(k, device=device) < 0.50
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

  _fix_resets(torch.arange(n_half, device=device))

  seed_sensor = wm.representation.add_proprio_noise(env.get_observations()["actor"].to(device))
  sim_history = seed_sensor.unsqueeze(1).repeat(1, runner_cfg.history_length, 1)
  cmd_sampler = LocoManip18DSampler(n_half, lm_wm_env.ref_cmd18d_table, device)

  should_train = Ratio(
    args.num_envs / runner_cfg.wm.num_batches / runner_cfg.wm.batch_size / runner_cfg.wm.horizon * runner_cfg.replay_ratio
  )

  out_dir = args.output_dir.expanduser().resolve()
  out_dir.mkdir(parents=True, exist_ok=True)
  print(f"[INFO] Starting 18D Loco-Manipulation Co-Training ({args.steps} steps) -> {out_dir}", flush=True)

  recent_arm_mae_deg: list[float] = []
  recent_h_mae_cm: list[float] = []
  wm_keys = tuple(motion_schema.keys())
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
      pad_motion_goal = torch.cat([motion_actor_goal, torch.zeros_like(motion_actor_goal)], dim=0)
      curr_cmd18d = cmd_sampler.current_cmd(motion_times[n_half:])
      pad_cmd18d = torch.cat([torch.zeros_like(curr_cmd18d), curr_cmd18d], dim=0)

      actor.eval()
      actor.set_slot_mix({"motion": 0.5, "velocity": 0.5})
      actions = actor(
        build_actor_obs_td({"motion": pad_motion_goal, "velocity": pad_cmd18d}, sim_history)
      )

      raw_actions = actions.detach().clone()
      prev_action = action_manager.action.clone()
      next_obs, _, dones, extras = env.step(actions)

      held_active = (~cmd_sampler.is_ref_cmd) & (cmd_sampler.steps > 30)
      if held_active.any():
        h_act = robot.data.root_link_pos_w[n_half:, 2]
        q_arm_act = robot.data.joint_pos[n_half:, 15:29]
        recent_h_mae_cm.append(float((h_act[held_active] - curr_cmd18d[held_active, 3]).abs().mean().item() * 100.0))
        arm_deg = float((q_arm_act[held_active] - curr_cmd18d[held_active, 4:18]).abs().mean().item() * (180.0 / math.pi))
        recent_arm_mae_deg.append(arm_deg)

      truncated = extras.get("time_outs", torch.zeros(args.num_envs, dtype=torch.bool, device=device))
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
      lm_buf.insert(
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
            "cmd_18d": cmd_sampler.held_cmd.clone(),
            "is_ref_cmd": cmd_sampler.is_ref_cmd.clone(),
          },
          batch_size=[n_half],
        )
      )

      reset_local = dones[n_half:].bool().nonzero(as_tuple=False).squeeze(-1)
      if reset_local.numel() > 0:
        _fix_resets(reset_local)
        next_obs = env.get_observations()

      next_sensor = wm.representation.add_proprio_noise(next_obs["actor"].to(device))
      shifted = torch.cat([sim_history[:, 1:], next_sensor.unsqueeze(1)], dim=1)
      sim_history = torch.where(dones.bool().view(-1, 1, 1), next_sensor.unsqueeze(1), shifted)
      cmd_sampler.step(dones[n_half:])

    wm_learner.update_normalization(curr_states, raw_actions)

    wm_logs: dict[str, torch.Tensor] = {}
    m_logs: dict[str, torch.Tensor] = {}
    v_logs: dict[str, torch.Tensor] = {}
    for _ in range(should_train(step)):
      if motion_buf.num_transitions < runner_cfg.wm.horizon:
        continue
      wm_batches = []
      for _ in range(runner_cfg.wm.num_batches):
        mb = motion_buf.sample(runner_cfg.wm.horizon, n_half)
        vb = lm_buf.sample(runner_cfg.wm.horizon, n_half).select(*wm_keys)
        wm_batches.append(torch.cat([mb, vb], dim=0))

      m_starts = [sample_start(motion_buf, runner_cfg.history_length, n_half)]
      v_starts = [sample_start(lm_buf, runner_cfg.history_length, n_half)]

      wm_logs = wm_learner.update(wm_batches)
      m_logs = motion_learner.update(m_starts)
      v_logs = lm_learner.update(v_starts)

    if step % 50 == 0 and wm_logs:
      dt_wall = time.time() - t0
      t0 = time.time()
      w_l = float(wm_logs["Loss/state"].item())
      m_r = float(m_logs["Policy/reward"].item())
      v_r = float(v_logs["Policy/reward"].item())
      hmae = sum(recent_h_mae_cm[-50:]) / len(recent_h_mae_cm[-50:]) if recent_h_mae_cm else 0.0
      amae = sum(recent_arm_mae_deg[-50:]) / len(recent_arm_mae_deg[-50:]) if recent_arm_mae_deg else 0.0
      ff_m = float(actor.arm_ff_gain.mean().item())
      print(
        f"[Step {step:4d}/{args.steps-1}] wall={dt_wall:5.1f}s | WM={w_l:.4f} | "
        f"Motion_rew={m_r:.2f} | LM18D_rew={v_r:.2f} | H_MAE={hmae:4.2f}cm | Arm_MAE={amae:4.2f}deg | ff={ff_m:.2f}",
        flush=True,
      )

    if step > 0 and (step % 500 == 0 or step == args.steps - 1):
      torch.save(wm.bundle(), out_dir / "world_model.pt")
      torch.save(actor.state_dict(), out_dir / "actor_locomanip.pt")
      torch.save(critic_motion.state_dict(), out_dir / "critic_motion.pt")
      torch.save(critic_18d.state_dict(), out_dir / "critic_locomanip.pt")
      print(f"[SAVE] Saved 18D Loco-Manipulation checkpoint at step {step} -> {out_dir}", flush=True)

  env.close()


class LocoManipDeployOnnx(nn.Module):
  """Standalone 18D deployment ONNX graph: cat([term_major_history(930), cmd_18d(18)]) -> actions(29)."""

  def __init__(self, actor: LocoManip18DMultiEncoderAE, term_widths: list[int]):
    super().__init__()
    self.obs_normalizer = copy.deepcopy(actor.obs_normalizer)
    self.locomanip_encoder = copy.deepcopy(actor.locomanip_encoder)
    self.decoder = copy.deepcopy(actor.decoder)
    self.register_buffer("cmd_offset", actor.cmd_offset.clone())
    self.register_buffer("cmd_scale", actor.cmd_scale.clone())
    self.register_buffer("default_arm_pos", actor.default_arm_pos.clone())
    self.register_buffer("arm_action_scale", actor.arm_action_scale.clone())
    self.register_buffer("arm_ff_gain", actor.arm_ff_gain.detach().clone())
    self.history_length = actor.history_length
    self.hist_size = actor.history_length * actor.obs_dim
    self.term_widths = term_widths
    self.input_size = self.hist_size + 18

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    history = term_major_to_temporal(
      x[..., : self.hist_size], self.term_widths, self.history_length
    )
    cmd_18d = x[..., self.hist_size :]
    history_n = self.obs_normalizer(history)
    history_flat = history_n.flatten(start_dim=1)
    cmd_n = (cmd_18d - self.cmd_offset) / self.cmd_scale
    z = torch.tanh(self.locomanip_encoder(torch.cat([cmd_n, history_flat], dim=-1)))
    dec_act = self.decoder(torch.cat([z, history_flat], dim=-1))
    arm_ff = self.arm_ff_gain * (cmd_18d[..., 4:18] - self.default_arm_pos) / self.arm_action_scale
    return torch.cat([dec_act[..., :15], dec_act[..., 15:29] + arm_ff], dim=-1)


def make_pose_box_carry() -> list[float]:
  return [
    -0.95, 0.14, -0.15, 0.65, 0.0, 0.0, 0.0,
    -0.95, -0.14, 0.15, 0.65, 0.0, 0.0, 0.0,
  ]


def make_pose_overhead_wave(t: float) -> list[float]:
  wave = 0.42 * math.sin(2.0 * math.pi * 1.6 * t)
  return [
    0.20, 0.25, 0.0, 0.65, 0.0, 0.0, 0.0,
    -2.15, -0.82 + wave, 0.10, 0.65 - 0.35 * wave, 0.0, 0.0, 0.0,
  ]


def make_pose_tpose() -> list[float]:
  return [
    -0.10, 1.48, 0.0, 0.15, 0.0, 0.0, 0.0,
    -0.10, -1.48, 0.0, 0.15, 0.0, 0.0, 0.0,
  ]


def run_c_mujoco_locomanip_episode(
  mjb_path: Path,
  onnx_path: Path,
  duration_s: float,
  cmd_fn,
  payload_kg: float = 0.0,
  record_frames: bool = False,
) -> tuple[dict, list[np.ndarray]]:
  """Run 18D ONNX controller in pure 500Hz C-MuJoCo with optional physical wrist payload mass."""
  mj_model = mujoco.MjModel.from_binary_path(str(mjb_path))
  mj_model.opt.timestep = 0.002

  lw_id = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_BODY, "robot/left_wrist_yaw_link")
  rw_id = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_BODY, "robot/right_wrist_yaw_link")
  orig_lw_mass = float(mj_model.body_mass[lw_id])
  orig_rw_mass = float(mj_model.body_mass[rw_id])

  if payload_kg > 0.0:
    mj_model.body_mass[lw_id] = orig_lw_mass + 0.5 * payload_kg
    mj_model.body_mass[rw_id] = orig_rw_mass + 0.5 * payload_kg

  proto = onnx.load(str(onnx_path))
  meta = {p.key: p.value for p in proto.metadata_props}
  joint_names = [s.strip() for s in meta["joint_names"].split(",")]
  default_jpos = np.array([float(x) for x in meta["default_joint_pos"].split(",")], dtype=np.float32)
  action_scale = np.array([float(x) for x in meta["action_scale"].split(",")], dtype=np.float32)
  sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])

  act_map = {mj_model.actuator(i).name.split("/")[-1]: i for i in range(mj_model.nu)}
  jnt_map = {mj_model.joint(i).name.split("/")[-1]: i for i in range(1, mj_model.njnt)}
  qpos_idx = np.array([int(mj_model.jnt_qposadr[jnt_map[n]]) for n in joint_names], dtype=np.int32)
  qvel_idx = np.array([int(mj_model.jnt_dofadr[jnt_map[n]]) for n in joint_names], dtype=np.int32)
  ctrl_idx = np.array([act_map[n] for n in joint_names], dtype=np.int32)

  pelvis_id = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_BODY, "robot/pelvis")
  imu_sid = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_SENSOR, "robot/imu_ang_vel")
  imu_adr = int(mj_model.sensor_adr[imu_sid])

  mj_data = mujoco.MjData(mj_model)
  mujoco.mj_resetData(mj_model, mj_data)
  mj_data.qpos[0:3] = [0.0, 0.0, 0.76]
  mj_data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
  mj_data.qpos[qpos_idx] = default_jpos
  mj_data.ctrl[ctrl_idx] = default_jpos
  mujoco.mj_setConst(mj_model, mj_data)
  mujoco.mj_forward(mj_model, mj_data)

  def read_s():
    rot = mj_data.xmat[pelvis_id].reshape(3, 3)
    pg = (rot.T @ np.array([0.0, 0.0, -1.0])).astype(np.float32)
    av = mj_data.sensordata[imu_adr : imu_adr + 3].astype(np.float32)
    jp = mj_data.qpos[qpos_idx].astype(np.float32) - default_jpos
    jv = mj_data.qvel[qvel_idx].astype(np.float32)
    return pg, av, jp, jv

  g0, w0, jp0, jv0 = read_s()
  buf_g = np.repeat(g0[None, :], 10, axis=0)
  buf_w = np.repeat(w0[None, :], 10, axis=0)
  buf_jp = np.repeat(jp0[None, :], 10, axis=0)
  buf_jv = np.repeat(jv0[None, :], 10, axis=0)
  buf_a = np.zeros((10, 29), dtype=np.float32)
  last_a = np.zeros(29, dtype=np.float32)

  renderer = mujoco.Renderer(mj_model, height=480, width=768) if record_frames else None
  cam = mujoco.MjvCamera()
  cam.type = mujoco.mjtCamera.mjCAMERA_FREE
  cam.distance = 2.55
  cam.elevation = -15.0
  cam.azimuth = 135.0

  font_title = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 16)
  font_sub = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 14)
  font_body = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 13)

  frames: list[np.ndarray] = []
  survived = True
  fall_t = duration_s
  n_steps = int(round(duration_s / 0.02))
  trace = {
    "t": [],
    "vx": [],
    "vy": [],
    "wz": [],
    "h": [],
    "h_cmd": [],
    "arm_mae_deg": [],
    "pitch_deg": [],
  }

  for step in range(n_steps):
    t = step * 0.02
    cmd_18, stage_label, active_box_kg = cmd_fn(t)

    cmd_arr = np.asarray(cmd_18, dtype=np.float32)
    g, w, jp, jv = read_s()
    buf_g = np.roll(buf_g, -1, axis=0); buf_g[-1] = g
    buf_w = np.roll(buf_w, -1, axis=0); buf_w[-1] = w
    buf_jp = np.roll(buf_jp, -1, axis=0); buf_jp[-1] = jp
    buf_jv = np.roll(buf_jv, -1, axis=0); buf_jv[-1] = jv
    buf_a = np.roll(buf_a, -1, axis=0); buf_a[-1] = last_a

    obs_in = np.concatenate(
      [buf_g.reshape(-1), buf_w.reshape(-1), buf_jp.reshape(-1), buf_jv.reshape(-1), buf_a.reshape(-1), cmd_arr]
    )[None, :]
    raw_a = sess.run(["actions"], {"obs": obs_in})[0][0].astype(np.float32)
    last_a = raw_a.copy()

    q_sp = default_jpos + action_scale * raw_a
    mj_data.ctrl[ctrl_idx] = np.clip(
      q_sp, mj_model.actuator_ctrlrange[ctrl_idx, 0], mj_model.actuator_ctrlrange[ctrl_idx, 1]
    )

    # Apply dynamic handheld cargo weight cleanly via external wrist downward gravity forces (-0.5 * m * g)!
    dyn_f_z = -0.5 * active_box_kg * 9.81 if (record_frames and active_box_kg > 0.0) else 0.0
    for _ in range(10):
      mj_data.xfrc_applied[lw_id, 2] = dyn_f_z
      mj_data.xfrc_applied[rw_id, 2] = dyn_f_z
      mujoco.mj_step(mj_model, mj_data)
    mj_data.xfrc_applied[lw_id, :] = 0.0
    mj_data.xfrc_applied[rw_id, :] = 0.0

    h_pelvis = float(mj_data.xpos[pelvis_id, 2])
    rot_p = mj_data.xmat[pelvis_id].reshape(3, 3)
    u_z = -float(rot_p[2, 2])
    pitch_deg = math.degrees(math.asin(float(np.clip(-rot_p[2, 0], -1.0, 1.0))))

    q = mj_data.qpos[3:7]
    yaw = math.atan2(2.0 * (q[0] * q[3] + q[1] * q[2]), 1.0 - 2.0 * (q[2] ** 2 + q[3] ** 2))
    c_y, s_y = math.cos(yaw), math.sin(yaw)
    vx_h = float(c_y * mj_data.qvel[0] + s_y * mj_data.qvel[1])
    vy_h = float(-s_y * mj_data.qvel[0] + c_y * mj_data.qvel[1])
    wz = float(mj_data.sensordata[imu_adr + 2])

    q_arm_now = mj_data.qpos[qpos_idx[15:29]]
    arm_mae_deg = float(np.mean(np.abs(q_arm_now - cmd_arr[4:18])) * (180.0 / math.pi))

    trace["t"].append(round(t, 3))
    trace["vx"].append(round(vx_h, 4))
    trace["vy"].append(round(vy_h, 4))
    trace["wz"].append(round(wz, 4))
    trace["h"].append(round(h_pelvis, 4))
    trace["h_cmd"].append(round(float(cmd_arr[3]), 4))
    trace["arm_mae_deg"].append(round(arm_mae_deg, 2))
    trace["pitch_deg"].append(round(pitch_deg, 2))

    if (h_pelvis < 0.26) or ((1.0 + u_z) > 0.70):
      survived = False
      fall_t = round(t, 3)
      if not record_frames:
        break

    if renderer is not None and step % 2 == 0:
      p_pos = mj_data.xpos[pelvis_id]
      cam.lookat[:] = [p_pos[0], p_pos[1], 0.74]
      renderer.update_scene(mj_data, camera=cam)

      # Render golden 3D cargo crate held between left & right hands when active_box_kg > 0!
      if active_box_kg > 0.0 and renderer.scene.ngeom < renderer.scene.maxgeom:
        p_lw = mj_data.xpos[lw_id]
        p_rw = mj_data.xpos[rw_id]
        box_center = 0.5 * (p_lw + p_rw) + rot_p @ np.array([0.06, 0.0, 0.02])
        g_box = renderer.scene.geoms[renderer.scene.ngeom]
        mujoco.mjv_initGeom(
          g_box,
          mujoco.mjtGeom.mjGEOM_BOX,
          np.array([0.13, 0.16, 0.11], dtype=np.float64),
          box_center,
          rot_p.flatten(),
          np.array([0.96, 0.68, 0.14, 0.94], dtype=np.float32),
        )
        renderer.scene.ngeom += 1

      img = renderer.render()
      pil = Image.fromarray(img).convert("RGBA")
      ov = Image.new("RGBA", pil.size, (0, 0, 0, 0))
      draw = ImageDraw.Draw(ov)
      draw.rounded_rectangle([(12, 10), (520, 138)], radius=10, fill=(12, 16, 26, 208), outline=(120, 210, 255, 185), width=1)
      draw.text((22, 16), "18D Decoupled Loco-Manipulation WBC (4D Base + 14D Arms)", font=font_title, fill=(255, 255, 255, 255))
      draw.text((22, 40), stage_label, font=font_sub, fill=(115, 230, 255, 255))
      draw.text(
        (22, 64),
        f"14-DoF Arm MAE: {arm_mae_deg:4.1f} deg  |  Pelvis Z: {h_pelvis:.2f}m (cmd {cmd_arr[3]:.2f}m)",
        font=font_body,
        fill=(255, 220, 105, 255),
      )
      load_txt = f"Box Load: {active_box_kg:.1f} kg" if active_box_kg > 0 else "Box Load: 0.0 kg"
      draw.text(
        (22, 86),
        f"Base [vx,vy,wz]: [{vx_h:+.2f}, {vy_h:+.2f}, {wz:+.2f}]  |  {load_txt}",
        font=font_body,
        fill=(115, 245, 165, 255),
      )
      draw.text(
        (22, 108),
        f"Time: {t:4.1f}s / 10.0s  |  500Hz CPU C-MuJoCo + ONNXRuntime",
        font=font_body,
        fill=(210, 215, 230, 255),
      )
      frames.append(np.array(Image.alpha_composite(pil, ov).convert("RGB")))

  if renderer is not None:
    renderer.close()

  res = {
    "survived": survived,
    "fall_time_s": fall_t,
    "steady_vx": round(float(np.mean(trace["vx"][-50:])), 4),
    "steady_vy": round(float(np.mean(trace["vy"][-50:])), 4),
    "steady_wz": round(float(np.mean(trace["wz"][-50:])), 4),
    "steady_h": round(float(np.mean(trace["h"][-50:])), 4),
    "mean_arm_mae_deg": round(float(np.mean(trace["arm_mae_deg"][-75:])), 2),
    "mean_pitch_deg": round(float(np.mean(trace["pitch_deg"][-50:])), 2),
    "trace": trace,
  }
  return res, frames


def run_eval(args) -> None:
  repo_root = Path(__file__).resolve().parent
  ckpt_dir = args.output_dir.expanduser().resolve()
  device = "cuda:0" if torch.cuda.is_available() else "cpu"
  motions_files = sorted(glob.glob(os.path.expanduser(args.motions)))

  # 1. Load 18D Actor & Export Standalone 18D ONNX (`policy_locomanip_g1.onnx`, 948 -> 29)
  cfg = load_env_cfg("SuperMimic-MaxCoord-G1", play=True)
  cfg.scene.num_envs = 1
  cfg.observations["actor"].enable_corruption = False
  cfg.terminations.pop("anchor_pos", None)
  cfg.terminations.pop("anchor_ori", None)
  cfg.commands["motion"].motion_file = [motions_files[0]]  # dance1_subject1 for arm teleop!
  env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg=cfg, device=device))

  runner = SuperMimicRunnerCfg(representation="maxcoord", actor_obs="proprio", history_length=10)
  wm = build_world_model(runner, env, device)
  wm.load_bundle(torch.load(ckpt_dir / "world_model.pt", map_location=device))

  obs_dim = wm.representation.proprio_obs_dim(wm.num_actions)
  specs = make_locomanip_task_specs(wm.representation, wm.num_goals)
  actor = LocoManip18DMultiEncoderAE(
    obs_dim=obs_dim,
    action_dim=wm.num_actions,
    task_specs=specs,
    slot_mix={"motion": 0.0, "velocity": 1.0},
    history_length=10,
  ).to(device)
  actor.load_state_dict(torch.load(ckpt_dir / "actor_locomanip.pt", map_location=device))
  actor.eval()

  onnx_dir = repo_root / "results/onnx"
  onnx_dir.mkdir(parents=True, exist_ok=True)
  onnx_18d_path = onnx_dir / "policy_locomanip_g1.onnx"

  term_widths = wm.representation.proprio_term_widths(wm.num_actions)
  wrapper = LocoManipDeployOnnx(actor, term_widths).cpu().eval()
  sample = torch.randn(1, wrapper.input_size)
  torch.onnx.export(
    wrapper,
    (sample,),
    str(onnx_18d_path),
    export_params=True,
    opset_version=18,
    input_names=["obs"],
    output_names=["actions"],
    dynamic_axes={},
    dynamo=False,
  )
  meta = get_base_metadata(env.unwrapped, "supermimic_locomanip_18d_wbc")
  actor_terms = list(meta["observation_names"])
  meta["observation_names"] = actor_terms + ["command_18d"]
  meta["command_names"] = ["loco4d_and_arms14d"]
  meta["observation_history_lengths"] = [10] * len(actor_terms) + [1]
  attach_metadata_to_onnx(str(onnx_18d_path), meta)

  dance_arms_np = env.unwrapped.command_manager.get_term("motion").motion.joint_pos[:, 15:29].cpu().numpy()
  env.close()

  mjb_path = repo_root / "results/sim2sim/g1_deploy_scene.mjb"

  print("=== [1/4] Evaluating 4 Decoupled Upper-Lower Body Scenarios in 500Hz C-MuJoCo ===", flush=True)
  scenarios = {
    "Wave + Crouch Crab-Walk": lambda t: ([0.0, 0.28, 0.0, 0.52, *make_pose_overhead_wave(t)], "", 0.0),
    "Box-Carry + Duck-Walk": lambda t: ([0.45, 0.0, 0.0, 0.52, *make_pose_box_carry()], "", 0.0),
    "Wide T-Pose + Spin": lambda t: ([0.0, 0.0, 0.80, 0.74, *make_pose_tpose()], "", 0.0),
    "Dance Arms + Walk": lambda t: (
      [0.50, 0.0, 0.0, 0.72, *dance_arms_np[min(int(t * 50) + 120, len(dance_arms_np) - 1)].tolist()],
      "",
      0.0,
    ),
  }
  scen_res = {}
  wave_trace = None
  for s_name, s_fn in scenarios.items():
    r, _ = run_c_mujoco_locomanip_episode(mjb_path, onnx_18d_path, 5.0, s_fn, payload_kg=0.0)
    if s_name == "Wave + Crouch Crab-Walk":
      wave_trace = r["trace"]
    scen_res[s_name] = {k: v for k, v in r.items() if k != "trace"}
    print(f"  {s_name:25s}: {scen_res[s_name]}", flush=True)

  print("=== [2/4] Handheld Cargo Box Payload Sweep (0 ~ 8 kg on Wrists while Walking + Squatting) ===", flush=True)
  payload_masses = [0.0, 2.0, 4.0, 6.0, 8.0]
  payload_res = {}
  for m_kg in payload_masses:
    r, _ = run_c_mujoco_locomanip_episode(
      mjb_path,
      onnx_18d_path,
      5.0,
      lambda t: ([0.40, 0.0, 0.0, 0.62 if t < 2.5 else 0.52, *make_pose_box_carry()], "", m_kg),
      payload_kg=m_kg,
    )
    payload_res[f"{m_kg:.1f}kg"] = {k: v for k, v in r.items() if k != "trace"}
    print(f"  Payload {m_kg:3.1f} kg: {payload_res[f'{m_kg:.1f}kg']}", flush=True)

  print("=== [3/4] Recording 10s Decoupled Loco-Manipulation Showcase GIF ===", flush=True)

  def showcase_choreography(t: float):
    if t < 3.4:
      return (
        [0.0, 0.30, 0.0, 0.52, *make_pose_overhead_wave(t)],
        "1/3 Deep-Crouch Crab-Walk (0.52m) + Overhead Hand Wave!",
        0.0,
      )
    elif t < 7.0:
      h_target = 0.70 if t < 5.0 else 0.50
      return (
        [0.42, 0.0, 0.0, h_target, *make_pose_box_carry()],
        f"2/3 Carry 4.0kg Cargo Crate + Squat-Walk (h={h_target:.2f}m)",
        4.0,
      )
    else:
      return (
        [0.0, 0.0, 0.85 if t < 9.2 else 0.0, 0.74, *make_pose_tpose()],
        "3/3 Wide Outstretched T-Pose + In-Place Spin!",
        0.0,
      )

  showcase_stats, frames = run_c_mujoco_locomanip_episode(
    mjb_path, onnx_18d_path, 10.0, showcase_choreography, record_frames=True
  )
  gif_dir = repo_root / "results/gifs"
  gif_dir.mkdir(parents=True, exist_ok=True)
  out_mp4 = gif_dir / "locomanip_upper_lower_decoupled.mp4"
  out_gif = gif_dir / "locomanip_upper_lower_decoupled.gif"
  imageio.mimsave(str(out_mp4), frames, fps=25, quality=8, macro_block_size=16)

  resized = [Image.fromarray(f).resize((500, 312), Image.Resampling.LANCZOS) for f in frames]
  pal = resized[110].quantize(colors=54, method=Image.Quantize.FASTOCTREE)
  q_frames = [im.quantize(palette=pal, dither=Image.Dither.NONE) for im in resized]
  q_frames[0].save(str(out_gif), save_all=True, append_images=q_frames[1:], duration=40, loop=0, optimize=True)
  gif_mb = round(out_gif.stat().st_size / (1024 * 1024), 2)

  print("=== [4/4] Plotting 4-Panel Loco-Manipulation Benchmark Figure ===", flush=True)
  out_dir = repo_root / "results/locomanip"
  out_dir.mkdir(parents=True, exist_ok=True)
  fig, axes = plt.subplots(2, 2, figsize=(13.8, 8.6))

  # Panel A: 14-DoF Arm Tracking Error (deg) Across 4 Coupled Locomotion Modes
  ax = axes[0, 0]
  s_keys = list(scen_res.keys())
  arm_errs = [scen_res[k]["mean_arm_mae_deg"] for k in s_keys]
  bars = ax.bar(s_keys, arm_errs, color=["#4c78a8", "#f58518", "#54a24b", "#b279a2"], width=0.5)
  for b, val in zip(bars, arm_errs):
    ax.text(b.get_x() + b.get_width() / 2, val + 0.3, f"{val:.1f}°", ha="center", fontweight="bold", fontsize=9)
  ax.set_xticks(range(len(s_keys)), s_keys, rotation=10, fontsize=8.5)
  ax.set_ylim(0, max(arm_errs) * 1.28 + 2.0)
  ax.set_ylabel("Mean 14-DoF Arm Tracking MAE (deg)")
  ax.set_title("A. 14-DoF Upper-Body Tracking Precision During Agile Lower-Body Gaits")
  ax.grid(axis="y", alpha=0.25)

  # Panel B: Simultaneous Crouch Crab-Walk + Overhead Wave Time Series
  ax = axes[0, 1]
  ax.plot(wave_trace["t"], wave_trace["vy"], color="#2ca02c", lw=2.0, label="Actual Lateral vy (cmd +0.28 m/s)")
  ax.plot(wave_trace["t"], wave_trace["h"], color="#1f77b4", lw=2.0, label="Actual Pelvis Height Z (cmd 0.52 m)")
  ax.axhline(0.28, color="#2ca02c", ls="--", lw=1.2, alpha=0.7)
  ax.axhline(0.52, color="#1f77b4", ls=":", lw=1.4, alpha=0.8)
  ax2 = ax.twinx()
  ax2.plot(wave_trace["t"], wave_trace["arm_mae_deg"], color="#e45756", lw=1.6, alpha=0.85, label="Dynamic Wave Arm MAE (deg)")
  ax2.set_ylabel("14-DoF Arm Dynamic MAE (deg)", color="#e45756")
  ax2.set_ylim(0, max(wave_trace["arm_mae_deg"]) * 1.4 + 3)
  ax.set_xlabel("Time (s)")
  ax.set_ylabel("Velocity (m/s) / Pelvis Height (m)")
  ax.set_title("B. Decoupled Crouch Crab-Walk (0.52m) + 1.6Hz Overhead Wave")
  ax.grid(alpha=0.25)
  ax.legend(loc="lower right", fontsize=8)

  # Panel C: Handheld Payload Sweep (0 ~ 8 kg) — Adaptive Torso Counter-Pitch & Survival
  ax = axes[1, 0]
  p_keys = list(payload_res.keys())
  pitches = [payload_res[k]["mean_pitch_deg"] for k in p_keys]
  arm_p_err = [payload_res[k]["mean_arm_mae_deg"] for k in p_keys]
  cols = ["#54a24b" if payload_res[k]["survived"] else "#d62728" for k in p_keys]
  b3 = ax.bar(p_keys, arm_p_err, color=cols, width=0.48, label="Arm Hold MAE Under Load (deg)")
  for b, k in zip(b3, p_keys):
    tag = "OK" if payload_res[k]["survived"] else f"FALL @{payload_res[k]['fall_time_s']}s"
    ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.4, f"{tag}\n({arm_p_err[p_keys.index(k)]:.1f}°)", ha="center", fontsize=8, fontweight="bold")
  ax_p = ax.twinx()
  ax_p.plot(p_keys, pitches, color="darkorange", marker="o", lw=2.0, label="Pelvis Pitch Compensation (deg)")
  ax_p.set_ylabel("Pelvis Counter-Pitch Angle (deg)", color="darkorange")
  ax.set_ylim(0, max(arm_p_err) * 1.35 + 3)
  ax.set_xlabel("Handheld Forward Cargo Mass Attached to Wrists (kg)")
  ax.set_ylabel("14-DoF Arm Hold MAE (deg)")
  ax.set_title("C. Unseen Forward Payload Carry (0~8 kg) During Squat-Walking")
  ax.grid(axis="y", alpha=0.25)
  ax.legend(loc="upper left", fontsize=8)

  # Panel D: Showcase 10s Multi-Stage Trajectory (Pelvis Height + Arm Tracking)
  ax = axes[1, 1]
  st = showcase_stats["trace"]
  ax.axvspan(3.4, 7.0, color="gold", alpha=0.16, label="4.0 kg Cargo Box Carry Window")
  ax.plot(st["t"], st["h_cmd"], color="gray", ls="--", lw=1.6, label="Commanded Pelvis Z (m)")
  ax.plot(st["t"], st["h"], color="#1f77b4", lw=2.2, label="Actual Pelvis Z (m)")
  ax.set_xlabel("Time (s)")
  ax.set_ylabel("Pelvis Height Z (m)")
  ax.set_ylim(0.40, 0.86)
  ax.set_title("D. 10s Continuous Choreographed Teleop (Wave -> 4kg Squat-Carry -> T-Spin)")
  ax.grid(alpha=0.25)
  ax.legend(loc="lower right", fontsize=8)

  fig.suptitle(
    "Optimization 1: 18D Upper-Lower Body Decoupled Loco-Manipulation WBC (Unitree G1)",
    fontsize=13,
    fontweight="bold",
    y=0.995,
  )
  fig.tight_layout()
  fig.savefig(out_dir / "locomanip_benchmark.png", dpi=180)
  plt.close(fig)

  report = {
    "onnx_file": "results/onnx/policy_locomanip_g1.onnx",
    "onnx_input_dim": wrapper.input_size,
    "learned_arm_ff_gain_mean": round(float(actor.arm_ff_gain.mean().item()), 4),
    "coupled_scenarios_500hz_c_mujoco": scen_res,
    "handheld_payload_sweep_0_to_8kg": payload_res,
    "showcase_10s_survived": showcase_stats["survived"],
    "showcase_gif": "results/gifs/locomanip_upper_lower_decoupled.gif",
    "showcase_gif_mb": gif_mb,
  }
  (out_dir / "locomanip_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
  print("\n=== 18D LOCO-MANIPULATION SUITE COMPLETE ===", flush=True)
  print(json.dumps(report, indent=2), flush=True)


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
    default=Path("logs/SuperMimic-MaxCoord-G1/locomanip_g1"),
  )
  parser.add_argument("--steps", type=int, default=1501)
  parser.add_argument("--num-envs", type=int, default=512)
  parser.add_argument("--replay-ratio", type=int, default=32)
  parser.add_argument("--enc-lr", type=float, default=2.5e-4)
  parser.add_argument("--dec-lr", type=float, default=5e-5)
  args = parser.parse_args()

  if args.mode == "train":
    run_train(args)
  else:
    run_eval(args)


if __name__ == "__main__":
  main()
