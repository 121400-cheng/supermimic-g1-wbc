"""Play a locally saved SuperMimic checkpoint (supports both standard actor.pt and RL actor_rl_vel.pt)."""

from __future__ import annotations

import glob
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import mjlab.tasks  # noqa: F401
import torch
import tyro
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import list_tasks, load_env_cfg
from mjlab.tasks.tracking.mdp import MotionCommandCfg
from mjlab.utils.torch import configure_torch_backends

import supermimic.tasks  # noqa: F401
from supermimic.runners.run_config import check_representation_matches
from supermimic.runners.supermimic_runner import (
  SuperMimicRunnerCfg,
  build_actor,
  build_world_model,
)
from supermimic.scripts.viewers import (
  SuperMimicNativeViewer,
  SuperMimicViserViewer,
  create_wm_vis_model,
)


@dataclass
class LocalPlayConfig:
  checkpoint_dir: str
  motion_file: str
  runner: SuperMimicRunnerCfg = field(default_factory=SuperMimicRunnerCfg)
  initial_task: Literal["motion", "velocity"] = "motion"
  variant: Literal["auto", "base", "rl_vel", "loco4d", "locomanip"] = "auto"
  device: str | None = None
  num_steps_rollout: int = 32
  viewer: Literal["auto", "native", "viser"] = "viser"


def play_local(task_id: str, cfg: LocalPlayConfig) -> None:
  configure_torch_backends()
  device = cfg.device or ("cuda:0" if torch.cuda.is_available() else "cpu")

  if "MaxCoord" in task_id and cfg.runner.representation == "gencoord":
    cfg.runner.representation = "maxcoord"
  check_representation_matches(task_id, cfg.runner.representation)

  print(f"[INFO] Loading environment: {task_id}")
  env_cfg = load_env_cfg(task_id, play=True)
  env_cfg.scene.num_envs = 1
  env_cfg.observations["actor"].enable_corruption = True
  ckpt = Path(os.path.expanduser(cfg.checkpoint_dir))
  locomanip_ckpt = ckpt / "actor_locomanip.pt"
  loco4d_ckpt = ckpt / "actor_loco4d.pt"
  rl_vel_ckpt = ckpt / "actor_rl_vel.pt"
  if cfg.initial_task == "velocity" or rl_vel_ckpt.exists() or loco4d_ckpt.exists() or locomanip_ckpt.exists():
    env_cfg.terminations.pop("anchor_pos", None)
    env_cfg.terminations.pop("anchor_ori", None)

  command_term = env_cfg.commands["motion"]
  assert isinstance(command_term, MotionCommandCfg)
  expanded = os.path.expanduser(cfg.motion_file)
  files = (
    sorted(glob.glob(expanded))
    if any(c in expanded for c in "*?[]")
    else [expanded]
  )
  if not files:
    raise ValueError(f"No motion files matched: {cfg.motion_file}")
  command_term.motion_file = files
  motion_names = [Path(f).stem for f in files]

  env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg=env_cfg, device=device))

  wm = build_world_model(cfg.runner, env, device)
  print(f"[INFO] Loading local checkpoint from: {ckpt}")
  wm.load_bundle(torch.load(ckpt / "world_model.pt", map_location=device))
  wm.dynamics.eval()

  chosen_variant = cfg.variant
  if chosen_variant == "auto":
    if locomanip_ckpt.exists():
      chosen_variant = "locomanip"
    elif loco4d_ckpt.exists():
      chosen_variant = "loco4d"
    elif rl_vel_ckpt.exists():
      chosen_variant = "rl_vel"
    else:
      chosen_variant = "base"

  if chosen_variant == "locomanip":
    repo_dir = str(Path(__file__).resolve().parent)
    if repo_dir not in sys.path:
      sys.path.insert(0, repo_dir)
    from locomanip_wbc import LocoManip18DMultiEncoderAE, make_locomanip_task_specs

    print("[INFO] Loading 18D Loco-Manipulation checkpoint (actor_locomanip.pt)!")
    obs_dim = wm.representation.proprio_obs_dim(wm.num_actions)
    specs = make_locomanip_task_specs(wm.representation, wm.num_goals)
    init_mix = {"motion": 0.0, "velocity": 1.0} if cfg.initial_task == "velocity" else {"motion": 1.0, "velocity": 0.0}
    actor = LocoManip18DMultiEncoderAE(
      obs_dim=obs_dim,
      action_dim=wm.num_actions,
      task_specs=specs,
      slot_mix=init_mix,
      latent_dim=cfg.runner.latent_dim,
      motion_hidden_dims=cfg.runner.actor_hidden_dims,
      history_length=cfg.runner.history_length,
    ).to(device)
    actor.load_state_dict(torch.load(locomanip_ckpt, map_location=device))
  elif chosen_variant == "loco4d":
    repo_dir = str(Path(__file__).resolve().parent)
    if repo_dir not in sys.path:
      sys.path.insert(0, repo_dir)
    from loco4d_wbc import Loco4DMultiEncoderAE, make_loco4d_task_specs

    print("[INFO] Loading 4D / Unified Flagship checkpoint (actor_loco4d.pt)!")
    obs_dim = wm.representation.proprio_obs_dim(wm.num_actions)
    specs = make_loco4d_task_specs(wm.representation, wm.num_goals)
    init_mix = {"motion": 0.0, "velocity": 1.0} if cfg.initial_task == "velocity" else {"motion": 1.0, "velocity": 0.0}
    actor = Loco4DMultiEncoderAE(
      obs_dim=obs_dim,
      action_dim=wm.num_actions,
      task_specs=specs,
      slot_mix=init_mix,
      latent_dim=cfg.runner.latent_dim,
      motion_hidden_dims=cfg.runner.actor_hidden_dims,
      history_length=cfg.runner.history_length,
    ).to(device)
    actor.load_state_dict(torch.load(loco4d_ckpt, map_location=device))
  elif chosen_variant == "rl_vel":
    repo_dir = str(Path(__file__).resolve().parent)
    if repo_dir not in sys.path:
      sys.path.insert(0, repo_dir)
    from rl_velocity import RLVelocityMultiEncoderAE, make_rl_velocity_task_specs

    print("[INFO] Loading RL Velocity checkpoint (actor_rl_vel.pt)!")
    obs_dim = wm.representation.proprio_obs_dim(wm.num_actions)
    specs = make_rl_velocity_task_specs(wm.representation, wm.num_goals)
    init_mix = {"motion": 0.0, "velocity": 1.0} if cfg.initial_task == "velocity" else {"motion": 1.0, "velocity": 0.0}
    actor = RLVelocityMultiEncoderAE(
      obs_dim=obs_dim,
      action_dim=wm.num_actions,
      task_specs=specs,
      slot_mix=init_mix,
      latent_dim=cfg.runner.latent_dim,
      motion_hidden_dims=cfg.runner.actor_hidden_dims,
      history_length=cfg.runner.history_length,
    ).to(device)
    actor.load_state_dict(torch.load(rl_vel_ckpt, map_location=device))
  else:
    actor = build_actor(cfg.runner, wm, device)
    actor.load_state_dict(torch.load(ckpt / "actor.pt", map_location=device))
  actor.eval()

  wm_vis_model = create_wm_vis_model(env.unwrapped.sim.mj_model)

  if cfg.viewer == "auto":
    has_display = bool(
      os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")
    )
    resolved = "native" if has_display else "viser"
  else:
    resolved = cfg.viewer
  print(f"[INFO] Starting viewer: {resolved}")

  if resolved == "native":
    SuperMimicNativeViewer(
      env=env,
      actor=actor,
      dynamics=wm.dynamics,
      representation=wm.representation,
      wm_vis_model=wm_vis_model,
      num_steps_rollout=cfg.num_steps_rollout,
      sim_context=wm.sim_context,
      task_specs=actor.task_specs,
      initial_task=cfg.initial_task,
    ).run()
  else:
    SuperMimicViserViewer(
      env=env,
      actor=actor,
      dynamics=wm.dynamics,
      representation=wm.representation,
      wm_vis_model=wm_vis_model,
      num_steps_rollout=cfg.num_steps_rollout,
      motion_names=motion_names,
      sim_context=wm.sim_context,
      task_specs=actor.task_specs,
      initial_task=cfg.initial_task,
    ).run()

  env.close()


def main() -> None:
  all_tasks = list_tasks()
  chosen_task, remaining_args = tyro.cli(
    tyro.extras.literal_type_from_choices(all_tasks),
    add_help=False,
    return_unknown_args=True,
    config=mjlab.TYRO_FLAGS,
  )
  args = tyro.cli(LocalPlayConfig, args=remaining_args, config=mjlab.TYRO_FLAGS)
  play_local(chosen_task, args)


if __name__ == "__main__":
  main()
