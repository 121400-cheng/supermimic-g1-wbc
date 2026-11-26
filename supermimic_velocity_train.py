"""Fine-tune the local SuperMimic checkpoint with motion and velocity slots."""

import argparse
import os
from pathlib import Path

import torch
from mjlab.tasks.registry import load_env_cfg

import supermimic.tasks  # noqa: F401
from supermimic.runners.supermimic_runner import SuperMimicRunner, SuperMimicRunnerCfg
from supermimic.scripts.train_utils import create_env, setup_device


class WarmStartRunner(SuperMimicRunner):
    def __init__(self, *args, checkpoint, **kwargs):
        self.checkpoint = checkpoint
        super().__init__(*args, **kwargs)

    def _init_common(self):
        super()._init_common()
        self._wm.load_bundle(torch.load(self.checkpoint / "world_model.pt", map_location=self.device))

    def _init_policy(self):
        super()._init_policy()
        self.policy_learner.actor.load_state_dict(
            torch.load(self.checkpoint / "actor.pt", map_location=self.device)
        )
        self.policy_learner.critic.load_state_dict(
            torch.load(self.checkpoint / "critic.pt", map_location=self.device)
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--motion", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=1500)
    parser.add_argument("--batch-size", type=int, default=512)
    args = parser.parse_args()
    if args.steps <= 0 or args.batch_size < 128 or args.batch_size % 2:
        parser.error("Use positive --steps and an even --batch-size of at least 128")
    os.environ["WANDB_MODE"] = "offline"
    torch.manual_seed(43)
    device = setup_device("cuda:0")
    task_id = "SuperMimic-MaxCoord-G1"
    runner_cfg = SuperMimicRunnerCfg(
        representation="maxcoord",
        actor_obs="proprio",
        history_length=10,
        slot_mix={"motion": 0.5, "velocity": 0.5},
        max_iterations=args.steps + 1,
        replay_ratio=32,
        save_interval=500 if args.steps % 500 == 0 else args.steps,
        log_interval=50,
        run_name="walk_velocity_warm_start",
    )
    runner_cfg.wm.batch_size = args.batch_size
    runner_cfg.policy.batch_size = args.batch_size
    runner_cfg.policy.lr = 1e-4
    env_cfg = load_env_cfg(task_id, play=False)
    motion_cfg = env_cfg.commands["motion"]
    motion_cfg.motion_file = str(args.motion.resolve())
    motion_cfg.sampling_mode = "external"
    env = create_env(env_cfg, args.batch_size, device)
    runner = WarmStartRunner(
        env=env,
        cfg=runner_cfg,
        task_id=task_id,
        registry_name=None,
        device=device,
        checkpoint=args.checkpoint.resolve(),
    )
    runner.run()


if __name__ == "__main__":
    main()
