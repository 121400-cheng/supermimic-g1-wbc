"""Export only recorded PPO boundaries with full precision deployment metadata."""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import tempfile
from pathlib import Path

from tools.export_aligned import export_aligned

PAIRS = {"control_s1": ("course", 6719), "ascent_s1": ("support", 6719),
         "control_s2": ("course", 8723), "ascent_s2": ("support", 8723)}
ACTORS = ["initial", *PAIRS, *(k+"_long" for k in PAIRS)]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_boundary(folder, name, weights):
    import torch
    variant, seed = PAIRS[name.removesuffix("_long")]
    config = json.loads((folder/"training_scan.json").read_bytes())
    start = 64 if name.endswith("_long") else 0
    expected = {"ascent": variant, "seed": seed, "start_update": start, "iters": start+64,
                "physics_hz": 500, "control_hz": 50, "num_envs": 128, "rollout_steps": 24,
                "initial_actor_sha256": sha(weights/"actor_perceptive.pt"),
                "initial_critic_sha256": sha(weights/"critic_perceptive.pt")}
    if start:
        expected["resume_sha256"] = sha(folder.parent/name.removesuffix("_long")/"trainer.pt")
    if any(config[k] != v for k, v in expected.items()):
        raise ValueError(f"Training configuration changed for {name}")
    updates = [json.loads(k) for k in (folder/"updates.jsonl").read_text().splitlines()]
    json.dumps(updates, allow_nan=False)
    if [r["update"] for r in updates] != list(range(start+1, start+65)):
        raise ValueError("Incomplete training log")
    trainer = torch.load(folder/"trainer.pt", weights_only=True, map_location="cpu")
    if trainer["update"] != start+64 or any(config[k] != v for k, v in trainer["config"].items()):
        raise ValueError("Training snapshot mismatch")
    for key in ("actor", "critic"):
        state = torch.load(folder/f"{key}_perceptive.pt", weights_only=True, map_location="cpu")
        if state.keys() != trainer[key].keys() or any(
                not torch.equal(v, trainer[key][k]) or not torch.isfinite(v).all() for k, v in state.items()):
            raise ValueError(f"Inconsistent {key} snapshot for {name}")
        opt = trainer[key+"_opt"]["state"]
        if not opt or any(int(s["step"]) != (start + 64) * 4 * config["ppo_epochs"] for s in opt.values()):
            raise ValueError("Optimizer updates disagree with PPO budget")
    return folder/"actor_perceptive.pt"


def export(root, checkpoints, names):
    import torch
    torch.set_num_threads(1)
    source = checkpoints/"perceptive_g1"
    with tempfile.TemporaryDirectory() as temp:
        work = Path(temp)
        (work/"unified_flagship_g1").symlink_to((checkpoints/"unified_flagship_g1").resolve(), target_is_directory=True)
        (work/"perceptive_g1").mkdir()
        for name in names:
            weights = source/"actor_perceptive.pt" if name == "initial" else verify_boundary(root/"train"/name, name, source)
            shutil.copyfile(weights, work/"perceptive_g1/actor_perceptive.pt")
            manifest = export_aligned(work, root/"models"/name, full_precision=True)
            row = manifest["models"]["perceptive"]
            if row["checkpoint_sha256"] != sha(weights) or row["input_dim"] != 997:
                raise ValueError("Unexpected export")
            print(name, row["sha256"], "max abs error",
                  max(r["perceptive"]["actor_vs_ort_max_abs"] for r in manifest["checks"]), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint-root", type=Path, required=True)
    p.add_argument("--root", type=Path, default=Path("runs/g1_ascent"))
    p.add_argument("--actors", nargs="+", choices=ACTORS, default=ACTORS)
    args = p.parse_args()
    export(args.root, args.checkpoint_root, args.actors)
