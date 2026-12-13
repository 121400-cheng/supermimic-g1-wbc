"""Check the new PPO branches and export each policy using the full precision control metadata."""
from __future__ import annotations

import argparse
import json
import shutil
import tempfile
from pathlib import Path

from tools.export_aligned import export_aligned
from tools.stairs import sha

RUNS = {f"{arm}_{stage}": (stage, mode, seed) for stage, seed in (("s1",4613), ("s2",7481))
        for arm, mode in (("control","step"), ("timed","tick"))}


def verify(run, origin, name):
    import torch
    stage, mode, seed = RUNS[name]
    config = json.loads((run/"training_scan.json").read_bytes())
    expected = dict(seed=seed, start_update=0, iters=64, ppo_epochs=2, scan_lr=3e-5, transport=mode,
                    timing_recipe=2, ascent="support", integrator="euler", solver_iterations=100,
                    line_search_iterations=50, num_envs=128, rollout_steps=24, physics_hz=500,
                    control_hz=50, heading="imu_500hz", initial_actor_sha256=sha(origin/"actor_perceptive.pt"),
                    initial_critic_sha256=sha(origin/"critic_perceptive.pt"))
    if any(config[k] != value for k, value in expected.items()):
        raise ValueError(f"Unexpected settings or starting checkpoint in {name}")
    updates = list(map(json.loads, (run/"updates.jsonl").read_text().splitlines()))
    json.dumps(updates, allow_nan=False)
    if [row["update"] for row in updates] != list(range(1,65)):
        raise ValueError("Incomplete or discontinuous updates")
    state = torch.load(run/"trainer.pt", map_location="cpu", weights_only=True)
    if state["update"] != 64 or any(config[k] != value for k,value in state["config"].items()):
        raise ValueError("Unexpected trainer state")
    for key in ("actor", "critic"):
        weights = torch.load(run/f"{key}_perceptive.pt", map_location="cpu", weights_only=True)
        if (weights.keys() != state[key].keys() or any(
                not torch.equal(t, state[key][k]) or not torch.isfinite(t).all() for k,t in weights.items())):
            raise ValueError("Inconsistent native weights")
        steps = {int(v["step"]) for v in state[key+"_opt"]["state"].values()}
        if steps != {512}:
            raise ValueError("Unexpected number of optimizer steps")
    return run/"actor_perceptive.pt"


def run(root, source, checkpoints, names):
    import torch
    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        (work/"unified_flagship_g1").symlink_to((checkpoints/"unified_flagship_g1").resolve(),target_is_directory=True)
        (work/"perceptive_g1").mkdir()
        for name in names:
            stage, _, _ = RUNS[name]
            weights = verify(root/"train"/name, source/"train"/f"ascent_{stage}_long", name)
            shutil.copyfile(weights, work/"perceptive_g1/actor_perceptive.pt")
            manifest = export_aligned(work, root/"models"/name, full_precision=True)
            exported = manifest["models"]["perceptive"]
            if sha(weights) != exported["checkpoint_sha256"] or exported["input_dim"] != 997:
                raise ValueError("Unexpected ONNX export")
            print(name, exported["sha256"], max(r["perceptive"]["actor_vs_ort_max_abs"]
                                               for r in manifest["checks"]), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("runs/g1_alignment"))
    p.add_argument("--source", type=Path, default=Path("runs/g1_ascent"))
    p.add_argument("--checkpoint-root", type=Path, required=True)
    p.add_argument("--actors", nargs="+", choices=RUNS, default=list(RUNS))
    args = p.parse_args()
    run(args.root, args.source, args.checkpoint_root, args.actors)
