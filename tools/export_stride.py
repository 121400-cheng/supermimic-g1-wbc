"""Make a shared-backbone reference or export a trained, strictly matched gap adapter."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import tempfile

import torch

from loco4d_policy import add_fallback
from tools.export_aligned import export_aligned
from tools.export_adaptation import validate_export
from tools.archive_ascent import sha

SEEDS = {"s1": 21031, "s2": 26497}
NAMES = [f"{kind}_{s}" for kind in ("route", "plan") for s in SEEDS]


def weights(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def run(root, source, checkpoints, name, *, monitor_only=False):
    from perceptive_wbc import PerceptiveResidualLoco4DActor, build_base_flagship_actor

    kind, seed = name.split("_")
    train = root / "train" / name
    state = train / "actor_perceptive.pt"
    out = root / "models" / name
    if out.exists() or out.is_symlink():
        raise FileExistsError(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    specialist = source / "isolated/train" / f"contact_{seed}"
    reference = source / "train" / f"control_{seed}" / "actor_perceptive.pt"
    warm = checkpoints / "unified_flagship_g1"
    expert = specialist / "actor_perceptive.pt"
    actor = PerceptiveResidualLoco4DActor(build_base_flagship_actor(warm, "cpu"))
    actor.load_state_dict(weights(expert))
    add_fallback(actor, weights(reference))
    if kind == "route":
        if not state.exists():
            train.mkdir(parents=True, exist_ok=False)
            with state.open("xb") as stream:
                torch.save(actor.state_dict(), stream)
    elif kind == "plan":
        config = json.loads((train / "training_scan.json").read_bytes())
        expected = dict(stride_recipe=1, fallback_sha256=sha(reference),
                        initial_actor_sha256=sha(expert), initial_critic_sha256=sha(specialist/"critic_perceptive.pt"),
                        seed=SEEDS[seed], iters=64, start_update=0, foothold="contact", isolate_decks=True)
        if (config.get("stride_monitor_only",False) is not monitor_only
                or any(config.get(k) != v for k,v in expected.items())):
            raise ValueError("Unexpected training source or geometry")
    else:
        raise ValueError("Unknown stride model")
    candidate = weights(state)
    for k,v in actor.state_dict().items():
        if (kind == "route" or k.startswith(("base.", "fallback."))) and not torch.equal(v,candidate[k]):
            raise ValueError("Changed frozen parameters: " + k)
    actor.load_state_dict(candidate, strict=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        work = Path(tmp)
        (work/"unified_flagship_g1").mkdir()
        (work/"perceptive_g1").mkdir()
        shutil.copyfile(warm/"actor_loco4d.pt", work/"unified_flagship_g1/actor_loco4d.pt")
        shutil.copyfile(state, work/"perceptive_g1/actor_perceptive.pt")
        export_aligned(work, work/name, full_precision=True)
        digest, err = validate_export(work/name, state)
        (work/name).rename(out)
        print(name, digest, err, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=Path("runs/g1_stride"))
    p.add_argument("--source",type=Path,default=Path("runs/g1_foothold"))
    p.add_argument("--checkpoint-root",type=Path,required=True)
    p.add_argument("--actors",nargs="+",choices=NAMES)
    p.add_argument("--monitor-only",action="store_true")
    args = p.parse_args()
    torch.set_num_threads(1)
    for name in args.actors or (["plan_s1","plan_s2"] if args.monitor_only else NAMES):
        if args.monitor_only and not name.startswith("plan_"):
            p.error("The matched ablation has no frozen exports.")
        run(args.root,args.source,args.checkpoint_root,name,monitor_only=args.monitor_only)
