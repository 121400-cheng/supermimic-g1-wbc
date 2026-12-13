"""Fit six joint-local physical, neural and hybrid surrogates. This program never opens C."""
from __future__ import annotations

import argparse
import json
import platform
import re
from pathlib import Path

import numpy as np

from tools import anchor_history as history, servo_network as network, servo_physics as physics
from tools.fetch_anchor_g1 import SINGLE, LOCK, recordings, verify
from tools.fit_anchor_g1 import JOINTS, LAGS_MS, read
from tools.servo_holdout import LOCK as HOLDOUT
from tools.stairs import sha

ROOT = Path(__file__).resolve().parents[1]
ARMS = ("command", "fir", "linear", "physics", "actuator", "residual")
SCRIPTS = ("identify_servos.py", "servo_physics.py", "servo_network.py", "anchor_history.py",
           "fit_anchor_g1.py", "servo_holdout.py", "fetch_anchor_g1.py")


def single_paths(root):
    paths = {}
    for _, item in recordings(single=True):
        path = root/Path(item["path"]).name
        name = re.fullmatch(r"g1-leg-single-joint-([a-z-]+)-multisine-pose-([abc])-.*", path.stem)
        if not name:
            raise ValueError("Unexpected single-joint file")
        key = ("right_"+name[1].replace("-","_"), name[2])
        if key in paths:
            raise ValueError("Repeated trial")
        paths[key] = (path, item)
    if paths.keys() != {(j,k) for j in JOINTS for k in "abc"}:
        raise ValueError("Missing trial")
    return paths


def raw_physics(t, u, params):
    """Uncalibrated solution. Exactly one prefix calibration follows the *combined* output."""
    return physics._simulate(*physics._series(t,u), *physics._coefficients(params))


def fit_one(train, valid):
    servo = physics.fit(*train, *valid)
    fir_data = []
    for t, u, q in (train,valid):
        clock, hist = history.calibrated_history(t,u,q[t<network.SECOND])
        chosen = history.window(clock,"fit")
        fir_data.append((hist[chosen],q[-len(clock):][chosen]))
    # A zero lag reference keeps the new FIR independent of older multi-joint fits.
    fir = history.select_model(*fir_data, 0)
    estimates = {}
    for arm in ("actuator","residual"):
        def pack(t, u, q):
            base = u if arm == "actuator" else raw_physics(t,u,servo)
            return t, u, q, base
        estimates[arm] = network.fit(pack(*train),pack(*valid))
    return dict(physics=servo,fir=fir,**estimates)


def contract():
    return dict(schema=1, revision=json.loads(SINGLE.read_bytes())["revision"],
                locks={p.name:history.digest(p) for p in (SINGLE,LOCK,HOLDOUT)},
                code={f:history.digest(Path(__file__).with_name(f)) for f in SCRIPTS},
                lags_ms=LAGS_MS.tolist(), arms=list(ARMS), joints=list(JOINTS), seeds=list(network.SEEDS),
                windows=history.SPLIT_MS, calibration_ms=[200,1000],
                train="A multisine first two bursts", select="B multisine first two bursts",
                tests=["C multisine last two bursts", "C step", "C slow-ramp", "C varying-amp",
                       "all 15 multi-joint trials, all 6 joints, from 1 s"],
                target="actual_q in source units; no feedback at or after 1 second")


def load(out):
    manifest = json.loads((out/"manifest.json").read_bytes())
    if manifest["contract"] != json.loads(json.dumps(contract())) or set(manifest["models"]) != set(JOINTS):
        raise ValueError("Identification inputs, code or scope changed")
    models = {}
    for name, key in manifest["models"].items():
        path = out/f"{name}.json"
        if sha(path) != key:
            raise ValueError(f"Changed frozen coefficients {name}")
        models[name] = json.loads(path.read_bytes())
    return models, manifest


def train(root, out):
    import pyarrow as pa
    import scipy
    import torch

    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    pa.set_cpu_count(1)
    paths = single_paths(root)
    out.mkdir(parents=True, exist_ok=False)
    manifest = dict(contract=contract(), models={}, trials=[],
                    versions=dict(torch=torch.__version__,numpy=np.__version__,python=platform.python_version(),
                                  pyarrow=pa.__version__,scipy=scipy.__version__))
    seen = set()
    for j, name in enumerate(JOINTS):
        data = []
        for pose in "ab":
            path, item = paths[name,pose]
            verify(path,item)
            info, t, x = read(path)
            info.pop("split")
            if info["experiment"] in seen or t[-1]<62_000_000_000:
                raise ValueError("Duplicate or incomplete training record")
            seen.add(info["experiment"])
            manifest["trials"].append(dict(**info, joint=name, split=pose, sha256=item["sha256"]))
            keep = t < 62_000_000_000
            data.append((t[keep],x[keep,j,0],x[keep,j,1]))
        result = fit_one(*data)
        dest = out/f"{name}.json"
        history.save(dest,result)
        manifest["models"][name] = sha(dest)
        print(name, result["physics"]["validation_rmse"],
              {arm: [round(m["b_rmse"],6) for m in result[arm]["members"]]
               for arm in ("actuator","residual")}, flush=True)
    history.save(out/"manifest.json", manifest)
    load(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("runs/g1_external/single"))
    parser.add_argument("--output", type=Path, default=Path("runs/g1_sysid/models"))
    args = parser.parse_args()
    train(args.data, args.output)
