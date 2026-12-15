"""Independent fold predictions for Pact calibration. No external cases are opened."""

from pathlib import Path
import argparse
import json

import numpy as np

from tools import bridge_contact as bc
from tools import bridge_contact_data as data
from tools import pulse_contact as pc
from tools import pulse_contact_data as raw
from tools.pulse_contact_data import check

CACHE = Path("/tmp/g1_confluence_contact/folds.npz")
LEADS = (0, 20, 10)


def base(pulse, models, x, z):
    """Predict one launch trajectory and two rolling arrival times, order matters."""
    prior = pulse.predict(x)
    traj = np.concatenate(
        [prior["mode"], np.repeat(prior["force"], 10, axis=1)], axis=-1
    )
    return np.stack(
        [traj] + [bc.bm.predict(models, x, z, lead // 2) for lead in LEADS], axis=2
    )


def sources():
    return (
        bc.fit.sources()
        | {Path(m.__file__).name: raw.digest(Path(m.__file__)) for m in (bc,)}
        | {Path(__file__).name: raw.digest(Path(__file__))}
    )


def generate(cached=False):
    m, x, f, z = data.read("pact", cached)
    rows, x, y = pc.take((m, x, f), data.N)
    loads = f[:, : raw.HISTORY + data.N]
    check(len(rows) == 619, "Pact cohort")
    out = np.empty((len(rows), data.N, 4, 6))
    routes = np.asarray([r["course"] for r in rows])
    doc = bc.load()
    for course, tr, val in bc.fit.folds(rows):
        print(course, flush=True)
        subset = [r for b, r in zip(tr, rows, strict=True) if b]
        lib = pc.Library(subset, x[tr], pc.subset(y, tr))
        check(
            lib.courses == doc["folds"][course]["train"]
            and lib.h == doc["folds"][course]["bandwidth"],
            "Fold drift",
        )
        models = bc.bm.train(subset, x[tr], z[tr], loads[tr])
        out[val] = base(lib, models, x[val], z[val])
    truth = y["mode"][..., 3].astype(bool)
    for i, key in enumerate(("pulse", "bus_0", "bus_20", "bus_10")):
        check(
            bc.bs.ticks(truth, out[:, :, i, 3], 0.5) == doc["decisions"][key]["fixed"],
            "Historical OOF drift",
        )
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        CACHE, out=out, y=truth, routes=routes, sources=json.dumps(sources())
    )
    print("Frozen folds", out.shape, flush=True)


def folds():
    with np.load(CACHE, allow_pickle=False) as f:
        check(json.loads(str(f["sources"])) == sources(), "Changed fold source")
        return f["out"], f["y"], f["routes"]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--cached",
        action="store_true",
        help="Read the previously validated Pact raw arrays",
    )
    generate(p.parse_args().cached)
