"""Train only on the five Pact courses. Freeze before opening external Accord records."""

from pathlib import Path
import argparse
import json

import numpy as np

from tools import pulse_contact as pc, pulse_contact_data as raw
from tools import (
    bridge_contact_data as data,
    bridge_contact_model as bm,
    bridge_contact_score as bs,
)
from tools.pulse_contact_data import check

OUT = Path("review/g1-bridge/contact-model.json")


def sources():
    return {
        Path(m.__file__).name: raw.digest(Path(m.__file__))
        for m in (raw, pc, data, bm, bs)
    } | {Path(__file__).name: raw.digest(Path(__file__))}


def folds(rows):
    courses = np.array([r["course"] for r in rows])
    check(len(np.unique(courses)) == 5, "Expected five Pact courses")
    for c in np.unique(courses):
        val = courses == c
        yield str(c), ~val, val


def fit(cached=False):
    import torch

    m, x, f, z = data.read("pact", cached)
    rows, x, y = pc.take((m, x, f), data.N)
    check(len(x) == len(f) == 619, "Pact training population changed")
    force = f[:, : raw.HISTORY + data.N]
    sensor = bm.sensor_stream(force)
    routes = np.array([r["course"] for r in rows])
    p = {"pulse": np.empty((len(rows), data.N))}
    for tag in ("bus", "instrument"):
        for lead in bm.LEADS:
            p[f"{tag}_{lead * 2}"] = np.empty_like(p["pulse"])
    ledger = {}
    for course, tr, val in folds(rows):
        print(course, flush=True)
        subset = [r for use, r in zip(tr, rows, strict=True) if use]
        lib = pc.Library(subset, x[tr], pc.subset(y, tr))
        p["pulse"][val] = lib.predict(x[val])["mode"][..., 3]
        ledger[course] = dict(train=lib.courses, test=int(val.sum()), bandwidth=lib.h)
        for tag, stream in (("bus", None), ("instrument", sensor)):
            model = bm.train(
                subset, x[tr], z[tr], force[tr], None if stream is None else stream[tr]
            )
            for lead in bm.LEADS:
                out = bm.predict(
                    model,
                    x[val],
                    z[val],
                    lead,
                    sensor=None if stream is None else stream[val],
                )
                p[f"{tag}_{lead * 2}"][val] = out[..., 3]
    decisions = {}
    for key, v in p.items():
        truth = y["mode"][..., 3]
        decisions[key] = dict(
            fixed=bs.ticks(truth, v, 0.50),
            brier=float(np.mean((truth - v) ** 2)),
            strict=bs.choose_threshold(truth, v, routes),
            warning=bs.choose_threshold(truth, v, routes, True),
        )
    weights = dict(
        bus=bm.train(rows, x, z, force), instrument=bm.train(rows, x, z, force, sensor)
    )
    doc = dict(
        schema=1,
        inputs=raw.SIGN["pact"],
        source_sha256=sources(),
        training_routes=sorted(set(routes)),
        torch=str(torch.__version__),
        numpy=np.__version__,
        epochs=bm.EPOCHS,
        seeds=list(bm.SEEDS),
        folds=ledger,
        labels="Past force samples only for optional instrument, 5 N quantization and 8 ms observation delay",
        decisions=decisions,
        weights=weights,
    )
    OUT.parent.mkdir(exist_ok=True, parents=True)
    OUT.write_bytes(
        (json.dumps(doc, separators=(",", ":"), allow_nan=False) + "\n").encode()
    )
    print("Frozen", raw.digest(OUT), flush=True)
    return doc


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cached", action="store_true")
    fit(parser.parse_args().cached)
