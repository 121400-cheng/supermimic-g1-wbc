"""Read pre-integration controller diagnostics, separately from contact labels."""

from pathlib import Path
import json

import numpy as np

from tools import pulse_contact_data as raw
from tools.pulse_contact_data import check

ROOT = Path("/tmp/g1_bridge_contact")
N = 100
PAIRED = ("score", "risk", "fixed", "long", "early")
SHARED = ("window", "deck", "policy_age_ms")
COLUMNS = [k + "_" + side for side in "lr" for k in PAIRED] + list(SHARED)
D = len(COLUMNS)


def control(d, t, side):
    """Read at most the first 200 ms. Keep the original plan's foot order."""
    check(side in (0, 1) and 0 <= t <= len(d["tick"]) - N, "Plan index")
    ix = slice(t, t + N)
    tick, stamp = d["tick"][ix], d["sensor_us"][ix]
    check(
        np.array_equal(tick, np.arange(t, t + N))
        and np.all(stamp >= 0)
        and np.all(stamp <= 2000 * tick),
        "Diagnostic clock",
    )
    keys = [k + "_" + foot for foot in ("lr", "rl")[side] for k in PAIRED]
    z = np.column_stack([d[k][ix] for k in keys + list(SHARED)])
    check(np.isfinite(z).all(), "Invalid controller output")
    return z


def extract(stage):
    m, x, f = raw.prepare(stage)
    root = raw.ROOTS[stage]
    rows = json.loads((root / "summary.json").read_bytes())["episodes"]
    lookup = {(r["case"], r["actor"]): r for r in rows}
    hist = []
    last = None
    for p in m["plans"]:
        if p["valid"] < N:
            continue
        meta = m["rows"][p["i"]]
        who = meta["case"], meta["arm"] + "_" + meta["seed"]
        if last != who:
            r = lookup[who]
            d = raw.table(
                root / r["diag"], r["diag_sha256"], ["tick", "sensor_us"] + COLUMNS
            )
            last = who
        hist.append(control(d, p["t"], p["side"]))
    return m, x, f, np.stack(hist)


def read(stage, cached=False):
    cache = ROOT / (stage + ".npz")
    source = raw.digest(Path(__file__))
    if not cached:
        m, x, f, z = extract(stage)
        ROOT.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache, m=json.dumps(m), x=x, f=f, z=z, source=source)
    with np.load(cache, allow_pickle=False) as saved:
        m = json.loads(str(saved["m"]))
        check(
            str(saved["source"]) == source
            and m["source"] == raw.digest(Path(raw.__file__))
            and m["summary"] == raw.SIGN[stage],
            "Stale Bridge cache",
        )
        return m, saved["x"], saved["f"], saved["z"]


if __name__ == "__main__":
    for name in raw.ROOTS:
        print(name, read(name)[-1].shape, flush=True)
