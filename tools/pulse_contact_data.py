"""Causal plan snapshot extraction and independent post-step reference forces."""

from pathlib import Path
import hashlib
import io
import json

import numpy as np

WORK = Path("runs/g1_pulse/contact")
ROOTS = {"pact": Path("runs/g1_pact/eval"), "accord": Path("/tmp/g1_accord/eval")}
SIGN = {
    "pact": "a5b827cf81bdfdf39f77b8c303497a09d0277ff1cf7b6f45668a1b2491d515d2",
    "accord": "bfdc8ac743f0c25d726b1136b8090220692045a72a127c722195b4a6eae04f6c",
}
LINKS = ("primary", "jitter", "dynamic", "both", "stress")
ARMS = ("strata", "contact", "cautious", "send", "listen", "duplex", "fusion", "pact")
HISTORY = 7
WINDOW = 200
FEATURES = "eta supportProb dz_mm deck peak_speed tilt_rad drift_mm hazard vx600 slow pair_p next_risk fore_mm chosenZ extension rise used_ms".split()
DIAG = (
    "tick sensor_us trigger skip leg ordinal shadowValid shadowForce stage".split()
    + FEATURES
)
FORCE = "t left_support left_support_fz right_support right_support_fz".split()


def check(ok, why):
    if not ok:
        raise ValueError(why)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def table(file, expected, keys):
    raw = file.read_bytes()
    check(hashlib.sha256(raw).hexdigest() == expected, "Changed " + str(file))
    stream = io.BytesIO(raw)
    names = stream.readline().decode("ascii").strip().split(",")
    a = np.loadtxt(
        stream, delimiter=",", usecols=[names.index(k) for k in keys], ndmin=2
    )
    check(np.isfinite(a).all(), "Nonfinite telemetry")
    return dict(zip(keys, a.T, strict=True))


def snapshot(row):
    """Only instantaneous planning outputs. No file, trajectory key or force channel."""
    check(
        row["leg"] in (0, 1)
        and row["trigger"] == row["leg"]
        and row["skip"] == 0
        and row["stage"] == 1
        and row["sensor_us"] <= 2000 * row["tick"],
        "Invalid plan",
    )
    x = np.array([row[k] for k in FEATURES], float)
    check(
        np.isfinite(x).all() and 0 < x[0] <= 200 and 0 <= x[1] <= 1,
        "Plan out of bounds",
    )
    return x


def reference(p, t, leg):
    """Move alerted side to column zero. Row t is the first *post*-plan force."""
    check(t >= HISTORY and leg in (0, 1), "History or side")
    f = []
    for k in ("left", "right") if leg == 0 else ("right", "left"):
        z = p[k + "_support_fz"][t - HISTORY : t + WINDOW]
        ok = p[k + "_support"][t - HISTORY : t + WINDOW] > 0
        check(np.all(z >= 0) and np.all(ok[z > 60]), "Invalid reference load")
        f.append(z)
    return np.stack(f, axis=-1)


def prepare(stage):
    root = ROOTS[stage]
    summary = root / "summary.json"
    check(digest(summary) == SIGN[stage], "Wrong campaign")
    d = json.loads(summary.read_bytes())
    check(
        d["complete"]
        and len(d["episodes"]) == (800 if stage == "pact" else 560)
        and digest(root / "matrix.json") == d["matrix_sha256"],
        "Campaign integrity",
    )
    meta = []
    states = []
    forces = []
    plans = []
    for r in d["episodes"]:
        arm, seed = r["actor"].rsplit("_", 1)
        if stage == "pact" and (arm not in ARMS or r["group"] not in LINKS):
            continue

        def read(key, fields):
            return table(root / r[key], r[key + "_sha256"], fields)

        c = read("diag", DIAG)
        p = read("csv", FORCE)
        ticks = np.arange(r["ticks"])
        check(
            np.array_equal(c["tick"], ticks)
            and np.allclose(p["t"], 0.002 * (ticks + 1), atol=1e-8, rtol=0),
            "Clock",
        )
        selected = np.flatnonzero((c["trigger"] >= 0) & (c["skip"] == 0))
        if len(meta) % 100 == 0:
            print(stage, len(meta), len(plans), flush=True)
        meta.append(
            dict(
                case=r["case"],
                course=r["course"],
                arm=arm,
                seed=seed,
                group=r["group"],
                plans=len(selected),
                fall=r["fall"],
            )
        )
        for n, t in enumerate(selected, 1):
            row = {k: v[t] for k, v in c.items()}
            states.append(snapshot(row))
            check(row["ordinal"] == n, "Wrong event ordinal")
            y = reference(p, t, int(row["leg"]))
            valid = len(y) - HISTORY
            forces.append(
                np.pad(y, ((0, WINDOW - valid), (0, 0)), constant_values=np.nan)
            )
            duty = (
                row["shadowForce"] if stage == "accord" and row["shadowValid"] else None
            )
            check(duty is None or 0 <= duty <= 1.000001, "Invalid release baseline")
            plans.append(
                dict(
                    i=len(meta) - 1,
                    t=int(t),
                    ordinal=n,
                    side=int(row["leg"]),
                    valid=valid,
                    duty=duty,
                )
            )
    check(
        len(meta)
        == len({(r["case"], r["arm"], r["seed"]) for r in meta})
        == (400 if stage == "pact" else 560),
        "Missing episode",
    )
    return (
        dict(
            rows=meta,
            plans=plans,
            summary=SIGN[stage],
            matrix=d["matrix_sha256"],
            source=digest(Path(__file__)),
        ),
        np.array(states),
        np.array(forces),
    )


def read(stage, rebuild=False):
    file = WORK / (stage + ".npz")
    if rebuild or not file.exists():
        m, x, y = prepare(stage)
        WORK.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(file, metadata=json.dumps(m), x=x, y=y)
    with np.load(file, allow_pickle=False) as saved:
        m = json.loads(str(saved["metadata"]))
        check(
            m["source"] == digest(Path(__file__)) and m["summary"] == SIGN[stage],
            "Rebuild stale cache",
        )
        return m, saved["x"], saved["y"]


if __name__ == "__main__":
    for key in ROOTS:
        m, x, y = read(key, True)
        print(key, x.shape, y.shape, flush=True)
