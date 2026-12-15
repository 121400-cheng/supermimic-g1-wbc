"""Independent post-step attribution of predicted support and actual installed knee commands."""

from pathlib import Path
from statistics import mean
import numpy as np
from tools import eval_accord as ev
from tools.arc_toe import columns
from tools.pact_bearing import bearing
from tools.step_data import sha, check
from tools.train_step import write_json
from tools.servo_stress import require

OUT = ev.REVIEW / "transition.json"
ARMS = ("release", "paired", "forecast", "accord")
FIELDS = "tick packet receiving fresh stage leg eta trigger skip predictedK fitDuty shadowForce installOn out_k send_k installedK cmdK arrival_ms".split()


def labels(d, p, pose, t):
    # The 50 model knots coincide with the ends of every second 2 ms integration.
    # Use receiver timestamps for commands and post-step timestamps for the pose.
    if t + 100 > len(d["tick"]):
        return None
    side = int(d["leg"][t])
    require(side in (0, 1), "Invalid leg")
    feet = [bearing(p[n + "_support"], p[n + "_support_fz"]) for n in ("left", "right")]
    times = np.arange(t, t + 100)
    own = feet[side][times]
    other = feet[1 - side][times]
    stage = np.where(own, 2, 0) + other.astype(int)
    duty = float(other[1::2].mean())
    y = float(d["shadowForce"][t])
    active = d["receiving"][times] > 0
    seq = d["packet"][times].astype(int) - 1
    keep = active & (seq >= t)
    require(
        np.all(seq[keep] <= times[keep])
        and np.all(d["leg"][seq[keep]] == side)
        and np.array_equal(d["cmdK"][seq[keep]], d["installedK"][times[keep]]),
        "Receipt mismatch",
    )
    eta = int(np.floor(0.5 * d["eta"][t] + 0.5))
    require(0 < eta < 100, "Prediction horizon")
    predicted = bool(d["installOn"][t])
    require(
        0 <= y <= 1.000001 and (not predicted or abs(y - d["fitDuty"][t]) < 1.0e-7),
        "Support schedule mismatch",
    )

    def sample(x):
        return [
            round(float(z), 6) if valid else None
            for z, valid in zip(x, keep, strict=True)
        ]

    actual = pose[times + 1, 8 + 6 * side + 3]
    release = np.flatnonzero(~other)
    trace = dict(
        support=stage.tolist(),
        target=sample(d["installedK"][times]),
        knee=np.round(actual, 6).tolist(),
        age=sample(d["arrival_ms"][times]),
        tau=sample(d["out_k"][times]),
        held=(keep & (d["fresh"][times] == 0)).astype(int).tolist(),
    )
    return dict(
        start_ms=int(t) * 2,
        side=side,
        eta_ms=2 * eta,
        first_unloaded_ms=int(2 * (1 + release[0])) if len(release) else None,
        duty=duty,
        estimated=y,
        actual_ff=trace["tau"][eta],
        prediction=float(d["predictedK"][t]) if predicted else None,
        trace=trace,
    )


def stats(rows):
    require(len(rows) == len({(r["case"], r["seed"]) for r in rows}) == 50, "Coverage")
    out = {}
    for a in ARMS:
        items = [r["arms"][a] for r in rows if r["arms"][a]]
        errors = []
        ticks = np.zeros(4, dtype=int)
        for v in items:
            x = v["trace"]
            require(all(len(y) == 100 for y in x.values()), "Duration")
            states = np.array(x["support"])
            require(
                np.all((states >= 0) & (states < 4))
                and float(np.mean(states[1::2] % 2)) == v["duty"],
                "Support bins",
            )
            ticks += np.bincount(states, minlength=4)
            require(v["actual_ff"] == x["tau"][v["eta_ms"] // 2], "Misaligned effort")
            if v["prediction"] is not None and v["actual_ff"] is not None:
                errors.append((v["prediction"], v["actual_ff"]))
        out[a] = dict(
            n=len(items),
            support_ticks=ticks.tolist(),
            actual=mean(r["duty"] for r in items),
            forecast=mean(r["estimated"] for r in items),
            constant_mae=mean(1.0 - r["duty"] for r in items),
            duty_mae=mean(abs(r["estimated"] - r["duty"]) for r in items),
            predictions=len(errors),
            zero_mae=mean(abs(y) for x, y in errors) if errors else None,
            effort_mae=mean(abs(x - y) for x, y in errors) if errors else None,
            same_sign=sum(x * y > 0 for x, y in errors),
        )
    return out


def run():
    saved = ev.read(ev.ROOT / "summary.json")
    check(ev.ROOT / "matrix.json", saved["matrix_sha256"])
    require(saved["complete"], "Incomplete run")
    tables = {}
    for r in saved["episodes"]:
        a, seed = r["actor"].rsplit("_", 1)
        if r["group"] not in ev.GROUPS or a not in ARMS:
            continue

        def get(k):
            path = ev.ROOT / r[k]
            check(path, r[k + "_sha256"])
            return path.read_bytes()

        d = columns(get("diag"), FIELDS)
        starts = np.flatnonzero((d["trigger"] >= 0) & (d["skip"] == 0))
        e = tables.setdefault(
            (r["case"], seed),
            dict(case=r["case"], seed=seed, group=r["group"], arms={}),
        )
        e["arms"][a] = None
        if not starts.size:
            continue
        p = columns(
            get("csv"),
            "left_support left_support_fz right_support right_support_fz".split(),
        )
        pose = np.frombuffer(get("pose"), "<f8").reshape(-1, 37)
        e["arms"][a] = labels(d, p, pose, int(starts[0]))
    rows = list(tables.values())
    scores = stats(rows)
    write_json(
        OUT,
        dict(
            source_sha256=sha(Path(__file__)),
            bearing_sha256=sha(Path("tools/pact_bearing.py")),
            summary_sha256=sha(ev.ROOT / "summary.json"),
            rows=rows,
            stats=scores,
        ),
    )
    print(scores)


if __name__ == "__main__":
    run()
