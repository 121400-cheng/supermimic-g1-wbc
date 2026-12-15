"""Verify force phase and compare recovered kinematics on two explicit clocks."""

import csv
import gzip
from pathlib import Path

import numpy as np

from tools.bridge_review import digest, require, verify_sources
from tools.harbor_handoff.protocol import raw, save_once
from tools.harbor_handoff.review import timing
from tools.harbor_timing import plan

OUT = plan.OUT
SIGNALS = ("L_x", "R_x", "L_pitch", "R_pitch")
PHASES = ("support", "L_loaded", "R_loaded")


def onset(ms, mask, span, stop):
    """Time of first sample. A run crossing the first force contact is censored."""
    keep = np.asarray(mask, dtype=bool) & (ms < stop)
    starts = np.flatnonzero(
        np.lib.stride_tricks.sliding_window_view(keep, span).all(axis=1)
    )
    return int(ms[starts[0]]) if len(starts) else None


def validate(rows, g, event):
    z = {
        k: np.asarray([r[k] for r in rows], dtype=str if k == "support" else float)
        for k in rows[0]
        if k != "arm"
    }
    ms = z["ms"]
    require(
        np.array_equal(ms, np.arange(g["from_ms"], g["to_ms"] + 1, 2)), "Missing clock"
    )
    require(
        all(np.isfinite(v).all() for k, v in z.items() if k != "support"), "Nonfinite"
    )
    hits = []
    expected = np.full(len(ms) - 6, "", dtype="<U2")
    for side in "LR":
        f = z[side + "_fz"]
        flag = z[side + "_wall"]
        require(np.isin(flag, [0, 1]).all() and (f >= 0).all(), "Load or contact flag")
        times = ms[flag > 0]
        if len(times):
            hits.append((int(times[0]), side))
        load = (f[6:] > 60) & (
            np.lib.stride_tricks.sliding_window_view(f > 60, 7).sum(axis=1) >= 5
        )
        z[side + "_loaded"] = np.char.find(z["support"], side) >= 0
        expected[load] = np.char.add(expected[load], side)
    expected[expected == ""] = "-"
    require(np.array_equal(z["support"][6:], expected), "Load phase drift")
    require(
        (min(hits) if hits else (None, None)) == (event["wall_ms"], event["side"]),
        "Wall clock",
    )
    return z


def load(batch, g, spec):
    r = raw(OUT / (batch + ".json"))
    f = OUT / (batch + ".csv.gz")
    verify_sources(r["sources"])
    state = r["resources"]
    require(
        not state["other_simulators"]
        and state["idle_fraction"] > 0.5
        and state["shm_bytes"] > 2 * 1024**3
        and state["available_kib"] > 3 * 1024**2,
        "Preflight",
    )
    require(
        r["batch"] == batch
        and r["native"] == spec["native"]
        and r["parent"] == digest(plan.wall.OUT / (batch + ".json"))
        and r["trace"] == digest(f),
        "Trace receipt",
    )
    with gzip.open(f, "rt", encoding="utf8") as stream:
        records = list(csv.DictReader(stream))
    require(
        len(records) == r["frames"] and {v["arm"] for v in records} == set(plan.ARMS),
        "Replay coverage",
    )
    series = {
        a: validate([v for v in records if v["arm"] == a], g, g["events"][a])
        for a in plan.ARMS
    }
    return series, [x for a in plan.ARMS for x in r["solver_us"][a]]


def snapshot(label, x, y, trial, ref, stop):
    i, j = map(lambda ms: (ms - int(ref["ms"][0])) // 2, (x, y))
    require(trial["ms"][i] == x and ref["ms"][j] == y, "Sample alignment")
    result = dict(
        event=label,
        trial_ms=x,
        watch_ms=y,
        pre_contact=max(x, y) < stop,
        support=trial["support"][i],
        watch_support=ref["support"][j],
    )
    for k in SIGNALS:
        result[k] = float(trial[k][i])
        result["watch_" + k] = float(ref[k][j])
        result["delta_" + k] = round(float(trial[k][i] - ref[k][j]), 11)
    return result


def contrast(batch, arm, g, series, thresholds):
    a, b = g["events"][arm], g["events"]["hwatch"]
    x, y = series[arm], series["hwatch"]
    stop = min(v for v in (a["wall_ms"], b["wall_ms"]) if v is not None)
    ms = x["ms"]
    rx = a["rx_write_ms"]
    prior = ms <= rx
    require(
        all(np.array_equal(x[k][prior], y[k][prior]) for k in (*SIGNALS, "support")),
        "Pre-write divergence",
    )
    require(
        all((z[s + "_forward"][ms < stop] > 0).all() for z in (x, y) for s in "LR"),
        "Reversed foot",
    )
    ident = dict(width=batch, arm=arm)
    first = []
    for k in (*SIGNALS, *PHASES):
        phase = k in PHASES
        cuts = [0] if phase else thresholds[k.split("_")[1]]
        for cut in cuts:
            diff = x[k] != y[k] if phase else abs(x[k] - y[k]) > cut
            single = onset(ms, diff, 1, stop)
            sustained = onset(ms, diff, 3, stop)

            def value(z, t):
                return z[k][int((t - ms[0]) // 2)].item() if t is not None else None

            first.append(
                dict(
                    **ident,
                    metric=k,
                    cut=cut,
                    rx_ms=rx,
                    stop_exclusive_ms=stop,
                    first_ms=single,
                    first_trial=value(x, single),
                    first_watch=value(y, single),
                    sustained_ms=sustained,
                    trial=value(x, sustained),
                    watch=value(y, sustained),
                    from_rx_ms=sustained - rx if sustained else None,
                    before_post2_ms=a["post_for_admit2_ms"] - sustained
                    if sustained
                    else None,
                )
            )
    checks = [("write", rx, rx), ("after_write", rx + 2, rx + 2)]
    for event in ("post_for_admit2_ms", "admit2_ms"):
        t, u = a[event], b[event]
        checks.extend([("same_" + event, t, t), ("aligned_" + event, t, u)])
    for label, clock in (
        ("pair_last_pre", stop - 2),
        ("trial_wall_before", a["wall_ms"] - 2),
        ("trial_wall", a["wall_ms"]),
    ):
        checks.append((label, clock, clock))
    samples = [
        dict(**ident, **snapshot(label, t, u, x, y, stop)) for label, t, u in checks
    ]
    return first, samples


def report():
    spec = plan.locked()
    starts, frames, solves = [], [], []
    for batch, g in spec["groups"].items():
        series, cost = load(batch, g, spec)
        solves.extend(cost)
        for arm in plan.ARMS[1:]:
            onsets, samples = contrast(batch, arm, g, series, spec["thresholds"])
            starts.extend(onsets)
            frames.extend(samples)
    result = dict(
        analysis=digest(Path(__file__)),
        protocol=digest(OUT / "protocol.json"),
        receipts={k: digest(OUT / (k + ".json")) for k in plan.BATCHES},
        solver=timing(solves, 10000),
        policy_changed=False,
    )
    return result, starts, frames


if __name__ == "__main__":
    result, starts, frames = report()
    plan.save_table(OUT / "onsets.csv", starts)
    plan.save_table(OUT / "aligned.csv", frames)
    save_once(OUT / "summary.json", result)
    print(len(starts), len(frames), result["solver"])
