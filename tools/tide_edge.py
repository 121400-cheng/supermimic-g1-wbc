"""Matched first-alert physics, vertical substitution and multi-frame sections for Tide."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from tools import eval_tide as ev
from tools import span_edge as legacy
from tools import tide_transfer as height
from tools.span_edge import (
    toe,
    edge,
    matched,
    gait,
    control,
    window,
    contact,
    section,
    same_edge,
    load_trial,
)
from tools.step_data import check, sha
from tools.servo_stress import require
from tools.train_step import write_json

REPORT = ev.REVIEW / "edge.json"
PAIRS = (
    ("span", "relay"),
    ("heave", "span"),
    ("sweep", "span"),
    ("flow", "heave"),
    ("flow", "sweep"),
    ("guard", "flow"),
    ("tide", "guard"),
    ("tide", "flow"),
    ("tide", "span"),
    ("tide", "relay"),
)


def align(trials, item):
    trace = trials["span"]
    if item["pulse_ms"] is None:
        return
    t = item["pulse_ms"] // 2
    samples = {}
    for k, tr in trials.items():
        v = height.at_alarm(ev.ROOT / tr["ref"]["diag"], t, item["foot"])
        samples[k] = {
            name: v[name]
            for name in (
                "eta",
                "dz_mm",
                "old_dz_mm",
                "goal",
                "expected",
                "shortfall",
                "bound_mm",
                "section",
                "second",
                "segments",
                "deck",
                "edge_x",
                "skip",
            )
        }
    require(
        all(
            all(r[j] == samples["span"][j] for j in ("eta", "dz_mm", "old_dz_mm"))
            for r in samples.values()
        ),
        "Different prediction for identical history",
    )
    require(samples["guard"] == samples["tide"], "Different pre-drive plans")
    item["telemetry"] = samples
    if item["onset_ms"] is not None:
        item["height"] = height.sample(
            item, trials["relay"]["poses"], ev.ROOT / trace["ref"]["diag"]
        )


def profile(m, d, foot, trial, onset, ref):
    # Retain null when the foot never spans the vertical plane. Do not set
    # a missing height to zero or give it positive clearance credit.
    poses = trial["poses"]
    if not ref or not ref["single_face"] or onset > len(poses):
        return None
    return [
        edge.clearance(m, d, foot, poses[j], ref["deepest"])["edge_mm"]
        for j in range(onset - 16, onset)
    ]


def compare(m, d, ids, trials):
    base = trials["relay"]
    r = base["ref"]
    alert = toe.first(base["d"]["adaptive"])
    t, side = alert or (None, None)
    event = toe.nearest_event(base["events"][side], t) if alert else None
    row = dict(
        case=r["case"],
        group=r["group"],
        seed=r["actor"][-2:],
        foot=side,
        pulse_ms=2 * t if alert else None,
        onset_ms=None,
        short=None,
        arms={},
        height=None,
        telemetry=None,
    )
    ref = None
    if event:
        onset, last = event
        ref = contact(m, d, ids[side], base["poses"], onset)
        row.update(onset_ms=2 * onset, short=(last - onset + 1) <= 5)
    for arm, trial in trials.items():
        out = toe.outcome(trial)
        sig = trial["d"]["adaptive"]
        require(
            toe.first(sig) == alert
            and np.array_equal(
                sig[: t + 1 if alert else None],
                base["d"]["adaptive"][: t + 1 if alert else None],
            ),
            "Different first warning",
        )
        toe.prefix(base["poses"], trial["poses"], t)
        if arm != "relay":
            require(
                np.array_equal(sig, trial["d"]["trigger"]), "Unmatched adaptive trigger"
            )
        out.update(
            prefix_equal=True,
            blocks=int(np.count_nonzero(trial["d"]["skip"] == 5)),
            control=None,
            window=None,
            section=None,
            contact=None,
            same_edge=None,
            gait=None,
        )
        if alert:
            out["gait"] = gait(trial, t)
            if arm != "relay":
                out["control"] = control(trial, t, side)
                require(out["control"]["skip"] != 5, "Lock at first alert")
        if event:
            out["window"] = window(trial["wall"][side], trial["events"][side], t, onset)
            out["section"] = section(m, d, ids[side], trial["poses"], onset, ref)
            out["trace"] = profile(m, d, ids[side], trial, onset, ref)
            if out["trace"] is not None:
                require(
                    out["trace"][-1] == out["section"].get("edge_mm"),
                    "Vertical time offset",
                )
            own = out["window"]["next_onset_ms"]
            if own is not None:
                out["contact"] = (
                    ref
                    if arm == "relay"
                    else contact(m, d, ids[side], trial["poses"], own // 2)
                )
                out["same_edge"] = same_edge(ref, out["contact"])
        row["arms"][arm] = out
    align(trials, row)
    return row


def trace_stats(rows, baseline, candidate):
    # Compare the minimum heights over shared instants only. The last
    # pre-contact frame is also scored independently for continuity with Span.
    lows = []
    contiguous = 0
    observed = 0
    times = 0
    below = [0, 0]
    for r in matched(rows):
        a, b = (r["arms"][k]["trace"] for k in (baseline, candidate))
        if a is None or b is None:
            continue
        require(len(a) == len(b) == 16, "Wrong time support")
        z = [
            (x, y) for x, y in zip(a, b, strict=True) if x is not None and y is not None
        ]
        if not z:
            continue
        contiguous += int(len(z) == 16)
        times += len(z)
        for k in (0, 1):
            below[k] += 2 * sum(pair[k] < 0 for pair in z)
        lows.append(min(y for x, y in z) - min(x for x, y in z))
        observed += 1
    return dict(
        observed=observed,
        all_16=contiguous,
        shared_ticks=times,
        below_ms=below,
        median_min_gain_mm=edge.median(lows),
    )


def aggregate(rows):
    hits = matched(rows)
    prediction = [r["height"] for r in hits]
    require(len(prediction) > 0, "No matched alarms")
    z = height.stats(prediction)
    stages = {}
    for k in ev.ARMS[1:]:
        valid = [
            r
            for r in hits
            if r["height"]["frozen_edge_mm"] is not None
            and r["telemetry"][k]["skip"] == 0
        ]
        stages[k] = dict(
            n=len(valid),
            negative=sum(r["telemetry"][k]["shortfall"] > 0 for r in valid),
            goal=edge.median([r["telemetry"][k]["goal"] for r in valid]),
            achieved=edge.median([r["telemetry"][k]["expected"] for r in valid]),
        )
    groups = sorted({r["case"].split("_v")[0] for r in rows})

    def diff(items):
        p = legacy.pair(items, "span", "tide")
        return {
            k: p[k]
            for k in ("paired_edge_count", "median_delta_edge_mm", "higher", "lower")
        }

    return dict(
        n=len(rows),
        matched=len(hits),
        height=z,
        stages=stages,
        arms={k: legacy.summarize(rows, k) for k in ev.ARMS},
        pairs={
            a + "_vs_" + b: dict(
                **legacy.pair(rows, b, a), trace=trace_stats(rows, b, a)
            )
            for a, b in PAIRS
        },
        regions={
            k: diff(
                [
                    r
                    for r in hits
                    if r["arms"]["relay"]["contact"]
                    and r["arms"]["relay"]["contact"]["deepest"]["region"] == k
                ]
            )
            for k in edge.ZONES
        },
        without={
            name: diff([r for r in rows if r["case"].split("_v")[0] != name])
            for name in groups
        },
    )


def run():
    import mujoco as mj

    root = ev.ROOT
    summary_sha = sha(root / "summary.json")
    data = ev.read(root / "summary.json")
    check(root / "matrix.json", data["matrix_sha256"])
    matrix = ev.read(root / "matrix.json")
    plan = matrix["protocol"]
    require(
        data["complete"]
        and data["actors"] == ev.ACTORS
        and plan["arms"] == list(ev.ARMS)
        and plan["cases"] == ev.matrix()
        and plan["screen"] == ev.SCREEN
        and plan["mujoco"] == mj.__version__,
        "Changed campaign",
    )
    records = {(r["actor"], r["case"]): r for r in data["episodes"]}
    require(
        len(records) == len(data["episodes"]) == 560
        and set(records) == {(a, c["case"]) for c in plan["cases"] for a in ev.ACTORS},
        "Incomplete sample",
    )
    cases = [c for c in plan["cases"] if c["group"] not in ("regression", "nongap")]
    require(
        len(cases) == 30 and len({c["course"] for c in cases}) == 5,
        "Wrong route coverage",
    )
    rows = []
    observed = set()
    with ThreadPoolExecutor(max_workers=4) as pool:
        for course in dict.fromkeys(c["course"] for c in cases):
            path = root / (course + ".mjb")
            check(path, matrix["scenes"][course]["sha256"])
            m = mj.MjModel.from_binary_path(str(path))
            d = mj.MjData(m)
            ids = [toe.toe.geometry(m, side) for side in range(2)]
            for c in cases:
                if c["course"] != course:
                    continue
                for seed in ev.SEEDS:
                    pending = {}
                    for arm in ev.ARMS:
                        source = records[arm + "_" + seed, c["case"]]
                        require(
                            all(source[k] == v for k, v in c.items()), "Wrong trial row"
                        )
                        for k in ("csv", "pose", "diag"):
                            require(
                                source[k]
                                == source["actor"]
                                + "/"
                                + c["case"]
                                + ev.prior_stage.FILES[k],
                                "Invalid path",
                            )
                            observed.add(source[k])
                        pending[arm] = pool.submit(load_trial, root, source)
                    trials = {a: f.result() for a, f in pending.items()}
                    rows.append(compare(m, d, ids, trials))
            print(course, len(rows), flush=True)
    require(len(rows) == 60 and len(observed) == 1260, "Missing coverage")
    check(root / "summary.json", summary_sha)
    check(root / "matrix.json", data["matrix_sha256"])
    stats = aggregate(rows)
    write_json(
        REPORT,
        dict(
            rows=rows,
            stats=stats,
            summary_sha256=summary_sha,
            matrix_sha256=data["matrix_sha256"],
            sources={
                name: sha(Path(name))
                for name in [
                    "tools/tide_edge.py",
                    "tools/tide_transfer.py",
                    "tools/span_edge.py",
                    "tools/arc_edge.py",
                    "tools/arc_toe.py",
                ]
            },
            scope="Only the first adaptive warning, all histories identical through send. Relay same-foot onset at 40..120 ms. Geometry from the fixed reference face at -32..-2ms in 2ms steps. Missing sections never imputed. Contact-free through +120ms uses all same-foot samples after alert.",
        ),
    )
    print(stats["height"], stats["stages"])


if __name__ == "__main__":
    run()
