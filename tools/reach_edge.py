"""Reach: score interventions at an untreated event, with identical pre-decision history."""

from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path

import numpy as np
from tools import eval_reach as ev
from tools import span_edge as legacy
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
)
from tools.tide_edge import profile, trace_stats
from tools.step_data import check, sha
from tools.servo_stress import require
from tools.train_step import write_json

REPORT = ev.REVIEW / "edge.json"
ADVANCE = ("early", "place", "reach")
PAIRS = (
    ("pose", "tide"),
    ("track", "pose"),
    ("early", "track"),
    ("place", "early"),
    ("reach", "place"),
    ("reach", "track"),
    ("reach", "pose"),
    ("reach", "tide"),
    ("reach", "relay"),
    ("track", "tide"),
    ("early", "tide"),
    ("place", "tide"),
)
MORE = "long_hit long_eta chosen_eta model_mm seed_mm fore_mm place_mm candidate path_delta goal".split()


def load_trial(root, r):
    trial = legacy.load_trial(root, r)
    data = (root / r["diag"]).read_bytes()
    require(sha256(data).hexdigest() == r["diag_sha256"], "Changed planner samples")
    trial["d"].update(toe.columns(data, MORE))
    return trial


def warnings(trial, name, lo, hi):
    signal = trial["d"][name]
    toe.first(signal)  # Validate cooldown independently for each head.
    rows = []
    for tick in np.flatnonzero(signal >= 0):
        t = int(tick)
        side = int(signal[t])
        event = next((a for a, b in trial["events"][side] if a >= t), None)
        hit = event is not None and lo <= 2 * (event - t) <= hi
        rows.append(
            dict(
                send=2 * t,
                side=side,
                onset=2 * event if hit else None,
                eta=float(trial["d"]["long_eta" if name == "long_hit" else "eta"][t]),
            )
        )
    return rows


def selected(trial, start, onset, side):
    # Actual decision and receiver timestamps. A preceding opposite-leg
    # intervention does not qualify as a successful same-foot correction.
    d = trial["d"]
    idx = np.flatnonzero(
        (d["trigger"][start:onset] == side) & (d["skip"][start:onset] == 0)
    )
    if not len(idx):
        return None
    t = start + int(idx[0])
    plan = control(trial, t, side)
    rx = plan["first_rx_ms"]
    plan.update(
        t_ms=2 * t,
        long_only=bool(d["adaptive"][t] < 0),
        lead_ms=2 * onset - rx if rx is not None and rx < 2 * onset else None,
        **{k: float(d[k][t]) for k in MORE[2:]},
    )
    return plan


def center_x(m, d, ids, pose):
    edge.setup(m, d, pose)
    a, b, *_ = edge.segments(m, d, ids)
    return float(500 * (a[:, 0] + b[:, 0]).mean())


def decompose(m, d, ids, side, ref, poses, anchor, t):
    # A kinematic substitution at fixed physical time, not another rollout.
    # Keep the Relay base; substitute only the six measured swing angles.
    if not ref or not ref["single_face"] or t >= len(poses):
        return None
    leg = slice(8 + 6 * side, 14 + 6 * side)
    swapped = anchor[t].copy()
    swapped[leg] = poses[t, leg]
    fixed = edge.clearance(m, d, ids, swapped, ref["deepest"])
    return dict(
        leg_only_mm=fixed["edge_mm"],
        pelvis_z_mm=float(1000 * poses[t, 3]),
        fore_mm=center_x(m, d, ids, poses[t]),
        late_fore_mm=center_x(m, d, ids, poses[t + 12])
        if len(poses) > t + 12
        else None,
    )


def compare(m, d, ids, trials):
    base = trials["relay"]
    r = base["ref"]
    a = warnings(base, "adaptive", 40, 120)
    e = warnings(base, "long_hit", 100, 160)
    first = min(a[:1] + e[:1], key=lambda x: x["send"], default=None)
    start = first["send"] // 2 if first else None
    alert = toe.first(base["d"]["adaptive"])
    t, side = alert or (None, None)
    event = toe.nearest_event(base["events"][side], t) if alert else None
    row = dict(
        case=r["case"],
        group=r["group"],
        seed=r["actor"][-2:],
        foot=side,
        pulse_ms=2 * t if alert else None,
        first=first,
        adaptive=a,
        early=e,
        onset_ms=None,
        short=None,
        arms={},
        events=sum(map(len, base["events"])),
    )
    if event:
        onset, last = event
        ref = contact(m, d, ids[side], base["poses"], onset)
        row.update(onset_ms=2 * onset, short=(last - onset + 1) <= 5)
    for arm, tr in trials.items():
        out = toe.outcome(tr)
        sig = tr["d"]
        decision = first if arm in ADVANCE else a[0] if a else None
        end = decision["send"] // 2 if decision else None
        toe.prefix(base["poses"], tr["poses"], end)
        for name in ("adaptive", "long_hit"):
            toe.prefix(base["d"][name], sig[name], end)
        trigger = sig["trigger"]
        marks = np.flatnonzero(trigger >= 0)
        actual = (int(marks[0]), int(trigger[marks[0]])) if len(marks) else None
        expected = None if arm == "relay" or not decision else (end, decision["side"])
        require(actual == expected, "Wrong first intervention")
        out.update(
            first_action=control(tr, *actual) if actual else None,
            control=None,
            window=None,
            section=None,
            contact=None,
            same_edge=None,
            body=None,
            gait=gait(tr, start) if first else None,
        )
        if event:
            out["control"] = selected(tr, start, onset, side)
            out["window"] = window(tr["wall"][side], tr["events"][side], start, onset)
            out["section"] = section(m, d, ids[side], tr["poses"], onset, ref)
            out["trace"] = profile(m, d, ids[side], tr, onset, ref)
            out["body"] = decompose(
                m, d, ids[side], side, ref, tr["poses"], base["poses"], onset - 1
            )
            if out["trace"] is not None:
                require(
                    out["trace"][-1] == out["section"].get("edge_mm"), "Time offset"
                )
            own = out["window"]["next_onset_ms"]
            if own is not None:
                out["contact"] = contact(m, d, ids[side], tr["poses"], own // 2)
                out["same_edge"] = same_edge(ref, out["contact"])
        row["arms"][arm] = out
    return row


def paired(rows, x, y):
    hits = matched(rows)
    pairs = [(r["arms"][x], r["arms"][y]) for r in hits]

    def lead(out):
        return (out["control"] or {}).get("lead_ms")

    advances = [lead(b) - lead(a) for a, b in pairs if lead(a) and lead(b)]
    both = [(a["body"], b["body"]) for a, b in pairs if a["body"] and b["body"]]
    physical = {}
    for key in ("leg_only_mm", "pelvis_z_mm", "fore_mm", "late_fore_mm"):
        vals = [
            b[key] - a[key]
            for a, b in both
            if a[key] is not None and b[key] is not None
        ]
        physical[key] = dict(
            n=len(vals),
            median=edge.median(vals),
            higher=sum(d > 1e-7 for d in vals),
            lower=sum(d < -1e-7 for d in vals),
        )
    return dict(
        **legacy.pair(rows, x, y),
        trace=trace_stats(rows, x, y),
        physical=physical,
        receipt=dict(
            n=len(advances),
            median_gain_ms=edge.median(advances),
            earlier=sum(d > 0 for d in advances),
            later=sum(d < 0 for d in advances),
            lost=sum(bool(lead(a)) and not lead(b) for a, b in pairs),
            gained=sum(bool(lead(b)) and not lead(a) for a, b in pairs),
        ),
    )


def alarms(rows):
    result = {"events": sum(r["events"] for r in rows)}
    keys = {}
    for k in ("early", "adaptive"):
        samples = [(i, a) for i, r in enumerate(rows) for a in r[k]]
        hits = {
            (i, a["onset"], a["side"]): a["send"]
            for i, a in samples
            if a["onset"] is not None
        }
        keys[k] = hits
        result[k] = dict(
            alarms=len(samples),
            hits=len(hits),
            first=sum(bool(r[k]) for r in rows),
            first_hits=sum(bool(r[k]) and r[k][0]["onset"] is not None for r in rows),
        )
    a, b = keys["adaptive"], keys["early"]
    common = [a[k] - b[k] for k in a.keys() & b.keys()]
    result.update(
        both=len(common),
        median_earlier_ms=edge.median(common),
        early_only=len(b.keys() - a.keys()),
        adaptive_only=len(a.keys() - b.keys()),
    )
    return result


def aggregate(rows):
    hits = matched(rows)
    arms = {}
    for arm in ev.ARMS:
        cohort = [
            r
            for r in rows
            if r["early"]
            and (not r["adaptive"] or r["early"][0]["send"] < r["pulse_ms"])
        ]
        accepted = [
            r
            for r in cohort
            if arm in ADVANCE and r["arms"][arm]["first_action"]["skip"] == 0
        ]
        plans = [r["arms"][arm]["control"] for r in hits if r["arms"][arm]["control"]]
        rx = [v["lead_ms"] for v in plans if v["lead_ms"]]
        arms[arm] = dict(
            earlier_first=len(cohort),
            early_accept=len(accepted),
            early_off_window=sum(r["early"][0]["onset"] is None for r in accepted),
            planned=len(plans),
            received=len(rx),
            median_lead_ms=edge.median(rx),
            model_mm=edge.median([v["model_mm"] for v in plans if v["candidate"] >= 0]),
            clear_120=sum(
                r["arms"][arm]["window"]["clear_since_alert_120ms"] for r in hits
            ),
        )
    courses = sorted({r["case"].split("_v")[0] for r in rows})

    def exclude(course):
        pair = legacy.pair(
            [r for r in rows if r["case"].split("_v")[0] != course], "tide", "reach"
        )
        return {
            k: pair[k]
            for k in ("paired_edge_count", "higher", "lower", "median_delta_edge_mm")
        }

    return dict(
        n=len(rows),
        matched=len(hits),
        alerts=alarms(rows),
        arms=arms,
        pairs={a + "_vs_" + b: paired(rows, b, a) for a, b in PAIRS},
        without={k: exclude(k) for k in courses},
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
                                + ev.prior_stage.prior_stage.FILES[k],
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
                    "tools/reach_edge.py",
                    "tools/span_edge.py",
                    "tools/arc_edge.py",
                    "tools/arc_toe.py",
                ]
            },
            scope="Reference is first Relay adaptive warning. Equal histories through the first eligible signal per arm. Common observation starts at earliest Relay warning. Relay same-foot onset at 40..120 ms. Geometry from the fixed reference face at -32..-2ms in 2ms steps. Missing sections never imputed. Contact-free through +120ms uses all same-foot samples after alert.",
        ),
    )
    print(stats["alerts"], stats["arms"])


if __name__ == "__main__":
    run()
