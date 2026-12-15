"""Anchor: score interventions at an untreated event, with identical pre-decision history."""

from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path

import numpy as np
from tools import eval_anchor as ev
from tools import span_edge as legacy
from tools.span_edge import (
    toe,
    edge,
    gait,
    control,
    window,
    contact,
    section,
    same_edge,
)
from tools.tide_edge import profile
from tools import reach_edge as previous
from tools.reach_edge import matched, warnings, alarms, paired, selected, decompose
from tools.step_data import check, sha
from tools.servo_stress import require
from tools.train_step import write_json

REPORT = ev.REVIEW / "edge.json"
ADVANCE = ("reach", "reserve")
REASONS = (
    "quiet",
    "ready",
    "absent",
    "opposite",
    "stale",
    "eta",
    "epoch",
    "late",
    "rapid",
)
PAIRS = (
    ("reach", "tide"),
    ("reserve", "reach"),
    ("short", "reserve"),
    ("confirm", "short"),
    ("orient", "confirm"),
    ("queue", "confirm"),
    ("anchor", "orient"),
    ("anchor", "queue"),
    ("anchor", "confirm"),
    ("anchor", "short"),
    ("anchor", "reserve"),
    ("anchor", "tide"),
    ("anchor", "reach"),
    ("anchor", "relay"),
    ("short", "tide"),
    ("confirm", "tide"),
)
EXTRA = "preview preview_epoch gate prime_age use_warm veto discrepancy lag_ms used_ms load_p tilt_change peak_speed prep_mm prime_eta".split()
MORE = previous.MORE + EXTRA


def load_trial(root, r):
    trial = legacy.load_trial(root, r)
    data = (root / r["diag"]).read_bytes()
    require(sha256(data).hexdigest() == r["diag_sha256"], "Changed planner samples")
    trial["d"].update(toe.columns(data, MORE))
    return trial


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
        trigger = sig["trigger"]
        marks = np.flatnonzero(trigger >= 0)
        actual = (int(marks[0]), int(trigger[marks[0]])) if len(marks) else None
        # A suppressed adaptive trigger must leave the state exactly on Relay
        # until the first real request, including the possibility of no request.
        if arm in ev.DUAL:
            end = actual[0] if actual else None
            if actual:
                require(
                    sig["adaptive"][end] == actual[1] and sig["gate"][end] == 1,
                    "Bypassed confirmation",
                )
        else:
            decision = first if arm in ADVANCE else a[0] if a else None
            end = decision["send"] // 2 if decision else None
            expected = (
                None if arm == "relay" or not decision else (end, decision["side"])
            )
            require(actual == expected, "Wrong first intervention")
        toe.prefix(base["poses"], tr["poses"], end)
        for key in ("adaptive", "long_hit"):
            toe.prefix(base["d"][key], sig[key], end)
        out["gate"] = None
        if arm in ev.DUAL and alert:
            out["gate"] = dict(
                reason=REASONS[int(sig["gate"][t])],
                **{k: float(sig[k][t]) for k in EXTRA},
            )
        out["first_send_ms"] = 2 * actual[0] if actual else None
        if actual:
            tt, leg = actual
            lo, hi = (100, 160) if sig["adaptive"][tt] < 0 else (40, 120)
            nearest = next((i for i, j in base["events"][leg] if i >= tt), None)
            out["first_target"] = bool(
                nearest is not None and lo <= 2 * (nearest - tt) <= hi
            )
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
            if out["control"]:
                j = out["control"]["t_ms"] // 2
                out["control"].update({k: float(sig[k][j]) for k in EXTRA})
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
        actions = [
            r["arms"][arm]
            for r in rows
            if r["arms"][arm]["first_action"]
            and not r["arms"][arm]["first_action"]["skip"]
        ]
        first = [r for r in rows if r["arms"][arm]["gate"]]
        ready = [r for r in first if r["arms"][arm]["gate"]["reason"] == "ready"]
        arms[arm] = dict(
            actions=len(actions),
            on_target=sum(x["first_target"] for x in actions),
            first_gates={
                k: sum(r["arms"][arm]["gate"]["reason"] == k for r in first)
                for k in REASONS[1:]
            },
            confirmed=len(ready),
            correct=sum(r["onset_ms"] is not None for r in ready),
            selected_warm=sum(v["use_warm"] > 0 for v in plans),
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
            [r for r in rows if r["case"].split("_v")[0] != course], "tide", "anchor"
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
        len(records) == len(data["episodes"]) == 720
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
                                + ev.prior_stage.prior_stage.prior_stage.FILES[k],
                                "Invalid path",
                            )
                            observed.add(source[k])
                        pending[arm] = pool.submit(load_trial, root, source)
                    trials = {a: f.result() for a, f in pending.items()}
                    rows.append(compare(m, d, ids, trials))
            print(course, len(rows), flush=True)
    require(len(rows) == 60 and len(observed) == 1620, "Missing coverage")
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
                    "tools/anchor_edge.py",
                    "tools/span_edge.py",
                    "tools/arc_edge.py",
                    "tools/arc_toe.py",
                ]
            },
            scope="Reference is first Relay adaptive warning. Equal histories through the first eligible signal per arm. Common observation starts at earliest Relay warning. Relay same-foot onset at 40..120 ms. Geometry from the fixed reference face at -32..-2ms in 2ms steps. Missing sections never imputed. Contact-free through +120ms uses all same-foot samples after alert.",
        ),
    )
    print(stats["alerts"], stats["arms"]["anchor"])


if __name__ == "__main__":
    run()
