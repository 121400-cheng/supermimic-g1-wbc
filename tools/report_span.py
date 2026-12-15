"""Span: reconstruct packet arrival, first-onset precision and matched outcomes."""

from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path
import numpy as np
from tools import eval_span as ev
from tools import report_pivot as pv
from tools.servo_stress import require
from tools.step_data import check, sha
from tools.train_step import write_json

from tools import report_arc as prev

PAIRS = (
    ("span", "relay"),
    ("span", "arc"),
    ("span", "lock"),
    ("span", "passive"),
    ("lock", "free"),
    ("lock", "passive"),
    ("free", "arc"),
    ("arc", "relay"),
    ("passive", "relay"),
    ("free", "relay"),
    ("lock", "relay"),
)
LIP = "edge_x edge_age section shortfall expected station deck locked epoch".split()
POOLS = prev.POOLS
POWERED = ("arc", "free", "lock", "span")
GUARDED = ("lock", "passive", "span")


def validate(d, mode, threshold, budget):
    active = d["stage"] > 0
    permitted = (d["enabled"] == 1) & (d["near"] == 1) & (d["holding_backup"] == 0)
    moved = (d["bias"] > 0) | (d["ff"] > 0)
    if mode in ("relay", "arc"):
        require(
            not d["epoch"].any() and not d["locked"].any(), "Legacy controller affected"
        )
        return prev.validate(d, mode, threshold, budget)
    require(mode in ev.ARMS, "Unknown treatment")
    hits = "adaptive"
    require(
        np.all(d["actuator_ms"] == budget)
        and np.all((d["window"] >= 52) & (d["window"] <= 108))
        and np.isin(d["stage"], [0, 1, 2, 3]).all()
        and np.isin(d["skip"], [0, 1, 2, 3, 4, 5]).all()
        and np.isin(d["leg"][active], [0, 1]).all()
        and np.all(d["leg"][~active] == -1)
        and np.all(d["trigger"] == d[hits])
        and np.all(d["skip"][d["trigger"] < 0] == 0)
        and np.all(permitted[active | moved])
        and np.all((d["rise"][active] >= 50) & (d["rise"][active] <= 94))
        and np.all(active[moved])
        and (mode in POWERED or not d["ff"].any())
        and np.all(d["ik"][active] > 0.24999)
        and np.all(d["expected"][active] == d["ik"][active])
        and np.all((d["section"][active] >= 1) & (d["section"][active] <= 15))
        and all(
            np.all((d[k] >= 0) & (d[k] <= cap))
            for k, cap in (
                ("bias", ev.SCREEN["max_bias_rad"]),
                ("ff", ev.SCREEN["max_ff_nm"]),
                ("rate", 2.06301),
                ("accel", 127.101),
                ("request", 0.055001),
                ("trimmed", 3),
            )
        ),
        "Authority or control envelope",
    )
    starts = active & (d["elapsed"] == 0)
    require(
        np.array_equal(starts, (d["trigger"] >= 0) & (d["skip"] == 0))
        and np.all(d["leg"][starts] == d["trigger"][starts]),
        "Invalid plan start",
    )
    blocks = d["skip"] == 5
    require(
        np.all((d["edge_age"][starts] >= 0) & (d["edge_age"][starts] <= 220))
        and np.all((d["deck"][starts] < -0.54) & (d["deck"][starts] > -0.90))
        and np.isin(d["locked"], [0, 1]).all()
        and np.all(np.diff(d["epoch"]) >= 0)
        and np.all(d["epoch"][starts] > 0)
        and np.all((d["station"][starts] >= 0) & (d["station"][starts] <= 1))
        and np.all(~active[blocks])
        and np.all(d["locked"][blocks] == 1)
        and np.all(d["locked"][starts] == 0)
        and (mode in GUARDED or (not blocks.any() and not d["locked"].any())),
        "Invalid terrain or lock state",
    )
    if mode in GUARDED:
        previous = set()
        for j in np.flatnonzero(starts | blocks):
            marker = d["epoch"][j]
            require((marker in previous) == blocks[j], "Unpaired same-edge action")
            if starts[j]:
                previous.add(marker)
    for key, left, right, eta in (
        ("fixed", "fixed_l", "fixed_r", "fixed_eta"),
        ("adaptive", "long_l", "long_r", "eta"),
    ):
        alarms = np.flatnonzero(d[key] >= 0)
        sides = d[key][alarms].astype(int)
        scores = np.column_stack([d[left], d[right]])
        require(
            np.isin(d[key], [-1, 0, 1]).all()
            and np.all(alarms > 0)
            and np.all((scores >= 0) & (scores <= 1))
            and np.all(d[eta][d[key] < 0] == 0)
            and np.all(permitted[alarms])
            and all(
                np.all(scores[t, sides] >= threshold - 1e-6)
                and np.all(scores[t, sides] - scores[t, 1 - sides] > 0.08 - 1e-6)
                for t in (alarms, alarms - 1)
            ),
            "Invalid alert",
        )
    return starts


def measure(root, r, threshold):
    for field, key in ev.HASHES.items():
        check(root / r[field], r[key])
    p = pv.read(root / r["csv"], prev.PLANT)
    d = pv.read(root / r["diag"], prev.DIAG + LIP)
    rx, good, src = pv.packets(p, d)
    mode = r["actor"][:-3]
    n = len(p["t"])
    require(
        n == r["ticks"] and all(np.isfinite(v).all() for v in d.values()),
        "Corrupt trace",
    )
    starts = validate(d, mode, threshold, r["budget_ms"])
    first = np.full(n, n, int)
    np.minimum.at(first, src, good)
    events = prev.onsets(np.column_stack([p["left_wall"], p["right_wall"]]))
    detail = dict(actor=r["actor"], case=r["case"], events=events)
    for kind in prev.MODES:
        alarms = []
        for i in np.flatnonzero(d[kind] >= 0):
            eta = center = None
            if kind != "pulse":
                eta = float(d["eta" if kind == "adaptive" else "fixed_eta"][i])
                center = float(d["window"][i]) if kind == "adaptive" else 80
            alarms.append(
                [
                    2 * int(i),
                    int(d[kind][i]),
                    2 * int(first[i]) if first[i] < n else None,
                    eta,
                    center,
                ]
            )
        prev.match(events, alarms, kind)
        detail[kind] = alarms
    detail["plans"] = [
        dict(
            tick=int(i),
            side=int(d["leg"][i]),
            rise_ms=float(d["rise"][i]),
            **{k: float(d[k][i]) for k in LIP},
        )
        for i in np.flatnonzero(starts)
    ]
    ff = d["ff"][src]
    q = rx["bias"][good]
    drive = ev.read(root / r["drive_file"])
    row = {k: r[k] for k in pv.KEYS}
    row.update(
        profile="noise" if r.get("stress") else r["profile"],
        drive_sha256=r["drive_sha256"],
        events=len(events),
        plans=int(starts.sum()),
        rejects=int(np.count_nonzero(d["skip"])),
        low=int(np.count_nonzero(d["skip"] == 2)),
        busy=int(np.count_nonzero(d["skip"] == 4)),
        blocked=int(np.count_nonzero(d["skip"] == 5)),
        invalid=int(np.count_nonzero(d["skip"] == 1)),
        infeasible=int(np.count_nonzero(d["skip"] == 3)),
        cap_ms=2 * int(np.count_nonzero(ff >= 3.99999)),
        joint_saturated=int(p["saturated"].sum()),
        trimmed=int(d["trimmed"].sum()),
        clipped=drive["dynamic_clipped"],
        active_ms=2 * int(np.count_nonzero((q > 0) | (ff > 0))),
        q_ms=2 * int(np.count_nonzero(q)),
        ff_ms=2 * int(np.count_nonzero(ff)),
        peak_bias=float(d["bias"].max()),
        peak_ff=float(d["ff"].max()),
        peak_rate=float(d["rate"].max()),
        peak_accel=float(d["accel"].max()),
        saturated_ms=2 * int(np.count_nonzero(p["saturated"])),
    )
    return row, detail


def totals(rows):
    return dict(
        **prev.totals(rows),
        **{
            k: sum(r[k] for r in rows)
            for k in ("blocked", "invalid", "infeasible", "cap_ms", "joint_saturated")
        },
    )


def aggregate(rows, events):
    cases = ev.matrix()
    expected = {(a, c["case"]) for a in ev.ACTORS for c in cases}

    def index(items):
        ix = {(r["actor"], r["case"]): r for r in items}
        require(
            set(ix) == expected and len(items) == len(ix) == 480,
            "Incomplete Span study",
        )
        return ix

    scores = index(rows)
    detail = index(events)
    for c in cases:
        for actor in ev.ACTORS:
            r = scores[actor, c["case"]]
            item = detail[actor, c["case"]]
            require(
                all(r[k] == c[k] for k in ("course", "group", "scene"))
                and r["profile"] == ("noise" if c.get("stress") else c["profile"])
                and 0 <= r["q_ms"] <= r["active_ms"] <= 2 * r["ticks"]
                and 0 <= r["ff_ms"] <= r["active_ms"]
                and 0 <= r["peak_bias"] <= ev.SCREEN["max_bias_rad"]
                and 0 <= r["peak_ff"] <= ev.SCREEN["max_ff_nm"]
                and (actor[:-3] in POWERED or r["peak_ff"] == r["ff_ms"] == 0)
                and r["events"] == len(item["events"])
                and r["plans"] == len(item["plans"])
                and r["rejects"]
                == sum(
                    r[k] for k in ("busy", "low", "blocked", "invalid", "infeasible")
                )
                and (actor[:-3] in GUARDED or not r["blocked"])
                and (
                    actor[:-3] == "relay"
                    or len(item["adaptive"]) == r["plans"] + r["rejects"]
                )
                and all(
                    0 < onset <= onset + span - 2 <= r["ticks"] * 2 and leg in (0, 1)
                    for onset, leg, span in item["events"]
                ),
                "Invalid episode",
            )
    stats = {}
    for g in (*ev.GROUPS, *POOLS):
        keys = [
            (s, c["case"])
            for c in cases
            if c["group"] in POOLS.get(g, (g,))
            for s in ev.SEEDS
        ]
        sets = {a: [scores[a + "_" + s, k] for s, k in keys] for a in ev.ARMS}
        stats[g] = dict(
            n=len(keys),
            arms={a: totals(subset) for a, subset in sets.items()},
            pairs={a + "_vs_" + b: prev.paired(sets[a], sets[b]) for a, b in PAIRS},
            shadow=prev.forecasts([detail["relay_" + s, k] for s, k in keys]),
        )
    return stats


def decide(stats, edge):
    limits = ev.SCREEN
    s = edge["stats"]
    plane = s["pairs"]["span_vs_relay"]
    vs = s["pairs"]["span_vs_arc"]
    gates = dict(
        sections=plane["paired_edge_count"] >= limits["min_edge_pairs"],
        clearance=(plane["median_delta_edge_mm"] or 0) >= limits["min_edge_gain_mm"],
        avoidance=vs["avoided_gain"] - vs["avoided_loss"] >= limits["min_avoided_gain"],
        repeat=s["repeat"]["free_accepted"] >= limits["min_repeats_blocked"],
        intervention=stats["gaps"]["arms"]["lock"]["plans"]
        - stats["gaps"]["arms"]["free"]["plans"]
        <= limits["max_extra_plans"],
    )
    for group in ev.GROUPS:
        data = stats[group]
        x = data["arms"]["span"]
        gates[group + "_stops"] = x["stop"] <= limits["max_stops"]
        gates[group + "_bounds"] = (
            x["peak_bias"] <= limits["max_bias_rad"]
            and x["peak_ff"] <= limits["max_ff_nm"]
        )
        for arm in ("relay", "arc"):
            other = data["arms"][arm]
            key = group + "_" + arm
            if group == "nongap":
                gates[key + "_silent"] = (
                    not x["active"]
                    and data["pairs"]["span_vs_" + arm]["identical"] == data["n"]
                )
                continue
            gates[key + "_pass"] = (
                x["passed"] - other["passed"]
                >= limits[
                    "min_primary_gain" if group == "primary" else "min_other_gain"
                ]
            )
            gates[key + "_fall"] = x["fall"] - other["fall"] <= limits["max_fall_gain"]
            gates[key + "_clean"] = (
                x["clean_pass"] - other["clean_pass"] >= limits["min_clean_gain"]
            )
    return dict(gates=gates, meets_screen=all(gates.values()), promote=False)


def main(root=ev.ROOT, review=ev.REVIEW, wait_s=0):
    lineage = {k + "_sha256": sha(root / (k + ".json")) for k in ("matrix", "summary")}
    plan = ev.read(root / "matrix.json")["protocol"]
    doc = ev.read(root / "summary.json")
    require(
        doc["complete"]
        and doc["matrix_sha256"] == lineage["matrix_sha256"]
        and len(doc["episodes"]) == 480
        and plan["cases"] == ev.matrix()
        and plan["screen"] == ev.SCREEN,
        "Incomplete matrix",
    )
    check(ev.prior_stage.REVIEW / "fit.json", plan["fit_sha256"])
    for k, h in plan["sources"].items():
        check(Path(k), h)
    fit = ev.read(ev.prior_stage.REVIEW / "fit.json")
    rows, events = zip(
        *(measure(root, r, fit["threshold"]) for r in doc["episodes"]), strict=True
    )
    stats = aggregate(rows, events)
    # Permit streaming analysis while the independent native repeat runs.
    # Never publish any scores until its audit matches the inputs scored above.
    marker = root.parent / "audit.json"
    deadline = time.monotonic() + wait_s
    print("Checked", len(rows), "episodes. Verifying independent repeat.", flush=True)
    while (
        not marker.exists() or not (review / "edge.json").exists()
    ) and time.monotonic() < deadline:
        time.sleep(2)
    audit = ev.read(marker)
    require(
        audit["native_regenerated"]
        and audit["historical_matches"] == 16
        and audit["episodes"] == len(rows)
        and audit["ticks"] == sum(r["ticks"] for r in rows)
        and all(audit[k] == h for k, h in lineage.items()),
        "Missing audit",
    )
    for k in ("summary", "matrix"):
        check(root / (k + ".json"), audit[k + "_sha256"])
    edge = ev.read(review / "edge.json")
    require(
        all(edge[k] == h for k, h in lineage.items())
        and edge["source_sha256"] == sha(Path("tools/span_edge.py")),
        "Incorrect geometry linkage",
    )
    scores = review / "scores.csv"
    with scores.open("w", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    write_json(
        review / "events.json",
        dict(episodes=events, summary_sha256=audit["summary_sha256"]),
    )
    report = dict(
        audit=audit,
        protocol=plan,
        stats=stats,
        scores_sha256=sha(scores),
        events_sha256=sha(review / "events.json"),
        edge_sha256=sha(review / "edge.json"),
        scoring_sha256={
            k: sha(Path(k))
            for k in (
                "tools/report_span.py",
                "tools/report_arc.py",
                "tools/report_pivot.py",
                "tools/report_rebound.py",
            )
        },
        scope="Span vs Relay and Arc. Unmodified Relay shadow: new pools primary/clean/noise. Gaps also includes jitter, dynamic and both. "
        "Alarm [send_ms, side, first_packet_rx_ms, eta_ms, center_ms], event [onset_ms, side, span_ms]. "
        "Nearest same-foot onset, 40..120 ms inclusive (legacy pulse 16..40 ms), no credit at onset. "
        "Trigger delivery is timed by packet receipt and cannot measure joint motion. "
        "q_ms and ff_ms count received nonzero target and feedforward packets. No hardware evidence.",
        **decide(stats, edge),
    )
    write_json(review / "summary.json", report)
    print(audit)
    print("Failed", [k for k, v in report["gates"].items() if not v])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--wait-audit", type=int, default=0, metavar="SECONDS")
    main(wait_s=cli.parse_args().wait_audit)
