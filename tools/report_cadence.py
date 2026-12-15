"""Reconstruct closed-loop Cadence outcomes from 2 ms telemetry and paired source histories."""

from __future__ import annotations
import csv
from pathlib import Path
import numpy as np
from tools import eval_cadence as ev
from tools import report_pivot as pv
from tools.step_data import sha, check
from tools.servo_stress import require
from tools.train_step import write_json

PAIRS = (
    ("cadence", "pivot"),
    ("stagger", "pivot"),
    ("filtered", "pivot"),
    ("cadence", "stagger"),
    ("cadence", "filtered"),
    ("cadence", "preview"),
    ("cadence", "relay"),
    ("preview", "relay"),
    ("pivot", "relay"),
    ("stagger", "preview"),
)
DRIVE = (
    "joint_ticks",
    "thermal_active",
    "thermal_clipped",
    "speed_clipped",
    "dynamic_clipped",
    "friction_active",
    "loss_proxy_j",
    "peak_heat",
    "min_bandwidth_scale",
    "min_thermal_scale",
    "min_speed_scale",
)
EXTRA = (
    "overlap_ms",
    "pending_ms",
    "handoffs",
    "suppressed",
    "raw_only",
    "filtered_only",
)
GATES = ("raw", "filtered")
GATE_FIELDS = ("alarms", "correct", "detected", "delivered", "short", "short_hit")


def short_events(walls, hits):
    # Use span, not cumulative duration, to identify brief contacts.
    total = found = 0
    for side in range(2):
        t = np.flatnonzero(walls[:, side]) + 1
        if not t.size:
            continue
        for ticks in np.split(t, np.flatnonzero(np.diff(t) > 20) + 1):
            if ticks[-1] - ticks[0] < 5:
                total += 1
                found += int((hits[ticks[ticks < len(hits)]] == side).any())
    return total, found


def audit_packets(p, d, mode):
    rx, good, src = pv.packets(p, d)
    selected = "filtered" if mode in ("filtered", "cadence") else "raw"
    require(np.array_equal(d["hit"], d[selected]), "Applied wrong gate")
    pred = np.column_stack([d["prob_l"], d["prob_r"]])
    require(np.all((pred >= 0) & (pred <= 1)), "Bad classifier scores")
    idx = np.flatnonzero(d["filtered"] >= 0)
    require(np.all(pred[idx, d["filtered"][idx].astype(int)] >= 0.5), "Below cutoff")
    # Check the selected event, the requested transition and the actual packet independently.
    sequential = mode in ("stagger", "cadence")
    overlap = (rx["cut"] > 1e-6) & (rx["bias"] > 1e-6)
    held = d["pending"] > 0
    transitions = np.flatnonzero(d["handoff"] >= 0)
    require(
        np.isin(d["pending"], [0, 1]).all()
        and np.isin(d["suppressed"], [0, 1]).all()
        and np.isin(d["handoff"], [-1, 0, 1]).all(),
        "Bad owner flag",
    )
    if sequential:
        require(
            not overlap.any()
            and not np.any((d["bias"] > 0) & held)
            and not np.any((d["cut"] > 0) & ~held)
            and np.all(transitions >= 34)
            and all(
                held[k - 34 : k].all() and d["hit"][k - 34] == d["handoff"][k]
                for k in transitions
            ),
            "Conflicting owners or premature handoff",
        )
    else:
        require(
            not held.any() and not len(transitions) and not d["suppressed"].any(),
            "Unexpected handoff",
        )
    walls = np.column_stack((p["left_wall"], p["right_wall"])) > 0
    results = dict(
        overlap_ms=int(overlap.sum()) * 2,
        pending_ms=int(held.sum()) * 2,
        handoffs=len(transitions),
        suppressed=int(d["suppressed"].sum()),
        raw_only=int(((d["raw"] >= 0) & (d["filtered"] < 0)).sum()),
        filtered_only=int(((d["raw"] < 0) & (d["filtered"] >= 0)).sum()),
    )
    for k in GATES:
        m = pv.events(walls, d[k], good, src)
        m["short"], m["short_hit"] = short_events(walls, d[k])
        for field in GATE_FIELDS:
            results[k + "_" + field] = m[field]
    return results


def measure(root, r):
    row = pv.measure(root, r)
    check(root / r["drive_file"], r["drive_sha256"])
    drive = ev.read(root / r["drive_file"])
    require(
        drive["profile"] == ("dynamic" if r["dynamic"] else "nominal")
        and drive["joint_ticks"] == 29 * r["ticks"]
        and drive["invalid_inputs"] == 0
        and drive["peak_output_ratio"] <= 1.000001,
        "Bad drive",
    )
    row.update({k: drive[k] for k in DRIVE})
    row["drive_sha256"] = r["drive_sha256"]
    p = pv.read(
        root / r["csv"],
        (
            "t",
            "policy_seq",
            "applied_seq",
            "stop",
            "packet_seq",
            "send_age_us",
            "left_wall",
            "right_wall",
        ),
    )
    d = pv.read(
        root / r["diag"],
        (
            "tick",
            "seq",
            "sensor_us",
            "cut",
            "bias",
            "phase",
            "holding_backup",
            "hit",
            "prob_l",
            "prob_r",
            "raw",
            "filtered",
            "pending",
            "handoff",
            "suppressed",
        ),
    )
    row.update(audit_packets(p, d, r["actor"][:-3]))
    return row


def totals(rows):
    r = pv.subset(rows)
    for k in (*EXTRA, *DRIVE):
        values = [x[k] for x in rows]
        if k.startswith("min_"):
            r[k] = min(values)
        elif k == "peak_heat":
            r[k] = max(values)
        else:
            r[k] = sum(values)
    for gate in GATES:
        s = {k: sum(x[gate + "_" + k] for x in rows) for k in GATE_FIELDS}
        s.update(
            precision=s["correct"] / s["alarms"] if s["alarms"] else None,
            recall=s["detected"] / r["events"] if r["events"] else None,
        )
        r[gate] = s
    return r


def aggregate(rows):
    schedule = ev.matrix()
    index = {(r["actor"], r["case"]): r for r in rows}
    require(
        len(rows) == len(index) == 492
        and set(index) == {(a, c["case"]) for a in ev.ACTORS for c in schedule},
        "Incomplete panel",
    )
    for c in schedule:
        for actor in ev.ACTORS:
            r = index[actor, c["case"]]
            mode = actor[:-3]
            gate = "filtered" if mode in ("filtered", "cadence") else "raw"
            require(
                all(c[k] == r[k] for k in ("course", "scene", "group"))
                and r["profile"] == ("noise" if c.get("stress") else c["profile"])
                and r["clean_pass"] == (r["passed"] and not (r["wall"] or r["pit"]))
                and not (r["passed"] and (r["fall"] or r["stop"]))
                and r["joint_ticks"] == 29 * r["ticks"]
                and 0 <= r["dynamic_clipped"] <= r["joint_ticks"]
                and (
                    c["dynamic"]
                    or not (
                        r["dynamic_clipped"]
                        or r["thermal_active"]
                        or r["friction_active"]
                    )
                )
                and r["active_ms"] == r["cut_ms"] + r["preview_ms"] - r["overlap_ms"]
                and (mode not in ("stagger", "cadence") or r["overlap_ms"] == 0)
                and all(
                    r[k] == r[gate + "_" + k]
                    for k in ("alarms", "detected", "correct", "delivered")
                )
                and all(
                    0
                    <= r[g + "_delivered"]
                    <= r[g + "_detected"]
                    <= min(r["events"], r[g + "_correct"])
                    and r[g + "_correct"] <= r[g + "_alarms"]
                    and r[g + "_short_hit"] <= r[g + "_short"] <= r["events"]
                    for g in GATES
                ),
                "Invalid trial",
            )
    stats = {}
    for group in (*ev.GROUPS, "combined", "new"):

        def include(c):
            if group == "combined":
                return c["group"] == "primary" and c["profile"] == "combined"
            if group == "new":
                return c["group"] in ("primary", "noise")
            return c["group"] == group

        keys = [(c["case"], s) for c in schedule if include(c) for s in ev.SEEDS]
        arms = {a: [index[a + "_" + s, k] for k, s in keys] for a in ev.ARMS}
        pairs = {
            a + "_vs_" + b: pv.pair(list(zip(arms[a], arms[b], strict=True)))
            for a, b in PAIRS
        }
        stats[group] = dict(
            n=len(keys), arms={a: totals(rs) for a, rs in arms.items()}, pairs=pairs
        )
    return stats


def decide(stats):
    v = ev.SCREEN
    gates = {}
    shadow = stats["new"]["arms"]["relay"]["filtered"]
    gates["contact_precision"] = (shadow["precision"] or 0) >= v["min_event_precision"]
    gates["contact_recall"] = (shadow["recall"] or 0) >= v["min_event_recall"]
    for g in ev.GROUPS:
        st = stats[g]
        x = st["arms"]["cadence"]
        gates[g + "_stop"] = x["stop"] <= v["max_stops"]
        gates[g + "_separate"] = not x["overlap_ms"]
        gates[g + "_bounds"] = (
            x["max_cut"] <= v["max_gain_cut"] and x["max_bias"] <= v["max_bias_rad"]
        )
        for b in ("relay", "pivot"):
            y = st["arms"][b]
            p = st["pairs"]["cadence_vs_" + b]
            key = g + "_" + b
            if g == "nongap":
                gates[key + "_equal"] = p["identical"] == p["n"] and not x["active"]
                continue
            gates[key + "_pass"] = p["gains"] - p["losses"] >= (
                v["min_new_gain"] if g == "primary" else v["min_other_gain"]
            )
            gates[key + "_clean"] = (
                x["clean_pass"] - y["clean_pass"] >= v["min_clean_gain"]
            )
            gates[key + "_fall"] = x["fall"] - y["fall"] <= v["max_fall_gain"]
            gates[key + "_clip"] = (
                p["full"] > 0
                and p["clip"][0] - p["clip"][1] <= v["max_extra_clip300_ms"]
            )
    return dict(gates=gates, meets_screen=all(gates.values()), promote=False)


def main(root=ev.ROOT, review=ev.REVIEW):
    audit = ev.read(root.parent / "audit.json")
    check(root / "summary.json", audit["summary_sha256"])
    check(root / "matrix.json", audit["matrix_sha256"])
    plan = ev.read(root / "matrix.json")["protocol"]
    doc = ev.read(root / "summary.json")
    require(
        doc["complete"]
        and doc["matrix_sha256"] == audit["matrix_sha256"]
        and plan["cases"] == ev.matrix()
        and plan["screen"] == ev.SCREEN
        and audit["episodes"] == len(doc["episodes"]) == 492
        and audit["historical_matches"] == 30
        and audit["native_regenerated"],
        "Audit mismatch",
    )
    check(review / "fit.json", plan["fit_sha256"])
    for name, digest in plan["sources"].items():
        check(Path(name), digest)
    data = [measure(root, r) for r in doc["episodes"]]
    stats = aggregate(data)
    require(sum(r["ticks"] for r in data) == audit["ticks"], "Log coverage mismatch")
    scores = review / "scores.csv"
    with scores.open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(data[0]))
        writer.writeheader()
        writer.writerows(data)
    gates = decide(stats)
    write_json(
        review / "summary.json",
        dict(
            audit=audit,
            protocol=plan,
            stats=stats,
            scores_sha256=sha(scores),
            scoring_sha256={
                k: sha(Path(k))
                for k in (
                    "tools/report_cadence.py",
                    "tools/report_pivot.py",
                    "tools/report_rebound.py",
                )
            },
            scope="Each group compares the same route, profile and seed. Combined is the perturbed half "
            "of primary. New pools primary and noise only. Pair arrays are [candidate, reference]. "
            "Use Relay shadow pulses for unconfounded detector comparisons. Each gate keeps its own "
            "cooldown. Same-foot contacts <=40 ms apart form one event, short spans <=10 ms. "
            "Overlap counts applied packets with both nonzero gain cuts and preview target changes. "
            "Handoffs and suppressions are controller requests. Drive clips are joint-ticks after "
            "filtering, not the any-joint prefilter over-limit duration in ms.",
            **gates,
        ),
    )
    print(audit)
    print("Failed screens", [k for k, v in gates["gates"].items() if not v])


if __name__ == "__main__":
    main()
