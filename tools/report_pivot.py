"""Score physical packets, contact events and post-impact recovery in the paired Pivot campaign."""

from __future__ import annotations

import csv
from hashlib import sha256
from pathlib import Path

import numpy as np

from tools import eval_pivot as ev
from tools.report_rebound import impact, read, first
from tools.servo_stress import require
from tools.step_data import sha, check
from tools.train_step import write_json

GROUPS = ("primary", "noise", "regression", "nongap")
PAIRS = (
    ("pivot", "relay"),
    ("impedance", "relay"),
    ("preview", "relay"),
    ("pivot", "coarse"),
    ("pivot", "impedance"),
    ("pivot", "preview"),
    ("coarse", "relay"),
    ("timed", "timed_relay"),
    ("timed", "pivot"),
    ("timed_relay", "relay"),
)
KEYS = (
    "actor",
    "case",
    "course",
    "scene",
    "profile",
    "group",
    "ticks",
    "end_x_m",
    "max_lateral_m",
    "passed",
    "clean_pass",
    "fall",
    "stop",
    "wall",
    "pit",
    "csv_sha256",
    "servo_sha256",
    "pose_sha256",
    "diag_sha256",
)


def packets(plant, diag):
    n = len(plant["t"])
    packet = plant["packet_seq"]
    require(
        np.array_equal(diag["tick"], np.arange(n))
        and np.array_equal(diag["seq"], plant["policy_seq"])
        and np.allclose(plant["t"], (np.arange(n) + 1) * 0.002, atol=1e-8, rtol=0)
        and np.all((packet >= 0) & (packet <= np.arange(n) + 1) & (packet % 1 == 0))
        and np.all(np.diff(packet) >= 0),
        "Clock or command sequence mismatch",
    )
    good = np.flatnonzero((plant["applied_seq"] > 0) & (plant["stop"] == 0))
    source = packet[good].astype(int) - 1
    require(
        np.all(source >= 0)
        and np.array_equal(plant["send_age_us"][good], (good - source) * 2000)
        and np.array_equal(plant["applied_seq"][good], diag["seq"][source])
        and np.all(diag["sensor_us"] <= diag["tick"] * 2000),
        "Packet origin mismatch",
    )
    out = {}
    for k in ("cut", "bias", "phase", "holding_backup"):
        out[k] = np.zeros(n)
        out[k][good] = diag[k][source]
    return out, good, source


def events(touches, hits, good, source):
    # A decision at tick k sees the contact resulting from integration k-1.
    # One event can have several gate pulses. Count it only once for recall.
    result = dict(
        events=0, alarms=int((hits >= 0).sum()), correct=0, detected=0, delivered=0
    )
    require(
        np.isin(hits, [-1, 0, 1]).all() and len(hits) == len(touches),
        "Wrong alarm stream",
    )
    first_rx = np.full(len(hits), len(hits), dtype=int)
    np.minimum.at(first_rx, source, good)
    for side in range(2):
        ticks = np.flatnonzero(touches[:, side]) + 1
        if not len(ticks):
            continue
        ids = np.cumsum(np.r_[True, np.diff(ticks) > 20])
        result["events"] += int(ids[-1])
        event = np.zeros(len(hits) + 1, dtype=int)
        event[ticks] = ids
        alarms = np.flatnonzero(hits == side)
        matched = alarms[event[alarms] != 0]
        result["correct"] += len(matched)
        result["detected"] += len(np.unique(event[matched]))
        delivered = matched[first_rx[matched] < len(hits)]
        timely = event[first_rx[delivered]] == event[delivered]
        result["delivered"] += len(np.unique(event[delivered[timely]]))
    return result


def measure(root, record):
    for field, key in ev.old.HASHES.items():
        check(root / record[field], record[key])
    p = read(
        root / record["csv"],
        (
            "t",
            "stop",
            "survived",
            "policy_seq",
            "applied_seq",
            "applied_age_us",
            "send_age_us",
            "packet_seq",
            "left_wall",
            "right_wall",
            "left_pit",
            "right_pit",
            "left_support",
            "right_support",
            "pelvis_tilt_deg",
            "saturated",
            "y",
        ),
    )
    d = read(
        root / record["diag"],
        (
            "tick",
            "sensor_us",
            "seq",
            "hit",
            "phase",
            "cut",
            "bias",
            "timeout",
            "holding_backup",
            "score_l",
            "score_r",
            "posted",
            "adopted",
            "fallback",
        ),
    )
    rx, good, src = packets(p, d)
    cut = rx["cut"] > 1e-6
    adjust = rx["bias"] > 1e-6
    mode = record["actor"][:-3]
    require(
        len(p["t"]) == record["ticks"]
        and np.isin(d["phase"], [0, 1, 2, 3]).all()
        and np.all((d["cut"] >= 0) & (d["cut"] <= ev.SCREEN["max_gain_cut"]))
        and np.all((d["bias"] >= 0) & (d["bias"] <= ev.SCREEN["max_bias_rad"]))
        and not np.any((rx["holding_backup"] > 0) & (cut | adjust))
        and (mode not in ("relay", "timed_relay", "preview") or not cut.any())
        and (mode not in ("relay", "timed_relay", "impedance") or not adjust.any()),
        "Control contract violated",
    )
    alarm = np.flatnonzero(d["hit"] >= 0)
    scores = np.column_stack((d["score_l"], d["score_r"]))
    sides = d["hit"][alarm].astype(int)
    require(
        np.all((scores >= 0) & (scores <= 1))
        and np.all(scores[alarm, sides] >= 0.799999)
        and np.all(scores[alarm, sides] - scores[alarm, 1 - sides] > 0.199999)
        and np.all(np.diff(alarm) >= 50)
        and (mode != "coarse" or np.all(alarm % 10 == 0)),
        "Invalid gate",
    )
    touches = np.column_stack((p["left_wall"], p["right_wall"])) > 0
    wall = touches.any(axis=1)
    pit = (p["left_pit"] + p["right_pit"]) > 0
    load = (p["left_support"] + p["right_support"]) > 0
    valid = (p["survived"] == 1) & (p["stop"] == 0)
    clipped = p["saturated"] > 0
    row = {k: record[k] for k in KEYS}
    if record.get("stress"):
        row["profile"] = "noise"
    row.update(events(touches, d["hit"], good, src))
    row.update(impact(wall, pit, load, p["pelvis_tilt_deg"], valid))
    raw = np.memmap(root / record["pose"], dtype="<f8", mode="r").reshape(-1, 37)
    require(
        len(raw) == len(wall) + 1
        and np.isfinite(raw).all()
        and np.allclose(raw[1:, 0], p["t"], atol=1e-8, rtol=0)
        and np.allclose(raw[1:, 2], p["y"], atol=1e-8, rtol=0)
        and bool(wall.any()) == row["wall"]
        and bool(pit.any()) == row["pit"],
        "Wrong physical log",
    )
    i = first(wall)
    span = slice(0, 0) if i is None else slice(i, i + 150)
    active = cut | adjust
    row.update(
        impact_sha256=sha256(raw[: i + 2].tobytes()).hexdigest()
        if i is not None
        else "",
        active_ms=2 * int(active.sum()),
        cut_ms=2 * int(cut.sum()),
        preview_ms=2 * int(adjust.sum()),
        before=int(active[:i].any()),
        phase3=int(((rx["phase"] == 3) & adjust).any()),
        max_cut=float(rx["cut"].max()),
        max_bias=float(rx["bias"].max()),
        wall_ms=2 * int(wall.sum()),
        clip_ms=2 * int(clipped.sum()),
        clip300_ms=2 * int(clipped[span].sum()),
        active300_ms=2 * int(active[span].sum()),
        # A second check one second after impact. Censored pairs are reported separately.
        full_second=int(i is not None and i + 500 <= len(wall)),
        on_track=int(
            i is not None
            and i + 500 <= len(wall)
            and valid[i : i + 500].all()
            and np.abs(p["y"][i : i + 500]).max() <= 0.25
        ),
        timeout=int(d["timeout"].sum()),
        fallback_ms=2 * int(rx["holding_backup"].sum()),
        over_age=int((p["applied_age_us"][good] >= 60000).sum()),
        max_age_ms=float(p["applied_age_us"][good].max(initial=0) / 1000),
    )
    return row


def subset(rows):
    fields = (
        "passed",
        "clean_pass",
        "fall",
        "stop",
        "wall",
        "pit",
        "restored",
        "events",
        "alarms",
        "correct",
        "detected",
        "delivered",
        "cut_ms",
        "preview_ms",
        "phase3",
        "before",
        "wall_ms",
        "clip_ms",
        "active_ms",
        "full_second",
        "on_track",
        "timeout",
        "fallback_ms",
        "over_age",
    )
    s = {k: sum(int(r[k]) for r in rows) for k in fields}
    s.update(
        n=len(rows),
        active=sum(r["active_ms"] > 0 for r in rows),
        max_cut=max(r["max_cut"] for r in rows),
        max_bias=max(r["max_bias"] for r in rows),
        max_age_ms=max(r["max_age_ms"] for r in rows),
        precision=s["correct"] / s["alarms"] if s["alarms"] else None,
        recall=s["detected"] / s["events"] if s["events"] else None,
    )
    return s


def pair(rows):
    same = [
        (x, y)
        for x, y in rows
        if x["impact_sha256"] and x["impact_sha256"] == y["impact_sha256"]
    ]
    full = [(x, y) for x, y in same if x["window_full"] and y["window_full"]]

    def count(key, pairs):
        return [sum(int(p[i][key]) for p in pairs) for i in (0, 1)]

    fields = ("csv_sha256", "pose_sha256", "servo_sha256")
    return dict(
        n=len(rows),
        identical=sum(all(x[k] == y[k] for k in fields) for x, y in rows),
        gains=sum(x["passed"] and not y["passed"] for x, y in rows),
        losses=sum(y["passed"] and not x["passed"] for x, y in rows),
        same=len(same),
        restored=count("restored", same),
        full=len(full),
        clip=count("clip300_ms", full),
        wall=count("wall300_ms", full),
        on_track=count("on_track", same),
        full_second=count("full_second", same),
        passed=count("passed", same),
        active=[sum(p[i]["active300_ms"] > 0 for p in full) for i in (0, 1)],
    )


def aggregate(rows):
    indexed = {(r["actor"], r["case"]): r for r in rows}
    schedule = ev.matrix()
    expected = {
        (a + "_" + s, c["case"]) for a in ev.ARMS for s in ev.SEEDS for c in schedule
    }
    require(
        len(rows) == len(indexed) == 350 and set(indexed) == expected,
        "Incomplete study",
    )
    for c in schedule:
        for a in ev.ARMS:
            for seed in ev.SEEDS:
                r = indexed[a + "_" + seed, c["case"]]
                require(
                    r["group"] == c["group"]
                    and r["course"] == c["course"]
                    and r["scene"] == c["scene"]
                    and r["clean_pass"] == (r["passed"] and not (r["wall"] or r["pit"]))
                    and not (r["passed"] and (r["fall"] or r["stop"]))
                    and 0 <= r["active_ms"] <= r["ticks"] * 2
                    and r["active_ms"] <= r["cut_ms"] + r["preview_ms"]
                    and 0 <= r["clip300_ms"] <= min(r["clip_ms"], 300)
                    and 0
                    <= r["delivered"]
                    <= r["detected"]
                    <= min(r["events"], r["correct"])
                    and r["correct"] <= r["alarms"],
                    "Invalid score",
                )
    stats = {}
    for group in (*GROUPS, "new"):
        keys = [
            (c["case"], s)
            for c in schedule
            if (c["group"] in GROUPS[:2] if group == "new" else c["group"] == group)
            for s in ev.SEEDS
        ]
        arms = {a: [indexed[a + "_" + s, k] for k, s in keys] for a in ev.ARMS}
        stats[group] = dict(
            n=len(keys),
            arms={a: subset(rs) for a, rs in arms.items()},
            pairs={
                a + "_vs_" + b: pair(list(zip(arms[a], arms[b], strict=True)))
                for a, b in PAIRS
            },
        )
    return stats


def decide(stats):
    v = ev.SCREEN
    gates = {}
    for a, b in (("pivot", "relay"), ("timed", "timed_relay")):
        shadow = stats["new"]["arms"][b]
        gates[a + "_observer"] = (shadow["precision"] or 0) >= v[
            "min_event_precision"
        ] and (shadow["recall"] or 0) >= v["min_event_recall"]
        for g in GROUPS:
            x, y = (stats[g]["arms"][m] for m in (a, b))
            p = stats[g]["pairs"][a + "_vs_" + b]
            name = a + "_" + g + "_"
            gates[name + "stop"] = x["stop"] <= v["max_stops"]
            if g == "nongap":
                gates[name + "equal"] = p["identical"] == p["n"] and x["active_ms"] == 0
                continue
            gates[name + "pass"] = p["gains"] - p["losses"] >= (
                v["min_new_gain"] if g == "primary" else v["min_other_gain"]
            )
            gates[name + "clean"] = (
                x["clean_pass"] - y["clean_pass"] >= v["min_clean_gain"]
            )
            gates[name + "fall"] = x["fall"] - y["fall"] <= v["max_fall_gain"]
            gates[name + "clip"] = (
                p["full"] > 0
                and p["clip"][0] - p["clip"][1] <= v["max_extra_clip300_ms"]
            )
    return dict(gates=gates, meets_screen=all(gates.values()), promote=False)


def report(root=ev.ROOT, review=ev.REVIEW):
    audit = ev.read(root.parent / "audit.json")
    check(root / "summary.json", audit["summary_sha256"])
    check(root / "matrix.json", audit["matrix_sha256"])
    doc = ev.read(root / "summary.json")
    plan = ev.read(root / "matrix.json")["protocol"]
    require(
        doc["complete"]
        and doc["matrix_sha256"] == audit["matrix_sha256"]
        and plan["cases"] == ev.matrix()
        and plan["screen"] == ev.SCREEN
        and audit["episodes"] == len(doc["episodes"]) == 350
        and audit["native_regenerated"]
        and audit["historical_matches"] == 16,
        "Unverified campaign",
    )
    for path, digest in plan["sources"].items():
        check(Path(path), digest)
    rows = [measure(root, r) for r in doc["episodes"]]
    require(sum(r["ticks"] for r in rows) == audit["ticks"], "Step count mismatch")
    stats = aggregate(rows)
    review.mkdir(parents=True, exist_ok=True)
    path = review / "scores.csv"
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    write_json(
        review / "summary.json",
        dict(
            audit=audit,
            protocol=plan,
            stats=stats,
            scores_sha256=sha(path),
            scoring_sha256=sha(Path(__file__)),
            scope="Matched groups by route, profile and policy seed. New pools primary and noise. "
            "Pairs list candidate then reference. Tick k sees wall after integration k-1. Alarm precision is "
            "over pulses, recall over same-foot events joined at <=40 ms. Delivered requires a matching "
            "contact at the original packet's first receipt. A shadow alarm does not imply a correction. "
            "Restored requires 50 consecutive ms of support without wall or pit, tilt under 18 degrees "
            "and no terminal event, within 300 ms from first impact. On track requires 1 s of valid "
            "observations with |y| <= 0.25 m. Short windows count separately.",
            **decide(stats),
        ),
    )
    print(audit)
    print("Failed screens", [k for k, v in decide(stats)["gates"].items() if not v])


if __name__ == "__main__":
    report()
