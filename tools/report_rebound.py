"""Recompute impact, recovery and paired task outcomes from all native Rebound logs."""

from __future__ import annotations

import argparse
from collections import defaultdict
import csv
from hashlib import sha256
from pathlib import Path

import numpy as np

from tools import eval_rebound as ev
from tools.servo_stress import require
from tools.step_data import sha, check
from tools.train_step import write_json

GROUPS = ("primary", "noise", "regression", "nongap")
FLAGS = ("passed", "clean_pass", "fall", "stop", "wall", "pit")
FIELDS = (
    "actor",
    "case",
    "scene",
    "course",
    "split",
    "profile",
    "group",
    "ticks",
    "end_x_m",
    "max_lateral_m",
    *FLAGS,
    "csv_sha256",
    "servo_sha256",
    "diag_sha256",
    "pose_sha256",
)
PAIRS = (
    ("unload", "relay"),
    ("balance", "relay"),
    ("rebound", "relay"),
    ("rebound", "unload"),
    ("rebound", "balance"),
    ("timed", "timed_relay"),
    ("stress", "stress_relay"),
    ("timed", "rebound"),
    ("timed_relay", "relay"),
    ("stress", "timed"),
)
AGG = (
    *FLAGS,
    "wall_ms",
    "clip_ms",
    "active_ms",
    "unload_ms",
    "balance_ms",
    "fallback_ms",
    "timeout",
    "restored",
    "repeat_wall",
    "wall300_ms",
    "window_full",
    "pre_wall_response",
    "after_contact_clip_ms",
)


def group(row):
    if row["scene"] != "gap":
        return "nongap"
    return "regression" if row["split"] == "regression" else "noise" if row.get("stress") else "primary"


def read(path, columns):
    with path.open(encoding="ascii") as f:
        header = f.readline().strip().split(",")
        x = np.loadtxt(f, delimiter=",", usecols=[header.index(k) for k in columns], ndmin=2)
    require(np.isfinite(x).all(), "Nonfinite telemetry")
    return dict(zip(columns, x.T, strict=True))


def first(mask):
    indices = np.flatnonzero(mask)
    return int(indices[0]) if indices.size else None


def impact(wall, pit, load, tilt, valid):
    """Inclusive 300 ms following the first impact. Truncated cases stay in the denominator."""
    i = first(wall)
    blank = dict(first_wall_ms=None, restored=0, restore_ms=None, repeat_wall=0, wall300_ms=0, window_full=0)
    if i is None:
        return blank
    segment = slice(i, i + 150)
    touches = wall[segment]
    supported = (~wall & ~pit & load & (tilt < 18) & valid)[segment]
    n = 25
    start = (
        first(np.convolve(supported.astype(int), np.ones(n, int), "valid") == n) if len(supported) >= n else None
    )
    # A new impact requires at least 20 ms between contacts.
    repeated = bool((np.diff(np.flatnonzero(touches)) > 10).any())
    return dict(
        first_wall_ms=(i + 1) * 2,
        restored=int(start is not None),
        restore_ms=None if start is None else (start + n - 1) * 2,
        repeat_wall=int(repeated),
        wall300_ms=int(touches.sum()) * 2,
        window_full=int(len(touches) == 150),
    )


def exposure(first_wall_ms, clipped, active):
    """Count actual command exposure in the same inclusive window used by impact()."""
    if first_wall_ms is None:
        return dict(clip300_ms=0, active300_ms=0)
    start = first_wall_ms // 2 - 1
    span = slice(start, start + 150)
    return dict(clip300_ms=2 * int(clipped[span].sum()), active300_ms=2 * int(active[span].sum()))


def measure(root, r):
    for k, f in ev.HASHES.items():
        check(root / r[k], r[f])
    a = read(
        root / r["csv"],
        (
            "t",
            "stop",
            "survived",
            "left_wall",
            "right_wall",
            "left_pit",
            "right_pit",
            "left_support",
            "right_support",
            "pelvis_tilt_deg",
            "saturated",
            "peak_ratio",
            "applied_seq",
            "fail_drop",
            "applied_age_us",
        ),
    )
    d = read(
        root / r["diag"],
        ("tick", "posted", "slot", "adopted", "seq", "unload", "balance", "peak", "fallback", "timeout"),
    )
    n = r["ticks"]
    require(
        len(d["tick"]) == len(a["t"]) == n
        and np.array_equal(d["tick"], np.arange(n))
        and np.allclose(a["t"], (np.arange(n) + 1) * 0.002, rtol=0, atol=1.0e-8),
        "Mismatched clocks",
    )
    row = {key: r[key] for key in FIELDS if key != "group"}
    row.update(group=group(r), profile="noise" if r.get("stress") else r["profile"])
    wall = (a["left_wall"] + a["right_wall"]) > 0
    pit = (a["left_pit"] + a["right_pit"]) > 0
    load = (a["left_support"] + a["right_support"]) > 0
    ok = (a["survived"] == 1) & (a["stop"] == 0)
    require(bool(wall.any()) == r["wall"] and bool(pit.any()) == r["pit"], "Contact mismatch")
    clipped = a["saturated"] > 0
    posted = d["posted"] > 0
    slots = d["slot"][posted].astype(int)
    active = a["applied_seq"].astype(int)
    adopted = d["seq"][d["adopted"] > 0].astype(int)
    require(
        (np.diff(slots) > 0).all() and np.isin(adopted, slots).all() and np.isin(active[active > 0], adopted).all(),
        "Invalid intervention history",
    )
    where = np.zeros((max(slots, default=0) + 1, 4))
    where[slots] = np.column_stack([d[k][posted] for k in ("peak", "unload", "balance", "fallback")])
    peak, unload, balance, fallback = where[active].T
    require(
        np.all((peak == 0) | (fallback == 0)) and np.max(d["peak"]) <= ev.SCREEN["max_bias_rad"],
        "Unbounded correction",
    )
    row.update(impact(wall, pit, load, a["pelvis_tilt_deg"], ok))
    row.update(exposure(row["first_wall_ms"], clipped, peak > 1e-6))
    zero = first(wall)
    end = first(wall | pit | ~ok | (a["fail_drop"] > 0))
    before = n if end is None else end
    row.update(
        wall_ms=2 * int(wall.sum()),
        clip_ms=2 * int(clipped.sum()),
        after_contact_clip_ms=2 * int((clipped & np.logical_or.accumulate(wall)).sum()),
        peak_ratio=float(a["peak_ratio"].max()),
        max_applied_age_ms=float(a["applied_age_us"].max() / 1000),
        max_bias_rad=float(peak.max()),
        active_ms=2 * int((peak > 1e-6).sum()),
        unload_ms=2 * int((unload > 1e-6).sum()),
        balance_ms=2 * int((balance > 1e-6).sum()),
        fallback_ms=2 * int((fallback > 0).sum()),
        timeout=int(d["timeout"].sum()),
        pre_wall_response=int((peak[: n if zero is None else zero] > 1e-6).any()),
    )
    # Exact qpos prefixes include the initial pose and the first wall-contact integration.
    pose = np.memmap(root / r["pose"], dtype="<f8", mode="r").reshape(-1, 37)
    require(
        len(pose) == n + 1
        and np.isfinite(pose).all()
        and np.allclose(pose[:, 0], np.arange(n + 1) * 0.002, atol=1e-8, rtol=0),
        "Pose clock mismatch",
    )
    row["impact_sha256"] = sha256(pose[: zero + 2].tobytes()).hexdigest() if zero is not None else ""
    return row, before, clipped


def collect(root, records):
    rows = []
    paired = defaultdict(list)
    for r in records:
        info = measure(root, r)
        rows.append(info[0])
        # Use identical cutoffs within each scheduling condition. Different clock
        # regimes can stop before the robot reaches the first lip.
        arm, seed = r["actor"].rsplit("_", 1)
        paired[(r["case"], seed, ev.clock_for(arm))].append(info)
    for items in paired.values():
        end = min(t[1] for t in items)
        for row, _, clip in items:
            row.update(common_ms=2 * end, common_clip_ms=2 * int(clip[:end].sum()))
    return rows


def aggregate(rows):
    schedule = {c["case"]: c for c in ev.matrix()}
    index = {(r["actor"], r["case"]): r for r in rows}
    require(
        len(index) == len(rows) == 384 and set(index) == {(a, c) for a in ev.NAMES for c in schedule},
        "Incomplete panel",
    )
    for r in rows:
        c = schedule[r["case"]]
        require(
            r["group"] == group(c)
            and all(c[k] == r[k] for k in ("course", "scene", "split"))
            and r["profile"] == ("noise" if c.get("stress") else c["profile"]),
            "Invalid stratum",
        )
        require(
            r["clean_pass"] == (r["passed"] and not (r["wall"] or r["pit"]))
            and not (r["passed"] and (r["fall"] or r["stop"]))
            and bool(r["wall_ms"]) == r["wall"]
            and 0 <= r["common_clip_ms"] <= min(r["clip_ms"], r["common_ms"]) <= r["ticks"] * 2
            and 0 <= r["wall300_ms"] <= min(300, r["wall_ms"])
            and 0 <= r["clip300_ms"] <= min(300 * r["wall"], r["after_contact_clip_ms"])
            and 0 <= r["active300_ms"] <= min(300 * r["wall"], r["active_ms"])
            and 0 <= r["restored"] <= r["wall"]
            and 0 <= r["window_full"] <= r["wall"]
            and r["active_ms"] + r["fallback_ms"] <= r["ticks"] * 2,
            "Invalid trial",
        )
    data = {}
    for subset in GROUPS:
        keys = sorted((case, s) for case, c in schedule.items() if group(c) == subset for s in ("s1", "s2"))
        by_arm = {arm: [index[arm + "_" + s, c] for c, s in keys] for arm in ev.ARMS}
        stats = data[subset] = dict(n=len(keys), arms={}, pairs={})
        for arm, items in by_arm.items():
            counts = {k: sum(int(r[k]) for r in items) for k in (*AGG, "common_clip_ms", "common_ms")}
            counts.update(
                peak_ratio=max(r["peak_ratio"] for r in items),
                max_bias_rad=max(r["max_bias_rad"] for r in items),
                active_episodes=sum(r["active_ms"] > 0 for r in items),
            )
            stats["arms"][arm] = counts
        for a, b in PAIRS:
            pairs = list(zip(by_arm[a], by_arm[b], strict=True))
            common = [(x, y) for x, y in pairs if x["impact_sha256"] and x["impact_sha256"] == y["impact_sha256"]]
            full = [(x, y) for x, y in common if x["window_full"] and y["window_full"]]
            result = stats["pairs"][a + "_vs_" + b] = {}
            for k in ("passed", "clean_pass", "fall", "stop", "wall", "restored"):
                changes = [int(x[k]) - int(y[k]) for x, y in pairs]
                result[k] = dict(gain=changes.count(1), loss=changes.count(-1), net=sum(changes))
            result.update(
                identical=sum(
                    all(x[k] == y[k] for k in ("csv_sha256", "pose_sha256", "servo_sha256")) for x, y in pairs
                ),
                shared_impact=len(common),
                shared_restored=[sum(r[i]["restored"] for r in common) for i in (0, 1)],
                shared_300ms_both=len(full),
                shared_300ms_wall=[sum(r[i]["wall300_ms"] for r in full) for i in (0, 1)],
                shared_300ms_clip=[sum(r[i]["clip300_ms"] for r in full) for i in (0, 1)],
                shared_300ms_active=[sum(r[i]["active300_ms"] > 0 for r in full) for i in (0, 1)],
                shared_300ms_less_clip=sum(x["clip300_ms"] < y["clip300_ms"] for x, y in full),
                shared_300ms_more_clip=sum(x["clip300_ms"] > y["clip300_ms"] for x, y in full),
            )
            if ev.clock_for(a) == ev.clock_for(b):
                require(all(x["common_ms"] == y["common_ms"] for x, y in pairs), "Unmatched comparison")
    return data


def decide(stats, detection):
    s = ev.SCREEN
    checks = {}
    for a, b in (("rebound", "relay"), ("timed", "timed_relay"), ("stress", "stress_relay")):
        d = detection["arms"][b]["holdout_gap"]
        checks[a + "_observer"] = bool(
            (d["precision"] or 0) >= s["contact_precision_min"] and (d["recall"] or 0) >= s["contact_recall_min"]
        )
        for g in GROUPS:
            x, y = stats[g]["arms"][a], stats[g]["arms"][b]
            p = stats[g]["pairs"][a + "_vs_" + b]
            label = a + "_" + g
            checks[label + "_stops"] = x["stop"] <= s["max_stop"]
            if g == "nongap":
                checks[label + "_identical"] = p["identical"] == stats[g]["n"] and x["active_ms"] == 0
                continue
            checks[label + "_passes"] = p["passed"]["net"] >= (
                s["primary_net_required"] if g == "primary" else s["min_other_pass_net"]
            )
            checks[label + "_clean"] = p["clean_pass"]["net"] >= s["min_clean_net"]
            checks[label + "_falls"] = p["fall"]["net"] <= s["max_fall_net"]
            checks[label + "_clip"] = x["common_clip_ms"] - y["common_clip_ms"] <= s["max_cutoff_clip_net_ms"]
    return dict(checks=checks, meets_screen=all(checks.values()), promote=False)


def main(root, review):
    audit = ev.relay.read(root.parent / "audit.json")
    check(root / "summary.json", audit["summary_sha256"])
    check(root / "matrix.json", audit["matrix_sha256"])
    doc = ev.relay.read(root / "summary.json")
    protocol = ev.relay.read(root / "matrix.json")["protocol"]
    require(
        doc["complete"]
        and doc["matrix_sha256"] == audit["matrix_sha256"]
        and audit["native_regenerated"]
        and audit["episodes"] == len(doc["episodes"]) == 384
        and audit["regression_matches"] == 6
        and audit["ticks"] == sum(r["ticks"] for r in doc["episodes"])
        and protocol["screen"] == ev.SCREEN
        and protocol["cases"] == ev.matrix()
        and protocol["timing_sha256"] == ev.RAW_SHA,
        "Broken native proof",
    )
    for name, digest in protocol["sources"].items():
        check(Path(name), digest)
    detection = ev.relay.read(review / "detection.json")
    demo = ev.relay.read(review / "demo.json")
    clock = ev.relay.read(review / "clock.json")
    for evidence in (detection, clock, demo):
        require(all(evidence[k] == audit[k] for k in ("matrix_sha256", "summary_sha256")), "Stale review")
    check(review / "contact.json", detection["contact_sha256"])
    check(review / "comparison.gif", demo["files"]["comparison.gif"])
    check(review / "fast_weights.npz", ev.relay.read(review / "fast.json")["weights_sha256"])
    check(Path("tools/rebound_demo.py"), demo["scripts"]["rebound_demo.py"])
    require(ev.relay.read(review / "fast.json")["summary_sha256"] == ev.OLD_SHA, "Wrong fast training source")
    require(clock["ticks"] == audit["ticks"] and clock["episodes"] == 384, "Bad scheduler replay")
    for name in ("clock", "detection", "fast"):
        check(Path("tools/rebound_" + name + ".py"), ev.relay.read(review / (name + ".json"))["source_sha256"])
    rows = collect(root, doc["episodes"])
    stats = aggregate(rows)
    for subset in GROUPS:
        for arm, group_stats in stats[subset]["arms"].items():
            c = clock["by_arm"][arm][subset]
            require(
                group_stats["timeout"] == c["timeout"] and group_stats["stop"] == c["stop_episodes"], "Clock drift"
            )
    with (review / "scores.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    evidence = {
        k: sha(review / k)
        for k in (
            "scores.csv",
            "contact.json",
            "clock.json",
            "detection.json",
            "comparison.gif",
            "demo.json",
            "fast.json",
            "fast_weights.npz",
        )
    }
    if (review / "receiver.json").is_file():
        receiver = ev.relay.read(review / "receiver.json")
        check(Path("tools/rebound_receiver.py"), receiver["source_sha256"])
        require(receiver["summary_sha256"] == audit["summary_sha256"], "Stale receiver check")
        evidence["receiver.json"] = sha(review / "receiver.json")
    write_json(
        review / "summary.json",
        dict(
            audit=audit,
            protocol=protocol,
            evidence=evidence,
            stats=stats,
            outcome="Restored: 25 consecutive valid 2 ms samples with either foot supporting, no wall/pit "
            "and pelvis tilt below 18 degrees within 150 samples starting at first wall. "
            "Shared impact requires identical pose bytes through the first wall. Wall totals on shared "
            "300 ms intervals include only pairs surviving at least 150 samples at impact.",
            **decide(stats, detection),
        ),
    )
    for g in GROUPS:
        print(
            g,
            {
                k: tuple(v[x] for x in ("passed", "clean_pass", "fall", "stop", "restored"))
                for k, v in stats[g]["arms"].items()
            },
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ev.ROOT)
    p.add_argument("--review", type=Path, default=ev.REVIEW)
    args = p.parse_args()
    main(args.root, args.review)
