"""Arc: reconstruct packet arrival, first-onset precision and matched outcomes."""

from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path
import numpy as np
from tools import eval_arc as ev
from tools import report_pivot as pv
from tools.servo_stress import require
from tools.step_data import check, sha
from tools.train_step import write_json

PAIRS = (
    ("arc", "relay"),
    ("arc", "combined"),
    ("arc", "swing"),
    ("arc", "powered"),
    ("swing", "fixed"),
    ("powered", "fixed"),
    ("swing", "cue"),
    ("cue", "predict"),
    ("fixed", "relay"),
    ("swing", "relay"),
    ("powered", "relay"),
    ("cue", "relay"),
    ("predict", "relay"),
    ("combined", "relay"),
)
MODES = ("pulse", "fixed", "adaptive")
POOLS = {"new": ("clean", "primary", "noise"), "gaps": ev.GROUPS[:6]}
PLANT = "t stop policy_seq applied_seq packet_seq send_age_us left_wall right_wall saturated".split()
DIAG = (
    "tick seq sensor_us cut bias phase holding_backup pulse enabled near actuator_ms policy_age_ms "
    "fixed_l fixed_r fixed fixed_eta long_l long_r adaptive eta window trigger leg stage skip goal ik "
    "rise elapsed request rate accel ff trimmed"
).split()


def onsets(wall):
    rows = []
    for side in range(2):
        t = np.flatnonzero(wall[:, side]) + 1
        if len(t):
            for part in np.split(t, np.flatnonzero(np.diff(t) > 20) + 1):
                rows.append([int(part[0]) * 2, side, int(part[-1] - part[0] + 1) * 2])
    return sorted(rows)


def match(events, alarms, mode):
    """Assign to nearest same-foot onset only. Alarms include the unreceived ones."""
    lo, hi = (16, 40) if mode == "pulse" else (40, 120)
    last = -100
    hits = {}
    for a in alarms:
        send, side, rx, eta, center = a
        require(
            side in (0, 1)
            and send >= last + 100
            and (rx is None or rx >= send)
            and (
                (mode == "pulse" and eta is None and center is None)
                or (
                    mode != "pulse"
                    and 49 - 1e-4 <= eta <= 110.0001
                    and 52 <= center <= 108
                    and (mode != "fixed" or center == 80)
                )
            ),
            "Invalid forecast",
        )
        last = send
        for i, (onset, foot, span) in enumerate(events):
            if side == foot and onset >= send:
                if lo <= onset - send <= hi:
                    require(i not in hits, "Multiple credits")
                    hits[i] = a
                break
    return hits


def validate(d, mode, threshold, budget):
    active = d["stage"] > 0
    permitted = (d["enabled"] == 1) & (d["near"] == 1) & (d["holding_backup"] == 0)
    moved = (d["bias"] > 0) | (d["ff"] > 0)
    old = mode in ev.ARMS[:3]
    hits = "fixed" if mode in ("fixed", "powered") else "adaptive"
    require(
        np.all(d["actuator_ms"] == budget)
        and np.all((d["window"] >= 52) & (d["window"] <= 108))
        and np.isin(d["stage"], [0, 1, 2, 3]).all()
        and np.isin(d["skip"], [0, 1, 2, 3, 4]).all()
        and np.isin(d["leg"][active], [0, 1]).all()
        and np.all(d["leg"][~active] == -1)
        and np.all(d["trigger"] == (-1 if old else d[hits]))
        and np.all(d["skip"][d["trigger"] < 0] == 0)
        and np.all(permitted[active | moved])
        and np.all((d["rise"][active] >= 44) & (d["rise"][active] <= 96))
        and (old or np.all(active[moved]))
        and (not old or not active.any())
        and (mode != "relay" or not moved.any())
        and (mode in ("powered", "arc") or not d["ff"].any())
        and (mode == "cue" or np.all(d["ik"][active] > 0.24999))
        and all(
            np.all((d[k] >= 0) & (d[k] <= cap))
            for k, cap in (
                ("bias", 0.009001 if old else ev.SCREEN["max_bias_rad"]),
                ("ff", ev.SCREEN["max_ff_nm"]),
                ("rate", 1.71001),
                ("accel", 120.001),
                ("request", 0.040001),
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
    p = pv.read(root / r["csv"], PLANT)
    d = pv.read(root / r["diag"], DIAG)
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
    events = onsets(np.column_stack([p["left_wall"], p["right_wall"]]))
    detail = dict(actor=r["actor"], case=r["case"], events=events)
    for kind in MODES:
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
        match(events, alarms, kind)
        detail[kind] = alarms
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


def forecasts(trials):
    n = short = 0
    matched = {k: [] for k in MODES}
    alerts = {k: [] for k in MODES}
    common = []
    for t in trials:
        events = t["events"]
        n += len(events)
        short += sum(span <= 10 for _, _, span in events)
        pairs = {}
        for k in MODES:
            alerts[k].extend(t[k])
            pairs[k] = match(events, t[k], k)
            for idx, alarm in pairs[k].items():
                matched[k].append((events[idx], alarm))
        for idx in pairs["fixed"].keys() & pairs["adaptive"].keys():
            common.append(
                [
                    abs(events[idx][0] - pairs[k][idx][0] - pairs[k][idx][3])
                    for k in MODES[1:]
                ]
            )

    def median(v):
        return float(np.median(v)) if v else None

    def mean(v):
        return sum(v) / len(v) if v else None

    def ratio(x, y):
        return x / y if y else None

    out = {
        "common": dict(
            n=len(common),
            fixed=mean([p[0] for p in common]),
            adaptive=mean([p[1] for p in common]),
        )
    }
    for k in MODES:
        hits = matched[k]
        brief = sum(e[2] <= 10 for e, _ in hits)
        sends = [e[0] - a[0] for e, a in hits]
        receipts = [e[0] - a[2] for e, a in hits if a[2] is not None]
        center = [a[4] for a in alerts[k] if a[4] is not None]
        out[k] = dict(
            events=n,
            alerts=len(alerts[k]),
            hits=len(hits),
            short=short,
            short_hits=brief,
            precision=ratio(len(hits), len(alerts[k])),
            recall=ratio(len(hits), n),
            short_recall=ratio(brief, short),
            send_ms=median(sends),
            receipt_ms=median(receipts),
            received=len(receipts),
            timely=sum(v >= ev.SCREEN["min_delivery_lead_ms"] for v in receipts),
            eta_mae_ms=mean(
                [abs(e[0] - a[0] - a[3]) for e, a in hits if a[3] is not None]
            ),
            centers=[min(center), median(center), max(center)] if center else [],
            histogram={str(v): sends.count(v) for v in range(16, 121, 2)},
        )
    return out


def totals(rows):
    counts = "ticks passed clean_pass fall stop wall pit events plans rejects low busy trimmed clipped active_ms q_ms ff_ms saturated_ms"
    return dict(
        **{k: sum(x[k] for x in rows) for k in counts.split()},
        **{
            k: max(x[k] for x in rows)
            for k in ("peak_bias", "peak_ff", "peak_rate", "peak_accel")
        },
        active=sum(x["active_ms"] > 0 for x in rows),
        ff_active=sum(x["ff_ms"] > 0 for x in rows),
    )


def paired(left, right):
    both = list(zip(left, right, strict=True))
    require(
        all(
            x["actor"][-3:] == y["actor"][-3:] and x["case"] == y["case"]
            for x, y in both
        ),
        "Pair mismatch",
    )
    return dict(
        gains=sum(x["passed"] and not y["passed"] for x, y in both),
        losses=sum(y["passed"] and not x["passed"] for x, y in both),
        identical=sum(
            all(
                x[k] == y[k]
                for k in ("csv_sha256", "pose_sha256", "servo_sha256", "drive_sha256")
            )
            for x, y in both
        ),
    )


def aggregate(rows, events):
    cases = ev.matrix()
    expected = {(a, c["case"]) for a in ev.ACTORS for c in cases}

    def index(items):
        ix = {(r["actor"], r["case"]): r for r in items}
        require(
            set(ix) == expected and len(items) == len(ix) == 640, "Incomplete Arc study"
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
                and (
                    actor[:-3] in ("powered", "arc") or r["peak_ff"] == r["ff_ms"] == 0
                )
                and r["events"] == len(item["events"])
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
            pairs={a + "_vs_" + b: paired(sets[a], sets[b]) for a, b in PAIRS},
            shadow=forecasts([detail["relay_" + s, k] for s, k in keys]),
        )
    return stats


def decide(stats, toe):
    limits = ev.SCREEN
    ref = stats["new"]["shadow"]["adaptive"]
    foot = toe["stats"]["adaptive"]["arc"]
    gates = dict(
        precision=(ref["precision"] or 0) >= limits["min_alarm_precision"],
        recall=(ref["recall"] or 0) >= limits["min_event_recall"],
        short=(ref["short_recall"] or 0) >= limits["min_short_recall"],
        timing=(ref["receipt_ms"] or 0) >= limits["min_delivery_lead_ms"],
        eta=ref["eta_mae_ms"] is not None
        and ref["eta_mae_ms"] <= limits["max_eta_mae_ms"],
        height=(foot["median_toe_mm"] or 0) >= limits["min_toe_mm"],
        onset=foot["avoided"] >= limits["min_contact_avoided"],
    )
    for group in ev.GROUPS:
        data = stats[group]
        x = data["arms"]["arc"]
        gates[group + "_stops"] = x["stop"] <= limits["max_stops"]
        gates[group + "_bounds"] = (
            x["peak_bias"] <= limits["max_bias_rad"]
            and x["peak_ff"] <= limits["max_ff_nm"]
        )
        for arm in ("relay", "combined"):
            other = data["arms"][arm]
            key = group + "_" + arm
            if group == "nongap":
                gates[key + "_silent"] = (
                    not x["active"]
                    and data["pairs"]["arc_vs_" + arm]["identical"] == data["n"]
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
        and len(doc["episodes"]) == 640
        and plan["cases"] == ev.matrix()
        and plan["screen"] == ev.SCREEN,
        "Incomplete matrix",
    )
    for k in ("fit", "geometry"):
        check(review / (k + ".json"), plan[k + "_sha256"])
    for k, h in plan["sources"].items():
        check(Path(k), h)
    fit = ev.read(review / "fit.json")
    toe = ev.read(review / "toe.json")
    require(
        all(toe[k] == h for k, h in lineage.items())
        and toe["source_sha256"] == sha(Path("tools/arc_toe.py")),
        "Different toe study",
    )
    rows, events = zip(
        *(measure(root, r, fit["threshold"]) for r in doc["episodes"]), strict=True
    )
    stats = aggregate(rows, events)
    # Permit streaming analysis while the independent native repeat runs.
    # Never publish any scores until its audit matches the inputs scored above.
    marker = root.parent / "audit.json"
    deadline = time.monotonic() + wait_s
    print("Checked", len(rows), "episodes. Verifying independent repeat.", flush=True)
    while not marker.exists() and time.monotonic() < deadline:
        time.sleep(2)
    audit = ev.read(marker)
    require(
        audit["native_regenerated"]
        and audit["historical_matches"] == 24
        and audit["episodes"] == len(rows)
        and audit["ticks"] == sum(r["ticks"] for r in rows)
        and all(audit[k] == h for k, h in lineage.items()),
        "Missing audit",
    )
    for k in ("summary", "matrix"):
        check(root / (k + ".json"), audit[k + "_sha256"])
    require(ev.read(review / "toe.json") == toe, "Toe study changed")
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
        toe_sha256=sha(review / "toe.json"),
        scoring_sha256={
            k: sha(Path(k))
            for k in (
                "tools/report_arc.py",
                "tools/report_pivot.py",
                "tools/report_rebound.py",
            )
        },
        scope="Arc vs Relay and Combined. Unmodified Relay shadow: new pools primary/clean/noise. Gaps also includes jitter, dynamic and both. "
        "Alarm [send_ms, side, first_packet_rx_ms, eta_ms, center_ms], event [onset_ms, side, span_ms]. "
        "Nearest same-foot onset, 40..120 ms inclusive (legacy pulse 16..40 ms), no credit at onset. "
        "Timing gate on median lead of received correct trigger packets, not motor movement. "
        "q_ms and ff_ms count received nonzero target and feedforward packets. No hardware evidence.",
        **decide(stats, toe),
    )
    write_json(review / "summary.json", report)
    print(audit)
    print("Failed", [k for k, v in report["gates"].items() if not v])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--wait-audit", type=int, default=0, metavar="SECONDS")
    main(wait_s=cli.parse_args().wait_audit)
