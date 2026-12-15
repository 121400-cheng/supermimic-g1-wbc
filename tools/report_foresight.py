"""Reconstruct Foresight end-to-end event deadlines and matched SIL outcomes."""

import csv
from pathlib import Path
import numpy as np
from tools import eval_foresight as ev
from tools import report_pivot as pv
from tools.servo_stress import require
from tools.step_data import check, sha
from tools.train_step import write_json

PAIRS = (
    ("foresight", "relay"),
    ("predict", "relay"),
    ("compensate", "relay"),
    ("combined", "relay"),
    ("combined", "predict"),
    ("combined", "compensate"),
    ("foresight", "combined"),
    ("foresight", "cadence"),
    ("predict", "cadence"),
    ("cadence", "relay"),
)
DELAYS = tuple(range(16, 41, 2))
COUNTS = (
    "alerts",
    "predicted",
    "brief",
    "brief_hit",
    "received",
    "slack",
    "brief_slack",
    "dropped_alerts",
    "lead_sum_ms",
    "early_moves",
    "brief_moves",
    "lifts_ms",
    "leads_ms",
    "residuals_ms",
    "limited",
    "dynamic_clipped",
    "joint_ticks",
    "channel_ms",
    "channel_ticks",
    "packet_skips",
    "blocked_near",
    "blocked_age",
    "pulses_with_lift",
    "lifts_received",
)
PEAKS = ("peak_lift", "peak_lead", "peak_residual", "channel_peak_ms")


def evaluate(wall, pulse, good, src, moved):
    """Match one same-side alert per onset, with independent receipt and motion clocks."""
    n = len(wall)
    require(
        np.isin(pulse, [-1, 0, 1]).all() and len(pulse) == len(moved) == n,
        "Invalid pulse",
    )
    alarms = np.flatnonzero(pulse >= 0)
    require(np.all(np.diff(alarms) >= 50), "Refractory failure")
    rx = np.full(n, n, int)
    np.minimum.at(rx, src, good)
    rows = []
    used = set()
    for side in range(2):
        t = np.flatnonzero(wall[:, side]) + 1
        if not len(t):
            continue
        for group in np.split(t, np.flatnonzero(np.diff(t) > 20) + 1):
            t0 = int(group[0])
            span = 2 * int(group[-1] - group[0] + 1)
            candidates = [
                int(a) for a in alarms if pulse[a] == side and 8 <= t0 - a <= 20
            ]
            r = dict(
                foot=side,
                onset_ms=2 * t0,
                span_ms=span,
                short=span <= 10,
                send_ms=None,
                receive_ms=None,
                move_ms=None,
            )
            if candidates:
                a = candidates[0]
                require(a not in used, "Duplicate prediction")
                used.add(a)
                r["send_ms"] = 2 * a
                if rx[a] < n:
                    r["receive_ms"] = 2 * int(rx[a])
                # A skipped trigger packet can still be followed by an applied ramp.
                # Restrict motion to source packets from this pulse, not a previous pulse.
                m = good[(src >= a) & (src < a + 30) & moved[good]]
                if len(m):
                    r["move_ms"] = 2 * int(m[0])
            rows.append(r)
    detected = [r for r in rows if r["send_ms"] is not None]

    def early(k):
        return [
            r
            for r in detected
            if r[k] is not None
            and r["onset_ms"] - r[k] >= ev.SCREEN["min_delivery_lead_ms"]
        ]

    def brief(entries):
        return sum(r["short"] for r in entries)

    result = dict(
        alerts=len(alarms),
        predicted=len(detected),
        brief=brief(rows),
        brief_hit=brief(detected),
        received=sum(r["receive_ms"] is not None for r in detected),
        slack=len(early("receive_ms")),
        brief_slack=brief(early("receive_ms")),
        dropped_alerts=int((rx[alarms] == n).sum()),
        lead_sum_ms=sum(r["onset_ms"] - r["send_ms"] for r in detected),
        early_moves=len(early("move_ms")),
        brief_moves=brief(early("move_ms")),
    )
    for dt in DELAYS:
        result[f"lead_{dt}"] = sum(r["onset_ms"] - r["send_ms"] == dt for r in detected)
    return result, sorted(rows, key=lambda r: r["onset_ms"])


def measure(root, r, threshold):
    base = pv.measure(root, r)
    check(root / r["drive_file"], r["drive_sha256"])
    drive = ev.read(root / r["drive_file"])
    require(
        drive["joint_ticks"] == 29 * r["ticks"]
        and not drive["invalid_inputs"]
        and drive["peak_output_ratio"] <= 1.000001,
        "Invalid drive",
    )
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
            "sensor_us",
            "seq",
            "cut",
            "bias",
            "phase",
            "holding_backup",
            "risk_l",
            "risk_r",
            "pulse",
            "near",
            "enabled",
            "actuator_ms",
            "policy_age_ms",
            "lift",
            "lead",
            "residual",
            "limit_count",
        ),
    )
    rx, good, src = pv.packets(p, d)
    mode = r["actor"][:-3]
    alerts = np.flatnonzero(d["pulse"] >= 0)
    scores = np.column_stack([d["risk_l"], d["risk_r"]])
    sides = d["pulse"][alerts].astype(int)
    require(
        np.isin(d["pulse"], [-1, 0, 1]).all()
        and np.all((scores >= 0) & (scores <= 1))
        and np.all(alerts > 0),
        "Bad output",
    )
    for at in (alerts, alerts - 1):
        require(
            np.all(scores[at, sides] >= threshold - 1e-6)
            and np.all(scores[at, sides] - scores[at, 1 - sides] > 0.079999),
            "Forecast threshold mismatch",
        )
    require(
        np.isin(d["enabled"], [0, 1]).all()
        and np.isin(d["near"], [0, 1]).all()
        and np.all(d["actuator_ms"][p["stop"] == 0] == r["budget_ms"]),
        "Age or gate",
    )
    intervention = d["bias"] > 1e-6
    if mode != "cadence":
        require(
            not np.any(d["cut"])
            and np.all((d["enabled"] * d["near"])[intervention] == 1)
            and np.all(d["policy_age_ms"][intervention] + r["budget_ms"] < 60)
            and np.all(d["bias"] <= d["lift"] + d["lead"] + d["residual"] + 1e-7),
            "Guard or magnitude",
        )
    if mode not in ("predict", "combined", "foresight"):
        require(not np.any(d["lift"]), "Unexpected lift")
    if mode not in ("compensate", "combined", "foresight") or not r["budget_ms"]:
        require(not np.any(d["lead"]), "Unexpected lead")
    if mode != "foresight" or not r["budget_ms"]:
        require(not np.any(d["residual"]), "Unexpected residual")
    lifetime = np.arange(len(d["pulse"])) - np.maximum.accumulate(
        np.where(d["pulse"] >= 0, np.arange(len(d["pulse"])), -1000)
    )
    require(
        np.all(lifetime[d["residual"] > 0] < 36)
        and np.all(lifetime[d["lift"] > 0] < 30),
        "Orphaned correction",
    )
    # Components are pre-projection requests in the received packet. Bias is the
    # absolute peak of the final joint correction, including any cancellation.
    seconds = {}
    for key in ("lift", "lead", "residual"):
        require(
            np.all((d[key] >= 0) & (d[key] <= ev.SCREEN["max_" + key + "_rad"])),
            "Component out of range",
        )
        seconds[key + "s_ms"] = 2 * int((d[key][src] > 1e-6).sum())
        seconds["peak_" + key] = float(d[key].max())
    moved = np.zeros(len(d["tick"]), bool)
    moved[good] = (d["lift"][src] > 1e-6) & (rx["bias"][good] > 1e-6)
    wall = np.column_stack((p["left_wall"], p["right_wall"])) > 0
    result, events = evaluate(wall, d["pulse"], good, src, moved)
    require(len(events) == base["events"], "Event reference mismatch")
    channel = (good - src) * 2
    # The forecaster renews proximity each tick, but the plant overlay renews
    # it only on a 50 Hz scan. Disclose the gap instead of counting requests
    # as actions. A final non-zero target can include lead and residual too.
    possible = (d["enabled"][alerts] > 0) & (d["near"][alerts] > 0)
    envelope = np.flatnonzero(d["lift"] > 1e-6)
    accepted = src[moved[good]]

    def count_pulses(ticks):
        return sum(bool(np.any((ticks >= k) & (ticks < k + 30))) for k in alerts)

    base.update(
        **result,
        **seconds,
        limited=int(d["limit_count"].sum()),
        dynamic_clipped=drive["dynamic_clipped"],
        joint_ticks=drive["joint_ticks"],
        drive_sha256=r["drive_sha256"],
        channel_ms=int(channel.sum()),
        channel_ticks=len(channel),
        channel_peak_ms=int(channel.max(initial=0)),
        packet_skips=int(np.maximum(np.diff(src) - 1, 0).sum()),
        blocked_near=int((d["near"][alerts] == 0).sum()),
        blocked_age=int(((~possible) & (d["near"][alerts] > 0)).sum()),
        pulses_with_lift=count_pulses(envelope),
        lifts_received=count_pulses(accepted),
    )
    return base, dict(
        actor=r["actor"],
        case=r["case"],
        group=r["group"],
        events=events,
        alerts=[[int(k * 2), int(d["pulse"][k])] for k in alerts],
    )


def summarize(rows):
    out = pv.subset(rows)
    for k in COUNTS:
        out[k] = sum(r[k] for r in rows)
    for k in PEAKS:
        out[k] = max(r[k] for r in rows)
    leads = [k for k in DELAYS for _ in range(sum(r[f"lead_{k}"] for r in rows))]
    require(
        len(leads) == out["predicted"] and sum(leads) == out["lead_sum_ms"],
        "Lead histogram",
    )

    def fraction(a, b):
        return out[a] / out[b] if out[b] else None

    out.update(
        forecast_precision=fraction("predicted", "alerts"),
        forecast_recall=fraction("predicted", "events"),
        brief_recall=fraction("brief_hit", "brief"),
        forecast_false=out["alerts"] - out["predicted"],
        lead_median_ms=float(np.median(leads)) if leads else None,
        mean_channel_ms=fraction("channel_ms", "channel_ticks"),
    )
    return out


def aggregate(rows):
    index = {(r["actor"], r["case"]): r for r in rows}
    cases = ev.matrix()
    require(
        len(rows) == len(index) == 492
        and set(index) == {(a, c["case"]) for a in ev.ACTORS for c in cases},
        "Incomplete matrix",
    )
    for c in cases:
        for a in ev.ACTORS:
            r = index[a, c["case"]]
            require(
                all(r[k] == c[k] for k in ("scene", "course", "group"))
                and r["profile"] == ("noise" if c.get("stress") else c["profile"])
                and r["clean_pass"] == (r["passed"] and not (r["pit"] or r["wall"]))
                and not (r["passed"] and (r["fall"] or r["stop"]))
                and 0
                <= r["brief_moves"]
                <= r["brief_hit"]
                <= min(r["brief"], r["predicted"])
                and 0
                <= r["slack"]
                <= r["received"]
                <= r["predicted"]
                <= min(r["alerts"], r["events"])
                and r["early_moves"] <= r["predicted"]
                and 0 <= r["active_ms"] <= 2 * r["ticks"]
                and 0
                <= r["lifts_received"]
                <= r["pulses_with_lift"]
                <= r["alerts"] - r["blocked_near"] - r["blocked_age"]
                and r["joint_ticks"] == 29 * r["ticks"],
                "Invalid episode",
            )
    stats = {}
    for group in (*ev.GROUPS, "new", "delayed"):
        groups = {
            "new": ("clean", "primary", "noise"),
            "delayed": ("primary", "noise", "dynamic", "jitter", "both"),
        }.get(group, (group,))
        keys = [(c["case"], s) for c in cases if c["group"] in groups for s in ev.SEEDS]
        arms = {a: [index[a + "_" + s, k] for k, s in keys] for a in ev.ARMS}
        stats[group] = dict(
            n=len(keys),
            arms={k: summarize(v) for k, v in arms.items()},
            pairs={
                a + "_vs_" + b: pv.pair(list(zip(arms[a], arms[b], strict=True)))
                for a, b in PAIRS
            },
        )
    return stats


def decide(stats):
    limits = ev.SCREEN
    ref = stats["new"]["arms"]["relay"]
    gates = {
        k: (ref[k] or 0) >= limits["min_" + v]
        for k, v in (
            ("forecast_precision", "alarm_precision"),
            ("forecast_recall", "event_recall"),
            ("brief_recall", "short_recall"),
        )
    }
    for group in ev.GROUPS:
        data = stats[group]
        x = data["arms"]["foresight"]
        gates[group + "_stops"] = x["stop"] <= limits["max_stops"]
        gates[group + "_bounds"] = x["max_bias"] <= limits["max_bias_rad"]
        for arm in ("relay", "cadence"):
            other = data["arms"][arm]
            key = group + "_" + arm
            if group == "nongap":
                gates[key + "_silent"] = (
                    not x["active"]
                    and data["pairs"]["foresight_vs_" + arm]["identical"] == data["n"]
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


def main(root=ev.ROOT, review=ev.REVIEW):
    audit = ev.read(root.parent / "audit.json")
    check(root / "summary.json", audit["summary_sha256"])
    check(root / "matrix.json", audit["matrix_sha256"])
    plan = ev.read(root / "matrix.json")["protocol"]
    doc = ev.read(root / "summary.json")
    require(
        doc["complete"]
        and doc["matrix_sha256"] == audit["matrix_sha256"]
        and audit["native_regenerated"]
        and audit["historical_matches"] == 20
        and audit["episodes"] == len(doc["episodes"]) == 492
        and plan["cases"] == ev.matrix()
        and plan["screen"] == ev.SCREEN,
        "Missing audit",
    )
    check(review / "fit.json", plan["fit_sha256"])
    for k, h in plan["sources"].items():
        check(Path(k), h)
    fit = ev.read(review / "fit.json")
    drive = ev.read(review / "drive.json")
    require(
        drive["capture_sha256"] == fit["capture_sha256"]
        and drive["header_sha256"] == plan["sources"]["tools/foresight_rt/lead.hpp"]
        and drive["weights_sha256"]
        == plan["sources"]["tools/foresight_rt/residual_weights.hpp"],
        "Different training inputs",
    )
    rows, events = zip(
        *(measure(root, r, fit["threshold"]) for r in doc["episodes"]), strict=True
    )
    require(sum(r["ticks"] for r in rows) == audit["ticks"], "Missing ticks")
    stats = aggregate(rows)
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
        drive_sha256=sha(review / "drive.json"),
        scoring_sha256={
            k: sha(Path(k))
            for k in (
                "tools/report_foresight.py",
                "tools/report_pivot.py",
                "tools/report_rebound.py",
            )
        },
        scope="Six arms, two policy seeds. Primary = 8+8 ms. New pools clean, primary and noise. Delayed pools primary, noise, dynamic, both, jitter. Use Relay for shadow accuracy. "
        "Fields alerts/predicted/received/slack count forecast pulses, exact 16..40 ms same-side onset matches, first pulse packet arrivals and arrivals at least 4 ms before onset. "
        "early_moves requires a received lift request AND nonzero final target change, not actual joint motion. Component durations are pre-projection in received packets. "
        "Legacy alarms/detected/delivered are reactive pulses; preview_ms is the legacy name for received target-bias duration. Pair arrays [candidate, reference].",
        **decide(stats),
    )
    write_json(review / "summary.json", report)
    print(audit)
    print("Failed", [k for k, v in report["gates"].items() if not v])


if __name__ == "__main__":
    main()
