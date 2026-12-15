"""Reconstruct Anchor's matrix, control contract, and fixed first-alert screen."""

from __future__ import annotations
import argparse
import csv
from pathlib import Path
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from tools import eval_anchor as ev, anchor_edge as ge, report_span as parent
from tools import report_reach as base
from tools.step_data import check, sha
from tools.servo_stress import require
from tools.train_step import write_json

PAIRS = ge.PAIRS
POOLS = parent.POOLS
POWERED = GUARDED = ev.ARMS[1:]
prev = parent.prev


pv = parent.pv
LIP = parent.LIP
EXTRA = base.EXTRA + ge.EXTRA
SEQUENCE = (
    "previews",
    "prepared",
    "confirmations",
    "suppressed",
    "warmed",
    "vetoes",
    "lagged",
    "lagged_ms",
)


def stages(d, mode, starts):
    dual = mode in ev.DUAL
    a, e = d["adaptive"], d["long_hit"]
    probe = d["preview"]
    gate = d["gate"]
    allowed = (d["enabled"] == 1) & (d["near"] == 1)
    require(
        np.isin(probe, range(-1, 6)).all()
        and np.isin(gate, range(len(ge.REASONS))).all()
        and np.array_equal(probe >= 0, dual & allowed & (e >= 0) & (a < 0))
        and np.array_equal(gate > 0, dual & (a >= 0))
        and np.all(d["trigger"][probe >= 0] < 0)
        and not starts[probe >= 0].any(),
        "Undeclared preview or confirmation",
    )
    if dual:
        require(
            np.array_equal(d["trigger"], np.where(gate == 1, a, -1)),
            "Acted on unconfirmed cue",
        )
        # Validate the two heads with their original contracts. The chosen
        # horizon is the adaptive one, even when confirmation denies dispatch.
        take = base.triggers(dict(d, trigger=a), "pose")
        seed = None
        for i in np.flatnonzero((probe >= 0) | (a >= 0)):
            if probe[i] >= 0:
                seed = i if probe[i] == 0 else None
                continue
            if seed is not None and not allowed[seed : i + 1].all():
                seed = None
            reason = 2
            if seed is not None:
                age = int(i - seed) * 2
                delta = age + d["eta"][i] - d["long_eta"][seed]
                require(
                    d["prime_age"][i] == age
                    and d["prime_eta"][i] == d["long_eta"][seed]
                    and abs(delta - d["discrepancy"][i]) < 0.0001,
                    "Mismatched draft timing",
                )
                if a[i] != e[seed]:
                    reason = 3
                elif not 8 <= age <= 110:
                    reason = 4
                elif abs(delta) > 24:
                    reason = 5
                elif (
                    d["preview_epoch"][seed] <= 0
                    or d["preview_epoch"][seed] != d["epoch"][i - 1]
                ):
                    reason = 6
                elif (
                    d["eta"][i] - d["lag_ms"][i] < 40
                    or d["policy_age_ms"][i] + d["lag_ms"][i] >= 60
                ):
                    reason = 7
                elif d["peak_speed"][i] >= 11:
                    reason = 8
                else:
                    reason = 1
            require(gate[i] == reason, "Gate replay mismatch")
            seed = None
    else:
        alias = {"reserve": "reach", "short": "pose"}.get(mode, mode)
        take = base.triggers(d, alias)
    # Short and all preview branches share Reach's coordination limits.
    if mode in ("relay", "tide", "reach"):
        base.motion(d, mode, starts)
    else:
        raw = d["candidate"]
        require(
            np.isin(raw[starts] % 100, (*range(11), 12, 13)).all()
            and np.all(raw[starts] < 114)
            and np.all(raw[starts] >= 0)
            and np.array_equal(d["veto"], starts & (raw >= 100))
            and np.array_equal(d["use_warm"], starts & (raw >= 0) & (raw % 100 >= 12))
            and (dual or not d["use_warm"].any()),
            "Invalid warm solution",
        )
        base.motion(dict(d, candidate=np.minimum(10, raw % 100)), "reach", starts)
    lag, bus = d["lag_ms"], d["actuator_ms"]
    active = d["stage"] > 0
    mark = np.maximum.accumulate(np.where(starts, np.arange(len(active)), 0))
    require(
        np.all((lag >= bus) & (lag <= np.minimum(20, bus + 6.00001)))
        and (mode in ev.LAG or np.array_equal(lag, bus))
        and not lag[bus == 0].any()
        and np.array_equal(d["used_ms"][active], lag[mark[active]])
        and np.all((d["load_p"] >= 0) & (d["load_p"] <= 1))
        and (mode in ev.BODY or (not d["tilt_change"].any() and not d["load_p"].any())),
        "Incorrect actuator or support path",
    )
    return take


def measure(root, r, threshold):
    for field, key in ev.HASHES.items():
        check(root / r[field], r[key])
    p = pv.read(root / r["csv"], prev.PLANT)
    d = pv.read(root / r["diag"], prev.DIAG + LIP + EXTRA)
    rx, good, src = pv.packets(p, d)
    mode = r["actor"][:-3]
    n = len(p["t"])
    require(
        n == r["ticks"] and all(np.isfinite(v).all() for v in d.values()),
        "Corrupt trace",
    )
    starts = base.validate(
        d, "relay" if mode == "relay" else "reach", threshold, r["budget_ms"]
    )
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
    take = stages(d, mode, starts)
    detail["decisions"] = [
        dict(
            tick=int(i),
            leg=int(d["adaptive"][i]),
            long_leg=int(d["long_hit"][i]),
            **{k: float(d[k][i]) for k in ge.EXTRA},
        )
        for i in np.flatnonzero((d["preview"] >= 0) | (d["gate"] > 0))
    ]
    row.update(
        previews=int(np.sum(d["preview"] >= 0)),
        prepared=int(np.sum(d["preview"] == 0)),
        confirmations=int(np.sum(d["gate"] == 1)),
        suppressed=int(np.sum(d["gate"] > 1)),
        warmed=int(np.sum(d["use_warm"])),
        vetoes=int(np.sum(d["veto"])),
        lagged=int(np.sum(starts & (d["lag_ms"] > d["actuator_ms"]))),
        lagged_ms=int(2 * np.sum(d["lag_ms"] > d["actuator_ms"])),
    )
    detail["early"] = [
        [2 * int(i), int(d["long_hit"][i]), float(d["long_eta"][i])]
        for i in np.flatnonzero(d["long_hit"] >= 0)
    ]
    row.update(
        triggers=int(np.sum(d["trigger"] >= 0)),
        early_plans=int(np.sum(starts & take)),
        alternatives=int(np.sum(starts & (d["candidate"] > 0))),
        forwards=int(np.sum(starts & (d["place_mm"] > 0))),
        peak_stance=float(d["stance"].max()),
        peak_waist=float(d["waist"].max()),
        stance_ms=2 * int(np.count_nonzero(d["stance"][src])),
        waist_ms=2 * int(np.count_nonzero(d["waist"][src])),
    )
    for plan in detail["plans"]:
        t = plan["tick"]
        plan.update(
            advanced=bool(take[t]), **{k: float(d[k][t]) for k in EXTRA + ["goal"]}
        )
    return row, detail


def totals(rows):
    v = parent.totals(rows)
    for k in (
        "triggers",
        "early_plans",
        "alternatives",
        "forwards",
        "stance_ms",
        "waist_ms",
        *SEQUENCE,
    ):
        v[k] = sum(r[k] for r in rows)
    for k in ("peak_stance", "peak_waist"):
        v[k] = max(r[k] for r in rows)
    return v


def aggregate(rows, events):
    cases = ev.matrix()
    expected = {(a, c["case"]) for a in ev.ACTORS for c in cases}

    def index(items):
        ix = {(r["actor"], r["case"]): r for r in items}
        require(
            set(ix) == expected and len(items) == len(ix) == 720,
            "Incomplete Anchor study",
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
                and r["previews"] + r["confirmations"] + r["suppressed"]
                == len(item["decisions"])
                and 0
                <= r["warmed"]
                <= r["confirmations"]
                <= r["prepared"]
                <= r["previews"]
                and (actor[:-3] not in ev.DUAL or r["confirmations"] == r["triggers"])
                and r["plans"] == len(item["plans"])
                and r["rejects"]
                == sum(
                    r[k] for k in ("busy", "low", "blocked", "invalid", "infeasible")
                )
                and (actor[:-3] in GUARDED or not r["blocked"])
                and (
                    actor[:-3] == "relay" or r["triggers"] == r["plans"] + r["rejects"]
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
    p = s["pairs"]["anchor_vs_tide"]
    z = s["arms"]["anchor"]
    gates = dict(
        coverage=z["received"] >= limits["min_coverage"] * max(s["matched"], 1),
        confirmed=z["confirmed"] >= limits["min_confirmed"],
        precision=z["correct"]
        >= limits["min_first_precision"] * max(z["confirmed"], 1),
        matched=p["paired_edge_count"] >= limits["min_matched"],
        clearance=(p["median_delta_edge_mm"] or 0) >= limits["min_lift_mm"],
        sustained=p["clear_120_gain"] - p["clear_120_loss"] >= limits["min_clear_gain"],
    )
    for g in ev.GROUPS:
        data = stats[g]
        x = data["arms"]["anchor"]
        gates[g + "_stops"] = x["stop"] <= limits["max_stops"]
        gates[g + "_bounds"] = (
            x["peak_bias"] <= limits["max_bias_rad"]
            and x["peak_ff"] <= limits["max_ff_nm"]
            and x["peak_stance"] <= limits["max_stance_rad"]
            and x["peak_waist"] <= limits["max_waist_rad"]
        )
        for a in ("tide", "reach", "short", "relay"):
            key = g + "_" + a
            if g == "nongap":
                gates[key + "_silent"] = (
                    not x["active"]
                    and data["pairs"]["anchor_vs_" + a]["identical"] == data["n"]
                )
                continue
            y = data["arms"][a]
            gates[key + "_pass"] = (
                x["passed"] - y["passed"]
                >= limits[
                    "min_primary_gain"
                    if g == "primary"
                    else "min_queued_gain"
                    if g == "both"
                    else "min_other_gain"
                ]
            )
            gates[key + "_fall"] = x["fall"] - y["fall"] <= limits["max_extra_falls"]
    for a in ("tide", "reach", "short", "relay"):
        gaps = stats["gaps"]["arms"]
        gates[a + "_clean"] = (
            gaps["anchor"]["clean_pass"] - gaps[a]["clean_pass"]
            >= limits["min_clean_gain"]
        )
    return dict(gates=gates, meets_screen=all(gates.values()), promote=False)


def main(root=ev.ROOT, review=ev.REVIEW, wait_s=0):
    lineage = {k + "_sha256": sha(root / (k + ".json")) for k in ("matrix", "summary")}
    plan = ev.read(root / "matrix.json")["protocol"]
    doc = ev.read(root / "summary.json")
    require(
        doc["complete"]
        and doc["matrix_sha256"] == lineage["matrix_sha256"]
        and len(doc["episodes"]) == 720
        and plan["cases"] == ev.matrix()
        and plan["screen"] == ev.SCREEN,
        "Incomplete matrix",
    )
    check(
        ev.prior_stage.prior_stage.prior_stage.prior_stage.REVIEW / "fit.json",
        plan["fit_sha256"],
    )
    for k, h in plan["sources"].items():
        check(Path(k), h)
    fit = ev.read(
        ev.prior_stage.prior_stage.prior_stage.prior_stage.REVIEW / "fit.json"
    )
    with ThreadPoolExecutor(4) as pool:
        rows, events = zip(
            *pool.map(lambda r: measure(root, r, fit["threshold"]), doc["episodes"]),
            strict=True,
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
        and audit["historical_matches"] == 24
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
        and all(sha(Path(k)) == v for k, v in edge["sources"].items())
        and ge.aggregate(edge["rows"]) == edge["stats"],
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
                "tools/report_anchor.py",
                "tools/report_reach.py",
                "tools/report_span.py",
                "tools/report_arc.py",
                "tools/report_pivot.py",
                "tools/report_rebound.py",
            )
        },
        scope="Paired SIL only. Six new gap groups each on the same five courses and two seeds. Historical and nongap cases separate. Position and feedforward durations count received packets. Frozen screen vs Relay, Tide, Reach and Short. No promotion.",
        **decide(stats, edge),
    )
    write_json(review / "summary.json", report)
    print(audit)
    print("Failed", [k for k, v in report["gates"].items() if not v])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--wait-audit", type=int, default=0, metavar="SECONDS")
    main(wait_s=cli.parse_args().wait_audit)
