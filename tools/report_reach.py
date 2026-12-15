"""Reconstruct Reach's matrix, control contract, and fixed first-alert screen."""

from __future__ import annotations
import argparse
import csv
from pathlib import Path
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from tools import eval_reach as ev, reach_edge as ge, report_span as parent
from tools.step_data import check, sha
from tools.servo_stress import require
from tools.train_step import write_json

PAIRS = ge.PAIRS
POOLS = parent.POOLS
POWERED = GUARDED = ev.ARMS[1:]
prev = parent.prev


pv = parent.pv
LIP = parent.LIP
EXTRA = (
    "dz_mm old_dz_mm bound_mm second segments long_hit long_eta early_l early_r "
    "chosen_eta model_mm seed_mm fore_mm place_mm candidate stance waist support_z path_delta"
).split()


def triggers(d, mode):
    a = d["adaptive"]
    e = d["long_hit"]
    source = np.flatnonzero(e >= 0)
    foot = e[source].astype(int)
    probs = np.stack((d["early_l"], d["early_r"]), axis=1)
    require(
        np.isin(e, [-1, 0, 1]).all()
        and np.all(source > 0)
        and np.all(np.diff(source) >= 50)
        and np.all((probs >= 0) & (probs <= 1))
        and np.all(
            (d["enabled"][source] == 1)
            & (d["near"][source] == 1)
            & (d["holding_backup"][source] == 0)
        )
        and np.all(
            (d["long_eta"][source] >= 106.999) & (d["long_eta"][source] <= 154.001)
        )
        and not d["long_eta"][e < 0].any()
        and all(
            np.all(probs[t, foot] >= 0.89 - 1e-6)
            and np.all(probs[t, foot] - probs[t, 1 - foot] > 0.08 - 1e-6)
            for t in (source, source - 1)
        ),
        "Invalid long alarm",
    )
    take = (a < 0) & (e >= 0) & (mode in ge.ADVANCE)
    wanted = np.where(take, e, a)
    require(
        np.array_equal(d["trigger"], wanted if mode != "relay" else np.full_like(a, -1))
        and np.array_equal(d["chosen_eta"], np.where(take, d["long_eta"], d["eta"]))
        and np.all(np.abs(d["dz_mm"]) <= 90.00001)
        and not d["dz_mm"][wanted < 0].any(),
        "Wrong alarm arbitration",
    )
    return take


def motion(d, mode, starts):
    optimized = mode in ("track", "early", "place", "reach")
    require(
        np.isin(d["segments"], range(9)).all()
        and np.all(d["segments"][starts] >= 1)
        and not d["segments"][d["trigger"] < 0].any()
        and np.all((d["second"] >= 0) & (d["second"] <= 0.018001))
        and np.allclose(
            d["shortfall"][starts], np.maximum(0, -d["bound_mm"][starts]), atol=1e-5
        )
        and (not optimized or np.isin(d["candidate"][starts], range(11)).all())
        and (optimized or (np.all(d["candidate"] == -1) and not d["model_mm"].any()))
        and np.all((d["place_mm"] >= 0) & (d["place_mm"] <= 18.0001))
        and (mode in ("place", "reach") or not d["place_mm"].any()),
        "Invalid candidate selection",
    )
    for k in ("stance", "waist"):
        v = d[k]
        require(
            np.all((v >= 0) & (v <= ev.SCREEN["max_" + k + "_rad"]))
            and np.all(v <= d["bias"])
            and not v[d["stage"] == 0].any()
            and (mode == "reach" or not v.any()),
            "Coordination authority",
        )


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

    require(
        np.all(d["actuator_ms"] == budget)
        and np.all((d["window"] >= 52) & (d["window"] <= 108))
        and np.isin(d["stage"], [0, 1, 2, 3]).all()
        and np.isin(d["skip"], [0, 1, 2, 3, 4, 5]).all()
        and np.isin(d["leg"][active], [0, 1]).all()
        and np.all(d["leg"][~active] == -1)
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
    d = pv.read(root / r["diag"], prev.DIAG + LIP + EXTRA)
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
    take = triggers(d, mode)
    motion(d, mode, starts)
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
            set(ix) == expected and len(items) == len(ix) == 560,
            "Incomplete Reach study",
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
    p = s["pairs"]["reach_vs_tide"]
    z = s["pairs"]["reach_vs_track"]["receipt"]
    gates = dict(
        receipt=(z["median_gain_ms"] or 0) >= limits["min_early_gain_ms"],
        coverage=z["gained"] >= z["lost"],
        matched=p["paired_edge_count"] >= limits["min_matched"],
        clearance=(p["median_delta_edge_mm"] or 0) >= limits["min_lift_mm"],
        sustained=p["clear_120_gain"] - p["clear_120_loss"] >= limits["min_clear_gain"],
    )
    for g in ev.GROUPS:
        data = stats[g]
        x = data["arms"]["reach"]
        gates[g + "_stops"] = x["stop"] <= limits["max_stops"]
        gates[g + "_bounds"] = (
            x["peak_bias"] <= limits["max_bias_rad"]
            and x["peak_ff"] <= limits["max_ff_nm"]
            and x["peak_stance"] <= limits["max_stance_rad"]
            and x["peak_waist"] <= limits["max_waist_rad"]
        )
        for a in ("tide", "pose", "relay"):
            key = g + "_" + a
            if g == "nongap":
                gates[key + "_silent"] = (
                    not x["active"]
                    and data["pairs"]["reach_vs_" + a]["identical"] == data["n"]
                )
                continue
            y = data["arms"][a]
            gates[key + "_pass"] = (
                x["passed"] - y["passed"]
                >= limits["min_primary_gain" if g == "primary" else "min_other_gain"]
            )
            gates[key + "_fall"] = x["fall"] - y["fall"] <= limits["max_extra_falls"]
    for a in ("tide", "pose", "relay"):
        gaps = stats["gaps"]["arms"]
        gates[a + "_clean"] = (
            gaps["reach"]["clean_pass"] - gaps[a]["clean_pass"]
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
        and len(doc["episodes"]) == 560
        and plan["cases"] == ev.matrix()
        and plan["screen"] == ev.SCREEN,
        "Incomplete matrix",
    )
    check(
        ev.prior_stage.prior_stage.prior_stage.REVIEW / "fit.json", plan["fit_sha256"]
    )
    for k, h in plan["sources"].items():
        check(Path(k), h)
    fit = ev.read(ev.prior_stage.prior_stage.prior_stage.REVIEW / "fit.json")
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
                "tools/report_reach.py",
                "tools/report_span.py",
                "tools/report_arc.py",
                "tools/report_pivot.py",
                "tools/report_rebound.py",
            )
        },
        scope="Paired SIL only. Six new gap groups each on the same five courses and two seeds. Historical and nongap cases separate. Position and feedforward durations count received packets. Frozen screen vs Relay, Tide and Pose. No promotion.",
        **decide(stats, edge),
    )
    write_json(review / "summary.json", report)
    print(audit)
    print("Failed", [k for k, v in report["gates"].items() if not v])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--wait-audit", type=int, default=0, metavar="SECONDS")
    main(wait_s=cli.parse_args().wait_audit)
