"""Reconstruct Tide's matrix, control contract, and fixed first-alert screen."""

from __future__ import annotations
import argparse
import csv
from pathlib import Path
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from tools import eval_tide as ev, tide_edge as ge, report_span as parent
from tools.step_data import check, sha
from tools.servo_stress import require
from tools.train_step import write_json

PAIRS = ge.PAIRS
POOLS = parent.POOLS
POWERED = GUARDED = ev.ARMS[1:]
prev = parent.prev


def extra(d, mode):
    require(
        np.all(np.abs(d["dz_mm"]) <= 90.00001)
        and np.all(np.abs(d["old_dz_mm"]) <= 45.00001)
        and not d["dz_mm"][d["adaptive"] < 0].any(),
        "Invalid displacement forecast",
    )
    started = (d["trigger"] >= 0) & (d["skip"] == 0)
    n = d["segments"]
    if mode in ("sweep", "flow", "guard", "tide"):
        require(
            np.isin(n, range(9)).all()
            and (n[started] >= 1).all()
            and not n[d["trigger"] < 0].any()
            and np.all(d["second"] >= 0)
            and np.all(d["second"] <= 0.018001)
            and np.allclose(
                d["shortfall"][started],
                np.maximum(0, -d["bound_mm"][started]),
                atol=1e-5,
            ),
            "Broken continuous section",
        )
    else:
        require(
            not any(d[k].any() for k in ("segments", "second", "bound_mm")),
            "Ablation violated",
        )
    return started


def measure(root, r, threshold):
    arm, seed = r["actor"].rsplit("_", 1)
    # All interventions use precisely Span's guarded drive contract. Preserve
    # actual actor keys in outputs, and reuse its verified packet accounting.
    require(arm in ev.ARMS, "Unknown mode")
    alias = r if arm == "relay" else dict(r, actor="span_" + seed)
    row, events = parent.measure(root, alias, threshold)
    row["actor"] = events["actor"] = r["actor"]
    d = ge.toe.columns(
        (root / r["diag"]).read_bytes(),
        (
            "adaptive",
            "trigger",
            "skip",
            "dz_mm",
            "old_dz_mm",
            "bound_mm",
            "second",
            "segments",
            "shortfall",
        ),
    )
    starts = extra(d, arm)
    require(int(starts.sum()) == row["plans"], "Start count")
    for plan in events["plans"]:
        for key in ("dz_mm", "old_dz_mm", "bound_mm", "second", "segments"):
            plan[key] = float(d[key][plan["tick"]])
    return row, events


def totals(rows):
    return parent.totals(rows)


def aggregate(rows, events):
    cases = ev.matrix()
    expected = {(a, c["case"]) for a in ev.ACTORS for c in cases}

    def index(items):
        ix = {(r["actor"], r["case"]): r for r in items}
        require(
            set(ix) == expected and len(items) == len(ix) == 560,
            "Incomplete Tide study",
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
    p = s["pairs"]["tide_vs_span"]
    z = s["height"]
    gates = dict(
        forecasts=z["tide"]["pre"]["rmse"]
        <= limits["max_height_ratio"] * z["static"]["pre"]["rmse"],
        matched=p["paired_edge_count"] >= limits["min_matched"],
        clearance=(p["median_delta_edge_mm"] or 0) >= limits["min_lift_mm"],
        sustained=p["clear_120_gain"] - p["clear_120_loss"] >= limits["min_clear_gain"],
    )
    for g in ev.GROUPS:
        data = stats[g]
        x = data["arms"]["tide"]
        gates[g + "_stops"] = x["stop"] <= limits["max_stops"]
        gates[g + "_bounds"] = (
            x["peak_bias"] <= limits["max_bias_rad"]
            and x["peak_ff"] <= limits["max_ff_nm"]
        )
        for a in ("span", "relay"):
            key = g + "_" + a
            if g == "nongap":
                gates[key + "_silent"] = (
                    not x["active"]
                    and data["pairs"]["tide_vs_" + a]["identical"] == data["n"]
                )
                continue
            y = data["arms"][a]
            gates[key + "_pass"] = (
                x["passed"] - y["passed"]
                >= limits["min_primary_gain" if g == "primary" else "min_other_gain"]
            )
            gates[key + "_fall"] = x["fall"] - y["fall"] <= limits["max_extra_falls"]
    for a in ("span", "relay"):
        gaps = stats["gaps"]["arms"]
        gates[a + "_clean"] = (
            gaps["tide"]["clean_pass"] - gaps[a]["clean_pass"]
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
    check(ev.prior_stage.prior_stage.REVIEW / "fit.json", plan["fit_sha256"])
    for k, h in plan["sources"].items():
        check(Path(k), h)
    fit = ev.read(ev.prior_stage.prior_stage.REVIEW / "fit.json")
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
                "tools/report_tide.py",
                "tools/report_span.py",
                "tools/report_arc.py",
                "tools/report_pivot.py",
                "tools/report_rebound.py",
            )
        },
        scope="Paired SIL only. Six new gap groups each on the same five courses and two seeds. Historical and nongap cases separate. Position and feedforward durations count received packets. Frozen screen vs Relay and Span. No promotion.",
        **decide(stats, edge),
    )
    write_json(review / "summary.json", report)
    print(audit)
    print("Failed", [k for k, v in report["gates"].items() if not v])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--wait-audit", type=int, default=0, metavar="SECONDS")
    main(wait_s=cli.parse_args().wait_audit)
