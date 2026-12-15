"""Portable checks for Harbor timing receipts. No simulator or training history required."""

import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "review/g1-harbor"
PARENT = ROOT / "review/g1-confluence/routes.json"
MODES = ("base", "fast")
FAULTS = ("prior", "stale", "edge", "expired")
PHYSICAL = ("csv_sha256", "servo_sha256", "pose_sha256", "drive_sha256")
BUCKETS = ("already_late", "cpu", "elapsed", "combined")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def stats(series, limit=10000):
    v = sorted(series)
    if not v:
        return None
    require(all(math.isfinite(x) and x >= 0 for x in v), "Invalid duration")

    def quantile(q):
        pos = q * (len(v) - 1)
        i = int(pos)
        return v[i] + (pos - i) * (v[math.ceil(pos)] - v[i])

    return dict(
        n=len(v),
        p50=median(v),
        p95=quantile(0.95),
        p99=quantile(0.99),
        peak=v[-1],
        over=sum(x > limit for x in v),
    )


def verify_event(r):
    if "drop" not in r:
        return
    require(
        r["drop"] in range(5)
        and r["age_ms"] >= 0
        and r["age_ms"] % 2 == 0
        and r["wall_ms"] >= 0,
        "Bad request clock",
    )
    require(
        r["drop"] or (max(r["age_ms"], r["wall_ms"]) <= 10 and not r["primary_bad"]),
        "Invalid adoption",
    )
    require(not r["preferred"] or r["ready"], "Unpublished alternate")
    require(
        not r["ready"] or r["raced"] and not r["primary_bad"] and not r["refused"],
        "Stale alternate",
    )


def budget(primary_ns, alternate_ns, delay_ns=0):
    """CPU-only release sensitivity. One poll every 2 ms. No optional wait."""
    tick = 2_000_000
    ready = max(1, (primary_ns + delay_ns + tick - 1) // tick) * tick
    if ready > 10_000_000:
        return "expired"
    if alternate_ns is not None and alternate_ns + delay_ns <= ready:
        return "paired"
    return "primary"


def clock_sweep(samples):
    results = {}
    for delay in (0, 500, 1000, 2000):
        counts = dict(paired=0, primary=0, expired=0)
        for main, alt in samples:
            counts[budget(main, alt, delay * 1000)] += 1
        results[str(delay)] = counts
    return results


def review_fixed(data, parent):
    rows = data["rows"]
    panel = {(r["key"], r["mode"]): r for r in rows}
    known = {
        (r["case"] + "/" + r["actor"].split("_")[-1], r["actor"].split("_")[0]): r
        for r in parent["rows"]
        if r["group"] == "stress"
    }
    keys = {k for k, m in known if m == "cfjoint"}
    require(len(keys) == 12 and len(rows) == len(panel) == 28, "Incomplete replay")
    by_mode = {m: [] for m in MODES}
    paired = []
    clocks = {m: [] for m in MODES}
    changes = {}
    max_residual = 0.0
    for key in sorted(keys):
        for m in MODES:
            row = panel[key, m]
            baseline = known[key, "cfjoint"]
            require(
                all(row["hashes"][k] == baseline[k] for k in PHYSICAL), "Motion changed"
            )
            require(
                [r["drop"] for r in row["requests"]]
                == [r["drop"] for r in baseline["requests"]],
                "Drop sequence changed",
            )
            for r in row["requests"]:
                verify_event(r)
        row = panel[key, "fast"]
        for field, value in row["diagnostic_max_abs"].items():
            require(
                field == "maxResidual" and 0 <= value <= 1.0e-12, "Diagnostic drift"
            )
            changes[field] = max(changes.get(field, 0), value)
        probes = row["probe"]
        lanes = [
            (i, r["tick"], alt, r["signature"])
            for i, r in enumerate(row["requests"], 1)
            for alt in ([1, 0] if r["raced"] else [0])
        ]
        require(len(probes) == 26 * len(lanes), "Missing repeats")
        costs = {(v[0], v[2], v[3], v[4]): v[6] for v in probes}
        for i, (g, tick, alt, signature) in enumerate(lanes):
            lane = probes[26 * i : 26 * (i + 1)]
            for j, v in enumerate(lane):
                rep = j // 2 - 1
                require(
                    len(v) == 15
                    and v[:6] == [g, tick, alt, rep, (j % 2) ^ (rep & 1), signature],
                    "Mixed generation or ABBA order",
                )
                require(
                    v[6] > 0
                    and v[7] > 0
                    and v[8:14] == lane[0][8:14]
                    and 0 <= v[14] < 1.0e-7,
                    "Solver mismatch",
                )
                max_residual = max(max_residual, v[14])
            # Count every candidate that ran at least one whole-body projection.
            # Reject-only snapshots are still audited and timed separately.
            if not lane[0][12]:
                continue
            cpus = {}
            for m, mode in enumerate(MODES):
                samples = [v for v in lane if v[3] >= 0 and v[4] == m]
                by_mode[mode].extend(samples)
                if not alt:
                    clocks[mode].extend(
                        (v[6], costs.get((g, 1, v[3], m))) for v in samples
                    )
                cpus[mode] = median(v[6] for v in samples) / 1000
            paired.append(cpus)
    faults = {r["mode"]: r for r in rows if r["mode"] in FAULTS}
    require(set(faults) == set(FAULTS), "Missing fault")
    for mode, row in faults.items():
        for e in row["requests"]:
            verify_event(e)
        r = row["requests"][0]
        if mode == "prior":
            require(
                r["primary_bad"] and r["drop"] == 1 and not r["ready"], "Reused primary"
            )
        elif mode == "expired":
            require(r["wall_ms"] > 10 and r["drop"] == 2, "Expired plan")
        else:
            primary = known[row["key"], "cfbase"]
            require(
                r["refused"]
                and not r["ready"]
                and not r["drop"]
                and all(row["hashes"][h] == primary[h] for h in PHYSICAL),
                "Fallback drift",
            )
    return dict(
        pairs=len(keys),
        faults=list(faults),
        diagnostic_max_abs=changes,
        max_residual=max_residual,
        projected_lanes=len(paired),
        total_lanes=sum(len(r.get("probe", [])) for r in rows) // 26,
        lower_median_cpu=sum(p["fast"] < p["base"] for p in paired),
        cpu_ratio_median=median(p["fast"] / p["base"] for p in paired),
        projected_primary_poll_sensitivity={
            mode: clock_sweep(costs) for mode, costs in clocks.items()
        },
        planning_us={
            m: dict(
                cpu=stats(v[6] / 1000 for v in runs),
                wall=stats(v[7] / 1000 for v in runs),
            )
            for m, runs in by_mode.items()
        },
    )


def review_live(data, parent):
    rows = data["rows"]
    cases = [
        c["case"]
        for c in parent["protocol"]["cases"].values()
        if c["group"] == "stress"
    ]
    if data["study"] == "spot":
        cases = cases[:3]
    schedule = [
        (case + "/" + seed, m)
        for i, case in enumerate(cases)
        for j, seed in enumerate(("s1", "s2"))
        if data["study"] == "live" or j == i % 2
        for m in (
            MODES[::-1] if (i if data["study"] != "live" else i + j) % 2 else MODES
        )
    ]
    require([(r["key"], r["mode"]) for r in rows] == schedule, "Unpaired clock trial")
    out = {}
    for mode in MODES:
        arm = [r for r in rows if r["mode"] == mode]
        total = data["timing_us"][mode]
        events = [e for r in arm for e in r["requests"]]
        for r in arm:
            require(
                not r["no_play_excitation"]
                or (
                    r["stop"]
                    and not r["passed"]
                    and r["incomplete_servo"]["play_offset"] == 0
                ),
                "Unmarked stop before motion",
            )
            for e in r["requests"]:
                verify_event(e)
                if "drop" not in e:
                    continue
                require(
                    0 <= e["queue_us"]
                    and 0 <= e["read_us"]
                    and 0 < e["solve_us"]
                    and e["queue_us"] + e["solve_us"] + e["read_us"]
                    <= e["wall_ms"] * 1000 + 0.01,
                    "Worker and reader clock mismatch",
                )
            require(
                sum(r["late"][b] for b in BUCKETS)
                == r["timing_us"]["deadline"]["over"],
                "Missing late sample",
            )
        for name, s in total.items():
            groups = [r["timing_us"][name] for r in arm]
            require(
                s["n"] == sum(r["ticks"] for r in arm)
                and s["over"] == sum(g["over"] for g in groups)
                and s["peak"] == max(g["peak"] for g in groups)
                and 0 <= s["p50"] <= s["p95"] <= s["p99"] <= s["peak"],
                "Timing summary drift",
            )
        ready = [e for e in events if "drop" in e]
        counts = {
            k: sum(r[k] for r in arm)
            for k in (
                "ticks",
                "passed",
                "clean_pass",
                "stop",
                "fall",
                "no_play_excitation",
                "repeat_packet",
                "timeout",
                "fallback",
                "holding_backup",
                "held",
                "planBlocked",
                "orphanReleased",
            )
        }
        late = {b: sum(r["late"][b] for r in arm) for b in BUCKETS}
        out[mode] = dict(
            **counts,
            no_plan_episodes=sum(not r["requests"] for r in arm),
            before_first_plan_stop=sum(not r["requests"] and r["stop"] for r in arm),
            episodes=len(arm),
            load1_median=median(r["load1_start"] for r in arm),
            misses=total["deadline"]["over"],
            late=late,
            max_burst=max(r["late"]["max_burst"] for r in arm),
            posts=len(events),
            unread=len(events) - len(ready),
            admitted=sum(not e["drop"] for e in ready),
            drop_codes=[sum(e["drop"] == k for e in ready) for k in range(1, 5)],
            raced=sum(e["raced"] for e in ready),
            ready=sum(e["ready"] for e in ready),
            adopted_alternate=sum(e["preferred"] and not e["drop"] for e in ready),
            plan_us={
                k: stats(e[k] for e in ready)
                for k in ("queue_us", "cpu_us", "solve_us", "read_us")
            },
            timing_us=total,
        )
    return out


def compare_pairs(data):
    arms = {m: {r["key"]: r for r in data["rows"] if r["mode"] == m} for m in MODES}
    baseline, candidate = arms["base"], arms["fast"]
    require(baseline.keys() == candidate.keys(), "Pair coverage")

    def delta(value):
        d = [value(candidate[k]) - value(baseline[k]) for k in baseline]
        return dict(
            median=median(d),
            lower=sum(x < 0 for x in d),
            equal=sum(x == 0 for x in d),
            higher=sum(x > 0 for x in d),
        )

    return dict(
        pairs=len(baseline),
        deadline_p99_us=delta(lambda r: r["timing_us"]["deadline"]["p99"]),
        write_stage_p50_us=delta(lambda r: r["timing_us"]["telemetry_rx_write"]["p50"]),
        missed_fraction=delta(
            lambda r: r["timing_us"]["deadline"]["over"] / r["ticks"]
        ),
        first_request_only_one=sum(
            bool(candidate[k]["requests"]) != bool(baseline[k]["requests"])
            for k in baseline
        ),
        first_signature_matches=sum(
            1
            for k, r in candidate.items()
            if r["requests"]
            and baseline[k]["requests"]
            and "signature" in r["requests"][0]
            and r["requests"][0]["signature"]
            == baseline[k]["requests"][0].get("signature")
        ),
        new_stops=[
            k for k, r in candidate.items() if r["stop"] and not baseline[k]["stop"]
        ],
        new_falls=[
            k for k, r in candidate.items() if r["fall"] and not baseline[k]["fall"]
        ],
        lost_pass=[
            k for k, r in candidate.items() if not r["passed"] and baseline[k]["passed"]
        ],
    )


def review():
    parent = json.loads(PARENT.read_bytes())
    data = {
        k: json.loads((OUT / f"time_{k}.json").read_bytes())
        for k in ("fixed", "busy", "live", "spot")
    }
    fixed = data["fixed"]
    require(
        data["spot"]["spot_source"] == digest(ROOT / "tools/harbor_time_spot.py"),
        "Wrong follow-up source",
    )
    for k, d in data.items():
        require(
            d["study"] == k
            and d["native"] == fixed["native"]
            and d["sources"] == fixed["sources"]
            and d["reference"] == digest(PARENT),
            "Mixed native builds",
        )
    for p, h in fixed["sources"].items():
        require(digest(ROOT / p) == h, "Source changed " + p)
    return dict(
        fixed=review_fixed(fixed, parent),
        paired={k: compare_pairs(data[k]) for k in ("busy", "live", "spot")},
        **{k: review_live(data[k], parent) for k in ("busy", "live", "spot")},
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--write", action="store_true")
    report = review()
    if cli.parse_args().write:
        (OUT / "time_summary.json").write_bytes(
            (json.dumps(report, indent=2, allow_nan=False) + "\n").encode()
        )
    else:
        require(
            report == json.loads((OUT / "time_summary.json").read_bytes()),
            "Stale summary",
        )
    print(json.dumps(report["fixed"], indent=2))
    for key in ("busy", "live", "spot"):
        for mode, s in report[key].items():
            print(key, mode, s["misses"], s["ticks"], s["late"], s["drop_codes"])
