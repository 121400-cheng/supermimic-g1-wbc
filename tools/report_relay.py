"""Rebuild paired outcomes, actuator exposure and the fail-closed Relay screening decision."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from tools import eval_relay as ev
from tools import relay_realtime as scheduler
from tools.horizon_effort import intact, trace
from tools.report_stride import FIELDS, compare
from tools.servo_stress import require
from tools.step_data import check, sha
from tools.train_step import write_json

MATRIX = "771c628a4f6ec27ca6c995caafda4599cc765423b8f0bd316d42873a44bf7e3e"
EXTRA = ("peak_torque_request_over_limit", "saturated_joint_fraction", "full_clip_ms", "common_ms", "common_clip_ms",
         "first_wall_ms", "peak_ms", "before_wall_clip_ms", "on_wall_clip_ms", "after_wall_clip_ms")
METRICS = ("passed", "clean_pass", "fall", "stop", "wall", "pit")
STRATA = ("regression", "primary", "noise")


def stratum(row):
    return "regression" if row["split"] == "regression" else "noise" if row["profile"] == "noise" else "primary"


def wall_timing(a):
    """Partition by each arm's own contacts. Times mark the end of each 2 ms logging interval."""
    wall = a[:, 7:9].any(axis=1)
    seen = np.logical_or.accumulate(wall)
    clip = a[:, 2] > 0
    return dict(first_wall_ms=2*(1+int(wall.argmax())) if wall.any() else None,
                peak_ms=2*(1+int(a[:, 1].argmax())),
                before_wall_clip_ms=2*int((clip & ~seen).sum()),
                on_wall_clip_ms=2*int((clip & wall).sum()),
                after_wall_clip_ms=2*int((clip & seen & ~wall).sum()))


def table(folder, records):
    rows = [dict(r, profile="noise" if r.get("stress") else r["profile"]) for r in records]
    groups = {}
    for r in rows:
        if r["scene"] == "stairs":
            # The stair evaluator only reports contact levels. Recover both PD metrics
            # from the original controller trace, just as for the gap and flat trials.
            path = folder/r["csv"]
            check(path, r["csv_sha256"])
            with path.open(encoding="ascii") as stream:
                fields = stream.readline().strip().split(",")
                a = np.loadtxt(stream, delimiter=",", usecols=[fields.index(k) for k in ("peak_ratio", "saturated")])
            require(len(a) == r["ticks"] and np.isfinite(a).all() and np.isin(a[:, 1], np.arange(30)).all(),
                    "Invalid stair telemetry")
            r.update(peak_torque_request_over_limit=float(a[:, 0].max()), saturated_joint_fraction=float(a[:, 1].mean()/29))
        if r["scene"] == "gap":
            groups.setdefault((r["case"], r["actor"][-2:]), []).append(r)
    for group in groups.values():
        # Using the earliest event across all six arms gives every pair the SAME interval.
        logs = [trace(folder, r) for r in group]
        end = min(intact(a) for a in logs)
        require(end > 0 and len(group) == len(ev.ROLES), "No common interval")
        for r, a in zip(group, logs, strict=True):
            r.update(wall_timing(a))
            r["wall_ms"] = 2*int(a[:, [7, 8]].any(axis=1).sum())
            r["full_clip_ms"] = 2*int(np.count_nonzero(a[:, 2]))
            r["common_ms"] = 2*end
            r["common_clip_ms"] = 2*int(np.count_nonzero(a[:end, 2]))
            require(bool(r["wall_ms"]) == r["wall"], "Wall timeline changed")
    return rows


def summarize(rows):
    cases = {r["case"]: r for r in ev.matrix()}
    index = {(r["actor"], r["case"]): r for r in rows}
    require(len(index) == len(rows) == 288 and set(index) == {(a, c) for a in ev.NAMES for c in cases},
            "Incomplete or repeated trial")
    for r in rows:
        c = cases[r["case"]]
        require(all(c[k] == r[k] for k in ("scene", "course", "split"))
                and r["profile"] == ("noise" if c.get("stress") else c["profile"]), "Mislabeled condition")
        require(r["ticks"] > 0 and not (r["passed"] and (r["fall"] or r["stop"]))
                and 0 <= r["saturated_joint_fraction"] <= 1
                and np.isfinite(r["peak_torque_request_over_limit"]) and r["peak_torque_request_over_limit"] >= 0,
                "Invalid episode")
        if r["scene"] == "gap":
            parts = [r[k] for k in ("before_wall_clip_ms", "on_wall_clip_ms", "after_wall_clip_ms")]
            require(sum(parts) == r["full_clip_ms"] and all(n >= 0 and n % 2 == 0 for n in parts)
                    and 0 < r["peak_ms"] <= 2*r["ticks"] and r["peak_ms"] % 2 == 0
                    and ((r["wall"] and 0 < r["first_wall_ms"] <= 2*r["ticks"] and parts[0] < r["first_wall_ms"])
                         or (not r["wall"] and r["first_wall_ms"] is None and not sum(parts[1:]))),
                    "Invalid wall timing")
            require(0 <= r["wall_ms"] <= 2*r["ticks"] and 0 < r["common_ms"]
                    and all(r[k] % 2 == 0 for k in ("wall_ms", "common_ms", "common_clip_ms", "full_clip_ms"))
                    and r["clean_pass"] == (r["passed"] and not (r["wall"] or r["pit"]))
                    and bool(r["wall_ms"]) == r["wall"] and 0 <= r["common_clip_ms"] <= r["common_ms"] <= 2*r["ticks"]
                    and r["common_clip_ms"] <= r["full_clip_ms"] <= 2*r["ticks"], "Invalid contact time")
    stats = {}
    for subset in (*STRATA, "clean", "combined", "nongap"):
        def select(r):
            if subset == "nongap":
                return r["scene"] != "gap"
            if r["scene"] != "gap":
                return False
            if subset in ("clean", "combined"):
                return stratum(r) == "primary" and r["profile"] == subset
            return stratum(r) == subset

        ids = sorted({(r["case"], r["actor"][-2:]) for r in rows if select(r)})
        arms = {a: [index[a+"_"+s, c] for c, s in ids] for a in ev.ROLES}
        scores = stats[subset] = dict(n=len(ids), groups={}, pairs={})
        fields = METRICS if subset != "nongap" else ("passed", "fall", "stop")
        for a, items in arms.items():
            score = scores["groups"][a] = {k: sum(int(r[k]) for r in items) for k in fields}
            score["seed_passes"] = {s: sum(int(r["passed"]) for r in items if r["actor"].endswith(s))
                                    for s in ev.SEEDS}
            if subset != "nongap":
                for k in ("full_clip_ms", "common_ms", "common_clip_ms",
                          "before_wall_clip_ms", "on_wall_clip_ms", "after_wall_clip_ms"):
                    score[k] = sum(r[k] for r in items)
                score["episodes_clipped_before_event"] = sum(r["common_clip_ms"] > 0 for r in items)
                score["max_request_ratio"] = max(r["peak_torque_request_over_limit"] for r in items)
            for ref in ev.ROLES[:ev.ROLES.index(a)]:
                pairs = list(zip(items, arms[ref], strict=True))
                delta = scores["pairs"][a+"_vs_"+ref] = {k: compare(pairs, k) for k in fields}
                delta["identical"] = sum(all(x[k] == y[k] for k in ("csv_sha256", "servo_sha256")) for x, y in pairs)
                if subset != "nongap":
                    require(all(x["common_ms"] == y["common_ms"] for x, y in pairs), "Unequal interval")
                    delta["common_clip_delta_ms"] = sum(x["common_clip_ms"]-y["common_clip_ms"] for x, y in pairs)
    return stats


def verify_timing(raw, timing, report, key, episodes):
    """Recover admission, action age and every stop from the original paired call durations."""
    require(report["primary_column"] == key+"_ns" and report["fallback_column"] == "lead_ns"
            and report["raw_sha256"] == timing["raw_sha256"] and report["native_test"]["boundary_pass"]
            and report["native_test"]["threaded_transfers"] == 50000, "Wrong scheduler")
    groups, _ = scheduler.load(raw, key+"_ns", "lead_ns", timing["raw_sha256"])
    expected = {(mode, r["actor"][-2:], r["case"], "0"): min(64, r["frames"]-40)
                for r in episodes if r["stratum"] != "regression" for mode in ("host", "shared_cpu")}
    require(expected == {k: len(v) for k, v in groups.items()} and len(groups) == report["episodes"] == 84
            and sum(expected.values()) == report["rows"] == timing["frames_per_mode"]*2, "Missing timing window")
    for mode in ("host", "shared_cpu"):
        windows = [v for k, v in groups.items() if k[0] == mode]
        summary = scheduler.summarize([scheduler.reference(s) for s in windows], 60)
        native = report["modes"][mode]["adaptive"]
        measured = timing["modes"][mode]["pooled"][key]
        require(all(native[k] == v for k, v in summary.items())
                and native["compared_polls"] == summary["polls"]+len(windows)
                and measured["n"] == summary["slots"] == timing["frames_per_mode"]
                and measured["over_20ms"] == sum(ns > scheduler.PERIOD_NS for s in windows for ns, _ in s),
                "Timing reconstruction failed")


def verify_packets(rows, replay):
    expected = {(r["actor"], r["case"]): r for r in rows if r["actor"].startswith("relay_")}
    items = replay["episodes"]
    require(len(expected) == len(items) == 48 and set(expected) == {(r["actor"], r["case"]) for r in items},
            "Missing policy trace")
    for r in items:
        row = expected[r["actor"], r["case"]]
        require(r["trace_sha256"] == row["trace_sha256"] and r["frames"] == (row["ticks"]+9)//10
                and r["scene"] == row["scene"] and r["stratum"] == stratum(row)
                and len(r["divergent_ticks"]) == r["cross_runtime_frames"]
                and all(0 <= t < row["ticks"] and t % 10 == 0 for t in r["divergent_ticks"]),
                "Unexpected policy trace")
    for k, value in replay["overall"].items():
        expected_value = (len(items) if k == "episodes" else
                          (max if k.startswith("max_") else sum)(r[k] for r in items))
        require(value == expected_value, "Trace total changed "+k)


def decide(stats, replay, timing, rt):
    s = ev.SCREEN
    evidence = replay["overall"]
    checks = dict(onnx=replay["native_onnx_exact"], bounded=evidence["max_correction_rad"] <= s["max_issued_correction_rad"],
                  coherent=evidence["max_actor_error"] <= s["max_action_error"],
                  feasible=evidence["unaccounted_feet"] == 0 and evidence["observed_guard_rejections"] == 0,
                  on_time=all(mode["pooled"]["relay"]["over_20ms"] == 0 for mode in timing["modes"].values()),
                  no_latch=all(not m["adaptive"]["stop_episodes"] for m in rt["modes"].values()))
    for ref in s["references"]:
        pair = "relay_vs_"+ref
        checks["nongap_"+ref] = stats["nongap"]["pairs"][pair]["identical"] == stats["nongap"]["n"]
        for name in STRATA:
            d = stats[name]["pairs"][pair]
            prefix = name+"_vs_"+ref+"_"
            for key, passed in (("passes", d["passed"]["net"] >= s["min_pass_net"]),
                                ("clean", d["clean_pass"]["net"] >= (s["min_clean_primary_net"] if name == "primary" else 0)),
                                ("falls", d["fall"]["net"] <= s["max_fall_net"]),
                                ("stops", d["stop"]["net"] <= s["max_stop_net"]),
                                ("clip", d["common_clip_delta_ms"] <= s["max_excess_clip_ms"])):
                checks[prefix+key] = passed
    return dict(scope="SIL and separate latency replay", checks=checks, meets_screen=all(checks.values()), promote=False)


def run(root, review):
    folder = root/"eval"
    doc, proof = ev.read(folder/"summary.json"), ev.read(root/"audit.json")
    check(folder/"matrix.json", MATRIX)
    check(folder/"summary.json", proof["summary_sha256"])
    rows = doc["episodes"]
    require(doc["matrix_sha256"] == proof["matrix_sha256"] == MATRIX and doc["complete"]
            and proof["native_regenerated"] and proof["episodes"] == len(rows) == 288
            and proof["regression_matches"] == 12 and proof["ticks"] == sum(r["ticks"] for r in rows)
            and set(doc["models"]) == set(ev.NAMES) and ev.read(folder/"matrix.json")["protocol"]["screen"] == ev.SCREEN,
            "Incomplete native proof")
    old, _ = ev.source_docs()
    for name, info in doc["models"].items():
        path = ev.model_path(root, old, name)
        check(path, info["sha256"])
        if name not in old["models"]:
            check(path.parent/"manifest.json", info["manifest_sha256"])
            manifest = ev.read(path.parent/"manifest.json")
            for key in ("contact", "torque"):
                check(review/(key+".json"), manifest[key+"_sha256"])
            check(Path("relay_policy.py"), manifest["policy_sha256"])
            check(Path("tools/export_relay.py"), manifest["export_sha256"])
    for r in rows:
        for key, checksum in (("csv", "csv_sha256"), ("servo_file", "servo_sha256"), ("trace", "trace_sha256")):
            if key in r:
                check(folder/r[key], r[checksum])
    replay, timing, rt, direct = (ev.read(review/(name+".json"))
                                  for name in ("replay", "timing", "relay_realtime", "direct_realtime"))
    demo, derating = (ev.read(review/(name+".json")) for name in ("demo", "derating"))
    require(replay["summary_sha256"] == timing["summary_sha256"] == proof["summary_sha256"] == demo["summary_sha256"]
            and replay["matrix_sha256"] == demo["matrix_sha256"] == MATRIX
            and replay["overall"]["episodes"] == len(replay["episodes"]) == 48 and timing["dispatch_exact"]
            and set(timing["modes"]) == set(rt["modes"]) == set(direct["modes"]) == {"host", "shared_cpu"}
            and rt["raw_sha256"] == direct["raw_sha256"] == timing["raw_sha256"]
            and rt["primary_column"] == "relay_ns" and direct["primary_column"] == "direct_ns", "Mixed evidence")
    require(derating["nominal_exact"] and derating["index_sha256"] == ev.read(review/"torque.json")["index_sha256"]
            and timing["trajectories"] == 42, "Unmatched stress data")
    check(review/"comparison.gif", demo["files"]["comparison.gif"])
    check(review/"torque.json", derating["torque_sha256"])
    check(Path("tools/relay_derating.py"), derating["source_sha256"])
    check(Path("tools/relay_timing.py"), timing["source_sha256"])
    check(Path("tools/relay_demo.py"), demo["scripts"]["relay_demo.py"])
    require(rt["source_sha256"] == direct["source_sha256"] == ev.read(review/"realtime.json")["source_sha256"],
            "Different scheduler sources")
    for path in (Path("tools/relay_realtime.py"), scheduler.SOURCE/"relay_scheduler.hpp", scheduler.SOURCE/"scheduler_test.cpp"):
        check(path, rt["source_sha256"][path.name])
    for seed in ev.SEEDS:
        path = root/"models"/("relay_"+seed)
        check(path/"direct.onnx", timing["model_sha256"]["direct_"+seed])
        for arm in ("relay_", "lead_"):
            require(doc["models"][arm+seed]["sha256"] == timing["model_sha256"][arm+seed], "Different timed policy")
    data = table(folder, rows)
    verify_packets(data, replay)
    for key, report in (("relay", rt), ("direct", direct)):
        verify_timing(root/"timing.csv", timing, report, key, replay["episodes"])
    (review/"timing.csv").write_bytes((root/"timing.csv").read_bytes())
    check(review/"timing.csv", timing["raw_sha256"])
    stats = summarize(data)
    with (review/"scores.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=(*FIELDS, *EXTRA), extrasaction="ignore")
        writer.writeheader()
        writer.writerows(data)
    decision = decide(stats, replay, timing, rt)
    source = {k+".json": sha(review/(k+".json")) for k in
              ("contact", "torque", "replay", "timing", "relay_realtime", "direct_realtime", "realtime", "demo", "derating")}
    source.update({"comparison.gif": demo["files"]["comparison.gif"], "timing.csv": timing["raw_sha256"]})
    if (review/"divergence.json").is_file():
        d = ev.read(review/"divergence.json")
        check(review/"replay.json", d["replay_sha256"])
        require([(r["actor"], r["case"], tick, r["trace_sha256"]) for r in replay["episodes"]
                 for tick in r["divergent_ticks"]] == [(d["actor"], d["case"], d["tick"], d["trace_sha256"])]
                and d["model_sha256"] == doc["models"][d["actor"]]["sha256"]
                and d["action_limit"] == ev.SCREEN["max_action_error"]
                and d["summary_sha256"] == proof["summary_sha256"], "Unmatched divergence investigation")
        source["divergence.json"] = sha(review/"divergence.json")
    result = dict(audit=proof, stats=stats, evidence=source, scores_sha256=sha(review/"scores.csv"),
                  screen=ev.SCREEN, models={n: m["sha256"] for n, m in doc["models"].items()}, **decision)
    write_json(review/"summary.json", result)
    print(json.dumps(decision))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ev.ROOT)
    p.add_argument("--review", type=Path, default=ev.REVIEW)
    args = p.parse_args()
    run(args.root, args.review)
