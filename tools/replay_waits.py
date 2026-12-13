"""Paired C++ stair replay from recorded observation-to-adoption tick offsets."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import json
from pathlib import Path
import subprocess

import numpy as np

from tools import eval_alignment as frozen
from tools.eval_ascent import score, check, dump
from tools.stairs import sha


PROFILES = {"clean": frozen.PROFILES["clean"], "delay": replace(frozen.FIXED, scan_ms=20)}
ORDERS = ("sync", "ab", "ba")


def timeline(ticks, profile, offsets):
    """Independently derive acceptance and effect from the original observation tick."""
    k = np.arange(ticks)
    capture = np.arange(0, ticks, 10)
    waits = np.asarray(offsets)[:len(capture)]
    if (not ticks or waits.shape != capture.shape or waits.dtype.kind not in "iu"
            or np.any(waits < 0) or np.any(waits >= 10)):
        raise ValueError("Invalid replay timeline")
    available = capture + waits
    source = np.r_[0, np.maximum(0, capture - profile.sensor_ms // 2)]
    at_ctrl = np.searchsorted(available, k, side="right")
    at_rx = np.searchsorted(available + profile.actuator_ms // 2, k, side="right")
    age = lambda seq: np.where(seq, (k - source[seq])*2000, 0)
    scan = np.maximum(0, k - profile.scan_ms // 2)
    scan -= scan % (profile.scan_period_ms // 2)
    return dict(policy_seq=at_ctrl, applied_seq=at_rx,
                sensor_age_us=np.minimum(k*2000, profile.sensor_ms*1000),
                scan_age_us=(k-scan)*2000, action_age_us=age(at_ctrl),
                applied_age_us=age(at_rx), packet_seq=np.maximum(0, k+1-profile.actuator_ms//2),
                send_age_us=np.minimum(k*2000, profile.actuator_ms*1000))


def validate(csv, profile, offsets):
    data = np.genfromtxt(csv, delimiter=",", names=True, ndmin=1)
    for key, expected in timeline(len(data), profile, offsets).items():
        if not np.array_equal(data[key], expected):
            raise ValueError(f"{csv}: unexpected {key}")
    if any(np.any(data[k]) for k in ("dropped", "rejected", "stop", "rx_fault")):
        raise ValueError(f"{csv}: unexpected packet or controller fault")
    return len(data)


def compare(rows):
    by_case = {}
    for r in rows:
        group = by_case.setdefault(r["case"], {})
        if r["order"] in group:
            raise ValueError("Duplicate schedule")
        group[r["order"]] = r
    if not by_case or any(set(v) != set(ORDERS) for v in by_case.values()):
        raise ValueError("Missing replay")
    return dict(count=len(by_case),
                passed={k: sum(v[k]["passed"] for v in by_case.values()) for k in ORDERS},
                fall={k: sum(v[k]["fall"] for v in by_case.values()) for k in ORDERS},
                stable_pass=sum(all(v[k]["passed"] for k in ORDERS) for v in by_case.values()),
                lost_any=[case for case,v in by_case.items() if v["sync"]["passed"]
                          and not all(v[k]["passed"] for k in ORDERS)],
                gained_both=[case for case,v in by_case.items() if not v["sync"]["passed"]
                             and all(v[k]["passed"] for k in ORDERS[1:])])


def run(build, base, samples, out, jobs):
    ref = json.loads((base/"summary.json").read_bytes())
    matrix = base/"matrix.json"
    check(matrix, ref["matrix_sha256"])
    doc = json.loads(matrix.read_bytes())
    cases = [c for c in doc["protocol"]["cases"] if c["scene"]=="stairs" and c["profile"]=="clean"]
    actors = ref["models"]
    if not ref["complete"] or doc["protocol"]["cases"] != frozen.matrix() or len(actors) != 6:
        raise ValueError("Expected complete six-model frozen matrix")
    original = {(r["actor"], r["case"]): r["csv_sha256"] for r in ref["episodes"]}
    for name, info in actors.items():
        check(base/info["relative_path"], info["sha256"])
        check(base/name/"meta.txt", info["meta_sha256"])
    for c in cases:
        check(base/(c["course"]+".mjb"), doc["scenes"][c["course"]]["sha256"])
    inputs = [build/"g1_cpp_sim", build/"libg1_controller.so", Path(__file__), base/"summary.json",
              *(samples/f"{p}.txt" for p in PROFILES)]
    hashes = {p.name: sha(p) for p in inputs}
    out.mkdir(parents=True, exist_ok=False)
    schedules = {}
    for name in PROFILES:
        waits = [int(t) for t in (samples/f"{name}.txt").read_text().split()]
        if len(waits) != 600 or not all(1 <= k <= 9 for k in waits):
            raise ValueError("Expected two 300-action measurements per profile")
        schedules[name] = dict(sync=[0]*600, ab=waits, ba=waits[300:]+waits[:300])
        for order in ORDERS[1:]:
            (out/f"{name}_{order}.txt").write_text(" ".join(map(str, schedules[name][order]))+"\n")
    hashes.update({p.name: sha(p) for p in out.glob("*.txt")})
    manifest = dict(hashes=hashes, matrix_sha256=ref["matrix_sha256"], profiles={
        k: p.flags(0) for k,p in PROFILES.items()}, cases=[c["case"] for c in cases],
        models={name: m["sha256"] for name,m in actors.items()}, orders=list(ORDERS))
    dump(out/"protocol.json", manifest)

    def trial(args):
        actor, c, label, order = args
        profile = PROFILES[label]
        csv = out/f"{actor}_{c['case'].removesuffix('_clean')}_{label}_{order}.csv"
        cmd = [build/"g1_cpp_sim", base/(c["course"]+".mjb"), base/actors[actor]["relative_path"],
               base/actor/"meta.txt", str(c["duration_s"]), str(c["speed_cm_s"]/100), "0","0","0.73",
               csv,*profile.flags(c["seed"])]
        if order != "sync":
            cmd.extend(["--policy-waits", out/f"{label}_{order}.txt"])
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode:
            raise RuntimeError(f"{csv}: {result.stderr}")
        if order == "sync" and label == "clean":
            check(csv, original[actor,c["case"]])
        ticks = validate(csv, profile, schedules[label][order])
        s = score(csv, c, [])
        return dict(actor=actor, case=c["case"].removesuffix("_clean"), profile=label,
                    order=order, csv=csv.name, sha256=sha(csv), ticks=ticks,
                    passed=s["passed"], fall=s["fall"], both_first=s["both_first"],
                    max_lateral_m=s["max_lateral_m"])

    report = dict(protocol_sha256=sha(out/"protocol.json"), stats={}, episodes=[])
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        for actor in actors:
            report["stats"][actor] = {}
            for label in PROFILES:
                rows = list(pool.map(trial, ((actor,c,label,o) for c in cases for o in ORDERS)))
                stats = compare(rows)
                report["episodes"].extend(rows)
                report["stats"][actor][label] = stats
                print(actor, label, stats["passed"], stats["stable_pass"], flush=True)
    for p in inputs + list(out.glob("*.txt")):
        check(p, hashes[p.name])
    dump(out/"summary.json", report)
    dump(out/"results.json", dict(**manifest, stats=report["stats"], rows=len(report["episodes"]),
                                 ticks=sum(r["ticks"] for r in report["episodes"]),
                                 summary_sha256=sha(out/"summary.json")))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build-dir", type=Path, required=True)
    parser.add_argument("--base", type=Path, default=Path("runs/g1_alignment/eval"))
    parser.add_argument("--samples", type=Path, default=Path("review/g1-waits"))
    parser.add_argument("--out", type=Path, default=Path("runs/g1_alignment/replay"))
    parser.add_argument("--jobs", type=int, choices=range(1,5), default=3)
    a = parser.parse_args()
    run(a.build_dir, a.base, a.samples, a.out, a.jobs)
