"""Independent SIL timing oracle. Rebuild the event queue and the delayed actuator stream."""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path

import numpy as np

from tools.step_data import check, sha

ROOT = Path("runs/g1_rebound/eval")
RAW = Path("review/g1-relay/timing.csv")
REPORT = Path("review/g1-rebound/clock.json")
SCHED = ("tick now_us sensor_us posted slot source_us service_ns fallback busy deferred "
         "adopted held waiting timeout discarded stop fault seq age_us using_fallback").split()
PLANT = ("policy_seq applied_seq sensor_age_us action_age_us applied_age_us "
         "stop packet_seq send_age_us dropped rejected rx_fault").split()
SUBSETS = ("primary", "noise", "regression", "nongap")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def timeline(n, sensor_ms, costs=None):
    """Count time in 2 ms ticks. Resolve the first eligible poll at each dispatch."""
    require(n > 0 and sensor_ms in range(0, 20, 2), "Bad sensor clock")
    require(costs is None or len(costs)*10 >= n, "Missing service time")
    result = np.empty((n, len(SCHED)), dtype=np.int64)
    active = pending = None
    accepted = stamp = alternate = debt = 0
    for k in range(n):
        sensor = max(0, k-sensor_ms//2)
        posted = slot = source = service = fallback = busy = deferred = 0
        adopted = timeout = discarded = 0
        if active is not None:
            seq, sample, lead, due = active
            if k == sample+10 and due > k:
                timeout, debt = 1, 50
            if k == due:
                active = None
                if due > sample+10:
                    discarded = 1
                else:
                    accepted, stamp, alternate = seq, sample, lead
                    adopted = 1
                    debt = max(0, debt-1)
        stopped = int(k-stamp >= 30)
        if stopped:
            require(k == n-1, "Plant continued after latched stop")
            accepted = alternate = 0
        elif k % 10 == 0:
            pending = (k//10+1, sensor)
            busy = int(active is not None)
        if pending and k >= pending[1]+10:
            pending = None
        if not stopped and pending and active is None:
            slot, source = pending
            posted, deferred, pending = 1, int(k % 10 != 0), None
            if costs is None:
                accepted, stamp, adopted = slot, source, 1
            else:
                fallback = int(debt > 0)
                service = costs[slot-1][fallback]
                require(0 <= service <= 600_000_000_000, "Invalid service duration")
                active = slot, source, fallback, k+max(1, (service+1_999_999)//2_000_000)
        held = int(accepted > 0 and not adopted)
        waiting = int(not accepted and not stopped)
        age = (k-stamp)*2000 if accepted else 0
        result[k] = (k, k*2000, sensor*2000, posted, slot, source*2000, service, fallback, busy, deferred,
                     adopted, held, waiting, timeout, discarded, stopped, stopped, accepted, age, alternate)
    return dict(zip(SCHED, result.T, strict=True))


def transport(t, actuator_ms):
    """Fixed-delay, ordered command transport with the simulated local damping override."""
    require(actuator_ms in range(0, 20, 2), "Invalid actuator delay")
    k = t["tick"]
    sent = np.where(t["stop"], k, k-actuator_ms//2)
    index = sent.clip(min=0)
    applied = np.where(sent >= 0, t["seq"][index], 0)
    age = np.where(applied > 0, t["age_us"][index] + (k-index)*2000, 0)
    zero = np.zeros_like(k)
    return dict(policy_seq=t["seq"], applied_seq=applied, sensor_age_us=t["now_us"]-t["sensor_us"],
                action_age_us=t["age_us"], applied_age_us=age, stop=t["stop"], packet_seq=(sent+1).clip(min=0),
                send_age_us=(k-index)*2000, dropped=zero, rejected=zero, rx_fault=zero)


def compare(path, expected):
    with path.open(encoding="ascii") as stream:
        fields = next(stream).strip().split(",")
        require(len(fields) == len(set(fields)), "Duplicate field")
        raw = np.loadtxt(stream, delimiter=",", usecols=[fields.index(k) for k in expected], ndmin=2)
    for name, actual in zip(expected, raw.T, strict=True):
        if not np.array_equal(expected[name], actual):
            require(len(expected[name]) == len(actual), f"Truncated {path.name}")
            first = int(np.flatnonzero(actual != expected[name])[0])
            raise ValueError(f"{path.name} tick {first} {name} should be {expected[name][first]}, got {actual[first]}")


def measures(t, plant, timed):
    posted = t["posted"] > 0
    admitted = t["adopted"] > 0
    seq = plant["applied_seq"]
    valid = seq > 0
    fresh = valid & (seq != np.r_[0, seq[:-1]])
    age = plant["applied_age_us"]
    late = ((t["now_us"]-t["source_us"])*1000 + t["service_ns"] > 20_000_000) & posted
    # Partition misses in a fixed order: service alone, then pre-existing
    # sensor age, finally any extra wait for the previous job to return.
    release_us = (t["slot"]-1)*20_000
    input_age_us = release_us - t["source_us"]
    late_at_release = (input_age_us*1000 + t["service_ns"] > 20_000_000) & posted
    sensor_late = late_at_release & (t["service_ns"] <= 20_000_000)
    queue_late = late & ~late_at_release
    duration = t["service_ns"][posted] if timed else np.array([], dtype=np.int64)
    counts = dict(episodes=1, ticks=len(seq), stop_episodes=int(t["stop"][-1]),
                  over_20ms=int(np.sum(duration > 20_000_000)), late_including_input=int(late.sum()),
                  additional_sensor_late=int(sensor_late.sum()), additional_queue_late=int(queue_late.sum()),
                  fallback_posts=int(t["fallback"].sum()), fallback_adopted=int(t["using_fallback"][admitted].sum()),
                  first_applied=int(fresh.sum()), applied_ticks=int(valid.sum()),
                  applied_over_20ms_ticks=int(np.sum(age > 20000)),
                  applied_at_least_60ms_ticks=int(np.sum(age >= 60000)))
    counts.update({k: int(t[k].sum()) for k in ("posted", "busy", "deferred", "adopted", "held",
                                              "waiting", "timeout", "discarded")})
    require(counts["over_20ms"]+counts["additional_sensor_late"]+counts["additional_queue_late"]
            == counts["late_including_input"], "Latency partition failed")
    samples = dict(service_ms=duration/1.e6, admission_ms=t["age_us"][admitted]/1000,
                   first_applied_ms=age[fresh]/1000, applied_age_ms=age[valid]/1000)
    return counts, samples


def describe(values):
    x = np.sort(values)
    out = dict(n=len(x), mean_ms=float(x.mean()) if len(x) else None, max_ms=float(x[-1]) if len(x) else None)
    for p in (50, 95, 99):
        out[f"p{p}_ms"] = float(x[(p*len(x)-1)//100]) if len(x) else None
    return out


def aggregate(records):
    require(records, "Empty timing stratum")
    totals = {k: sum(c[k] for c, _ in records) for k in records[0][0]}
    totals["applied_coverage"] = totals["applied_ticks"]/totals["ticks"]
    totals["within_20ms_coverage"] = (totals["applied_ticks"]-totals["applied_over_20ms_ticks"])/totals["ticks"]
    for key in records[0][1]:
        totals[key] = describe(np.concatenate([s[key] for _, s in records]))
    return totals


def read_costs(path, digest):
    check(path, digest)
    banks = defaultdict(list)
    with path.open(newline="", encoding="ascii") as stream:
        for row in csv.DictReader(stream):
            track = banks[row["mode"], row["seed"], row["case"]]
            require(int(row["tick"]) == 400+10*len(track), "Discontinuous timing input")
            track.append((int(row["relay_ns"]), int(row["lead_ns"])))
    return banks


def verify(root, row, bank, mode):
    flags = row["flags"]

    def integer(key):
        return int(flags[flags.index(key)+1])

    require(integer("--jitter-ms") == 0, "Unexpected link jitter")
    n = row["ticks"]
    costs = None
    if mode:
        track = bank[mode, row["actor"][-2:], row["timing_case"]]
        require(track, "No matching service record")
        costs = [track[(j-40) % len(track)] for j in range((n+9)//10)]
    t = timeline(n, integer("--sensor-ms"), costs)
    plant = transport(t, integer("--actuator-ms"))
    for key, expected in (("diag", t), ("csv", plant)):
        path = root/row[key]
        check(path, row[key+"_sha256"])
        compare(path, expected)
    require(bool(t["stop"][-1]) == row["stop"], "Mismatched termination")
    return measures(t, plant, mode is not None)


def run(root, raw, output):
    summary = root/"summary.json"
    digest = sha(summary)
    doc = json.loads(summary.read_bytes())
    check(root/"matrix.json", doc["matrix_sha256"])
    spec = json.loads((root/"matrix.json").read_bytes())["protocol"]
    bank = read_costs(raw, spec["timing_sha256"])
    cases = {r["case"]: r for r in spec["cases"]}
    actors = [a+"_"+s for a in spec["arms"] for s in spec["seeds"]]
    rows = doc["episodes"]
    require(doc["complete"] and len(rows) == len(actors)*len(cases) == 384 and
            {(r["actor"], r["case"]) for r in rows} == {(a, c) for a in actors for c in cases},
            "Incomplete episode matrix")
    groups = defaultdict(list)
    for row in rows:
        require(all(row[k] == v for k, v in cases[row["case"]].items()), "Case drift")
        actor = row["actor"]
        arm = actor.rsplit("_", 1)[0]
        mode = spec["clock"].get(arm.split("_")[0])
        result = verify(root, row, bank, mode)
        subset = ("nongap" if row["scene"] != "gap" else "regression" if row["split"] == "regression"
                  else "noise" if row.get("stress") else "primary")
        for name in (actor, arm):
            groups[name, subset].append(result)
            groups[name, "all"].append(result)

    def breakdown(names):
        return {name: {s: aggregate(groups[name, s]) for s in (*SUBSETS, "all")} for name in names}

    report = dict(summary_sha256=digest, matrix_sha256=doc["matrix_sha256"], timing_sha256=spec["timing_sha256"],
                  source_sha256=sha(Path(__file__)), episodes=len(rows), ticks=sum(r["ticks"] for r in rows),
                  by_arm=breakdown(spec["arms"]), by_actor=breakdown(actors),
                  protocol=dict(
                      clock="Virtual 500 Hz SIL. Compare every scheduler field, dispatch, sequence, sensor and "
                            "transport age to a tick-based reconstruction. No device or wall-clock guarantees.",
                      service="Recorded Relay/Lead ORT calls, circular from policy slot 40. No charge for new "
                              "observer, correction or IPC. Synchronous service samples omitted.",
                      deadlines="over_20ms counts service alone. late_including_input also charges deferred start "
                                "and sensor age. Split in order of service, added sensor age, then queue wait. "
                                "timeout requires expiry observed before termination.",
                      actuation="First application per sequence and all applied ticks include actuator delay. "
                                "No seq=0 idle or damping in age percentiles. Coverage includes all observed ticks. "
                                "Age >=60 ms at plant can occur after a valid control-side hold and transport.",
                      quantiles="Nearest rank over pooled observations, not per-trial means."))
    check(summary, digest)
    output.parent.mkdir(parents=True, exist_ok=True)
    stage = output.with_suffix(".tmp")
    stage.write_bytes((json.dumps(report, indent=2, allow_nan=False)+"\n").encode())
    stage.replace(output)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--raw", type=Path, default=RAW)
    parser.add_argument("--output", type=Path, default=REPORT)
    args = parser.parse_args()
    report = run(args.root, args.raw, args.output)
    print(report["episodes"], report["ticks"], report["summary_sha256"])
    for arm, data in report["by_arm"].items():
        s = data["all"]
        print(arm, s["posted"], s["timeout"], s["fallback_posts"], s["stop_episodes"], s["applied_age_ms"])
