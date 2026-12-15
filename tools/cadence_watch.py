"""Counterfactual G1 receiver watch on the immutable Pivot monotonic time series."""

from __future__ import annotations
import argparse
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import tempfile

from tools import pivot_live as live, pivot_hold

ROOT = Path("review/g1-pivot")
HERE = Path("tools/cadence_watch")
OUT = Path("review/g1-cadence/watch.json")
INPUT = "df8feaab231eb28b9f38bf7d702b20df6dce191eebab2b57fcd4821b3cb0c32d"
MS = 1_000_000
LIMIT = 60 * MS
# (reserve before 60ms, independent poll period). Zero period checks arrivals only.
PROFILES = {
    "arrival": (0, 0),
    "poll": (0, MS),
    "reserved": (2 * MS, MS),
    "tight": (22 * MS, MS),
}


@dataclass(frozen=True)
class Run:
    events: list
    end: int
    masked: tuple[int, int] = (0, 0)


def capture(rows):
    packets = []
    for i, r in enumerate(rows):
        if not r["applied_seq"] or r["stop"]:
            continue
        k = i - r["applied_age_us"] // 2000
        if not k:
            continue
        sent = r["packet_seq"] - 1
        live.need(0 < k <= sent <= i, "Invalid packet origin")
        packets.append(
            (
                r["write"],
                r["write"],
                r["packet_seq"],
                r["applied_seq"],
                rows[k]["begin"],
                rows[sent]["finished"],
            )
        )
    return Run(packets, rows[-1]["write"])


def exposure(run, ids, end):
    over = over_ns = maximum = duration = 0
    trace = [run.events[i] for i in ids]
    for i, (arrival, _, _, _, source, _) in enumerate(trace):
        nxt = trace[i + 1][0] if i + 1 < len(trace) else end
        live.need(source <= arrival <= nxt, "Noncausal exposure")
        maximum = max(maximum, nxt - source)
        over += arrival - source >= LIMIT
        over_ns += max(0, nxt - max(arrival, source + LIMIT))
        duration += nxt - arrival
    return dict(
        active_ns=duration,
        over_age_writes=over,
        over_age_ns=over_ns,
        peak_hold_ns=maximum,
    )


def probe(exe, plans):
    payload = []
    for run, (reserve, period), phase in plans:
        payload.append((reserve, period, phase, run.end, *run.masked, len(run.events)))
        payload.extend(run.events)
    stream = "".join(" ".join(map(str, t)) + "\n" for t in payload)
    native = subprocess.run(
        [exe], input=stream, text=True, capture_output=True, check=True, timeout=45
    )
    results = []
    for (run, profile, phase), line in zip(
        plans, native.stdout.splitlines(), strict=True
    ):
        reason, *fields = line.split()
        stop, polls, rejected, *ids = map(int, fields)
        active = stop if reason != "none" else run.end
        live.need(
            active <= run.end
            and ids == sorted(set(ids))
            and (not ids or ids[-1] < len(run.events)),
            "Invalid receiver output",
        )
        results.append(
            dict(
                reason=reason,
                stop_ns=stop if reason != "none" else None,
                censored_ns=run.end - active,
                accepted=len(ids),
                rejected=rejected,
                polls=polls,
                **exposure(run, ids, active),
            )
        )
    return results


def injection():
    # Source samples every 20 ms, packet arrival every 2 ms with 8 ms transport.
    # The original sample is 16 ms old at the first application of each policy.
    p = [
        (t * MS, t * MS, i + 1, i // 10 + 1, (4 + 20 * (i // 10)) * MS, (t - 8) * MS)
        for i, t in enumerate(range(20, 201, 2))
    ]

    def changed(index, **kw):
        row = list(p[index])
        for field, v in kw.items():
            row[("wall", "seen", "packet", "policy", "source", "sent").index(field)] = v
        return p[:index] + [tuple(row)] + p[index + 1 :]

    blocked = [
        (max(154 * MS, t), max(154 * MS, t), *tail) if t >= 100 * MS else (t, t, *tail)
        for t, _, *tail in p
    ]
    duplicate = p[:41] + [(101 * MS, 101 * MS, *p[40][2:])] + p[41:]
    reorder = p[:40] + [p[41], (103 * MS, 103 * MS, *p[40][2:])] + p[42:]
    return {
        "nominal": (Run(p, 200 * MS), "none", 0),
        "producer_stall_54ms": (Run(blocked, 200 * MS), "expired_hold", 0),
        "drop_8ms": (Run(p[:40] + p[44:], 200 * MS), "none", 0),
        "drop_50ms": (Run(p[:40] + p[65:], 200 * MS), "expired_hold", 0),
        "reorder": (Run(reorder, 200 * MS), "none", 1),
        "duplicate": (Run(duplicate, 200 * MS), "none", 1),
        "restamp": (Run(changed(41, source=85 * MS), 200 * MS), "restamped", 0),
        "source_reversal": (
            Run(changed(40, source=63 * MS), 200 * MS),
            "time_reversal",
            0,
        ),
        "future_send": (Run(changed(40, sent=101 * MS), 200 * MS), "invalid_time", 0),
        "receiver_clock_jump_back": (
            Run(changed(40, seen=97 * MS), 200 * MS),
            "receiver_clock",
            0,
        ),
        # A receiver blackout blocks both its arrivals and its independent polling loop.
        "receiver_stall_54ms": (
            Run(blocked, 200 * MS, (100 * MS, 154 * MS)),
            "expired_hold",
            0,
        ),
    }


def threads(exe):
    lines = subprocess.check_output(
        [exe, "--thread"], text=True, timeout=10
    ).splitlines()
    result = []
    for line in lines:
        k, *values = line.split()
        at, sleep, *timestamps = map(int, values)
        live.need(
            at == timestamps[-1]
            and k in ("expired_hold", "stale_packet")
            and timestamps == sorted(timestamps)
            and (len(timestamps) == 1 or timestamps[-2] < 42 * MS)
            and at >= 42 * MS,
            "Thread stamps do not support expiry",
        )
        result.append(
            dict(
                reason=k,
                receiver_ns=timestamps,
                producer_pause_ns=sleep,
                trip_after_ns=at,
                age_at_trip_ns=16 * MS + at,
                held_over_ns=max(0, at - 44 * MS) if len(timestamps) > 1 else 0,
                before_producer_wake=at < sleep,
            )
        )
    live.need(len(result) == 5, "Missing probe trials")
    return result


def compile_probe(root):
    exe = root / "watch"
    subprocess.run(
        [
            "g++",
            "-std=c++20",
            "-O2",
            "-Wall",
            "-Wextra",
            "-Wpedantic",
            "-Werror",
            "-pthread",
            HERE / "probe.cpp",
            "-o",
            exe,
        ],
        check=True,
        timeout=45,
    )
    return exe


def total(rows):
    values = {
        k: sum(r[k] for r in rows)
        for k in ("active_ns", "over_age_writes", "over_age_ns")
    }
    return dict(**values, peak_hold_ns=max(r["peak_hold_ns"] for r in rows))


def study(exe):
    raw = (ROOT / "live.csv.gz").read_bytes()
    live.need(sha256(raw).hexdigest() == INPUT, "Unrecognized clock data")
    previous = pivot_hold.study(ROOT)
    live.need(
        previous == json.loads((ROOT / "hold.json").read_bytes()), "Exposure mismatch"
    )
    groups = live.decode(raw)
    runs = [capture(rows) for rows in groups]
    base = []
    for i, (rs, r) in enumerate(zip(groups, runs, strict=True)):
        m = exposure(r, range(len(r.events)), r.end)
        ref = previous["episodes"][i]
        live.need(
            (m["over_age_writes"], m["over_age_ns"])
            == (ref["over_age_ticks"], ref["over_age_ns"]),
            "Wrong held age integration",
        )
        base.append(
            dict(episode=i, original_stop=bool(rs[-1]["stop"]), end_ns=r.end, **m)
        )
    profiles = {}
    for name, mode in PROFILES.items():
        results = probe(exe, [(r, mode, 0) for r in runs])
        stops = [i for i, s in enumerate(results) if s["stop_ns"] is not None]
        profiles[name] = dict(
            reserve_ns=mode[0],
            period_ns=mode[1],
            stop_episodes=stops,
            added_stops=sum(not base[i]["original_stop"] for i in stops),
            no_prior_exposure_stops=sum(not base[i]["over_age_ns"] for i in stops),
            censored_ns=sum(r["censored_ns"] for r in results),
            episodes=results,
            **total(results),
        )
    live.need(
        profiles["reserved"]["stop_episodes"] == [9]
        and profiles["reserved"]["over_age_ns"] == 0,
        "Unexpected stop outcome",
    )
    scenarios = injection()
    faults = {}
    for name, (run, reason, reject) in scenarios.items():
        arrival, guard = probe(
            exe, [(run, PROFILES[m], 0) for m in ("arrival", "reserved")]
        )
        live.need(
            guard["reason"] == reason and guard["rejected"] == reject,
            "Fault mismatch " + name,
        )
        faults[name] = dict(arrival=arrival, reserved=guard)
    sweep = {}
    for name in ("poll", "reserved"):
        mode = PROFILES[name]
        phases = list(range(0, MS, MS // 100))
        variants = probe(exe, [(runs[9], mode, p) for p in phases])
        live.need(
            all(v["reason"] == "expired_hold" for v in variants), "Suppressed expiry"
        )
        sweep[name] = dict(
            phases=len(phases),
            step_ns=MS // 100,
            over_age_count=sum(x["over_age_ns"] > 0 for x in variants),
            worst_over_ns=max(x["over_age_ns"] for x in variants),
            peak_hold_ns=max(x["peak_hold_ns"] for x in variants),
        )
    return dict(
        observed=dict(episodes=base, **total(base)),
        profiles=profiles,
        faults=faults,
        phase_sweep=sweep,
    )


def build(out):
    with tempfile.TemporaryDirectory(prefix="cadence-watch-") as tmp:
        exe = compile_probe(Path(tmp))
        result = study(exe)
        thread = threads(exe)
        binary = live.sha(exe)
    result.update(
        source_sha256={
            p.as_posix(): live.sha(p)
            for p in (
                Path("tools/cadence_watch.py"),
                HERE / "probe.cpp",
                HERE / "watch.hpp",
                Path("tools/pivot_hold.py"),
                Path("tools/pivot_live.py"),
            )
        },
        inputs={
            name: live.sha(ROOT / name)
            for name in ("live.csv.gz", "live.json", "hold.json")
        },
        probe_sha256=binary,
        threaded=thread,
        limit_ns=LIMIT,
        protocol=dict(
            scope="Post-hoc SIL receiver metadata replay, no plant changes. Times in ns relative to each trace's "
            "host monotonic origin. Sender and receiver share that domain. No clock sync error or drift assumed.",
            observed="Measured Pivot writes with source tick >0. Hold the previous policy until next write or original "
            "damping. Censor at trace end. Idle before first usable packet has no deadline here.",
            profiles="Arrival checks have zero reserve and no periodic polling. Poll is 1 ms with zero reserve. "
            "Reserved polls every 1 ms and trips at 58 ms. Tight trips at 38 ms. Check previous hold before "
            "installing fresh packets, latch damping on expiry. Counterfactual stops censor all later writes. "
            "Added stops count previously unstopped traces. Zero baseline exposure is a proxy for nuisance stops.",
            phase_sweep="Trace 9 only, 100 independent 1 ms grid origins spaced by 10 us. No wake jitter.",
            faults="Deterministic one-fault perturbations. Source every 20 ms, writes at 20:2:200 ms, age 16 ms at "
            "first write. Stall at 100 ms releases backlog at 154 ms. A receiver stall also masks timer polls. "
            "Only one short dropout is tolerated here. No command recovery or success is inferred.",
            threaded="Separate C++ receiver on WSL steady_clock, 1 ms nominal period, 2 ms reserve. A producer publishes "
            "one synthetic 16 ms-old command then sleeps 85 ms. Receiver samples are actual elapsed ns from "
            "publication, not the recorded live replay. Results vary with host scheduling.",
        ),
    )
    out.parent.mkdir(exist_ok=True, parents=True)
    out.write_bytes((json.dumps(result, indent=2, allow_nan=False) + "\n").encode())
    for name, r in result["profiles"].items():
        print(name, {k: v for k, v in r.items() if k != "episodes"})
    print("Phase sweep", result["phase_sweep"])
    print("Thread trips", [r["age_at_trip_ns"] for r in thread])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=OUT)
    build(p.parse_args().out)
