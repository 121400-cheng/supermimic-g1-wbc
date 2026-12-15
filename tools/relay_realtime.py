"""Run the standalone C++17 mailbox tests and replay measured paired inference durations."""
from __future__ import annotations

import argparse
from array import array
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile

SOURCE = Path(__file__).parent / "relay_rt"
ARCHIVE = Path("runs/g1_horizon/timing.csv")
ARCHIVE_SHA = "4d2fa911ef5ebd234147a88dba3de15823edce6084ac10f484f98f1cb084f687"
POLL_NS = 2_000_000
PERIOD_NS = 20_000_000
RECOVERY = 50
POST, FALLBACK, BUSY, TIMEOUT, DISCARD, DEFERRED = 4, 8, 16, 32, 64, 128
WAITING, ADOPTED, HELD, STOPPED = range(4)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path, primary, fallback, expected=None):
    checksum = digest(path)
    if path.resolve() == ARCHIVE.resolve() and checksum != ARCHIVE_SHA:
        raise ValueError("Frozen timing.csv changed")
    if expected is not None and checksum != expected:
        raise ValueError("CSV SHA-256 mismatch")
    groups = {}
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        fields = reader.fieldnames or []
        required = {"mode", "seed", "case", "repeat", "tick", primary, fallback}
        if len(required) != 7 or not required.issubset(fields) or len(set(fields)) != len(fields):
            raise ValueError("Expected two distinct duration columns and episode identifiers")
        for row in reader:
            key = tuple(row[k] for k in ("mode", "seed", "case", "repeat"))
            if not all(key):
                raise ValueError("Missing episode identifier")
            tick = int(row["tick"])
            values = (int(row[primary]), int(row[fallback]))
            if min(values) < 0 or max(values) >= 2**63:
                raise ValueError("Duration outside the supported nonnegative nanosecond range")
            ticks, slots = groups.setdefault(key, ([], []))
            if tick < 0 or tick % 10 or (ticks and tick != ticks[-1]+10):
                raise ValueError(f"Non-contiguous 50 Hz timeline for {key}")
            ticks.append(tick)
            slots.append(values)
    if not groups:
        raise ValueError("Empty latency data")
    return {key: values for key, (_, values) in groups.items()}, checksum


def reference(slots, policy="adaptive", hold_ms=60):
    """Independent 2 ms event simulation. A result may be adopted only on a subsequent poll."""
    if not slots or policy not in ("primary", "fallback", "adaptive", "skip_busy") or hold_ms not in (40, 60, 80):
        raise ValueError("Invalid episode, policy or age limit")
    trace = array("Q")
    active = expired = stopped = pending = False
    seq = issued = deadline = finish = cooldown = 0
    for k in range(10*len(slots)+1):
        if stopped:
            trace.append(STOPPED)
            continue
        now = k*POLL_NS
        flags = 0
        adopted = False
        if active:
            if not expired and now >= deadline and finish > deadline:
                flags |= TIMEOUT
                expired = True
                if policy in ("adaptive", "skip_busy"):
                    cooldown = RECOVERY
            if finish <= now:
                active = False
                if expired:
                    flags |= DISCARD
                else:
                    adopted = True
                    seq = issued
                    cooldown = max(0, cooldown-1)
        age_ticks = k-(seq-1)*10 if seq else 0
        if 2*(age_ticks if seq else k) >= hold_ms:
            stopped = True
            trace.append(flags | STOPPED)
            continue
        if k % 10 == 0:
            pending = k < len(slots)*10
            if pending and active:
                flags |= BUSY
                pending = policy != "skip_busy"
        if pending and not active:
            alternate = policy == "fallback" or cooldown > 0
            issued = k//10 + 1
            finish = now + slots[issued-1][int(alternate)]
            deadline = issued*PERIOD_NS
            active, expired, pending = True, False, False
            flags |= POST | (FALLBACK if alternate else 0) | (DEFERRED if k % 10 else 0)
        mode = ADOPTED if adopted else HELD if seq else WAITING
        trace.append(mode | flags | (age_ticks << 8) | (seq << 16))
    return trace


def distribution(hist):
    """Nearest ranks over an integer histogram, with no synthetic values for empty groups."""
    n = sum(hist.values())
    result = dict(n=n, max_ms=max(hist, default=None))
    for pct in (50, 95, 99):
        total = 0
        result[f"p{pct}_ms"] = None
        for age in sorted(hist):
            total += hist[age]
            if total*100 >= pct*n:
                result[f"p{pct}_ms"] = age
                break
    return result


def summarize(traces, hold_ms):
    counts, ages, admissions, stops = Counter(), Counter(), Counter(), Counter()
    for trace in traces:
        counts["slots"] += (len(trace)-1)//10
        counts["polls"] += len(trace)-1
        last = 0
        latched = recovering = switched = False
        for tick, word in enumerate(trace):
            mode, seq, age = word & 3, word >> 16, ((word >> 8) & 255)*2
            if latched and word != STOPPED:
                raise ValueError("Latching stop was cleared without an episode reset")
            if mode == STOPPED and not latched:
                stops[2*tick] += 1
                latched = True
            if mode in (ADOPTED, HELD):
                if not seq or age != tick*2-(seq-1)*20 or not 0 <= age < hold_ms:
                    raise ValueError("Invalid effective action age")
                if mode == ADOPTED:
                    if age > 20 or seq <= last:
                        raise ValueError("Late or replayed action was admitted")
                    admissions[age] += 1
                    last = seq
                    if recovering:
                        counts["recovered"] += 1
                        recovering = False
                elif seq != last:
                    raise ValueError("Held a command that was never accepted")
                ages[age] += 1
            if tick:
                counts[mode] += 1
            if word & TIMEOUT:
                recovering = True
            if word & POST:
                if switched and not word & FALLBACK:
                    counts["resumed"] += 1
                switched = bool(word & FALLBACK)
            for flag in (POST, FALLBACK, BUSY, TIMEOUT, DISCARD, DEFERRED):
                if word & flag:
                    counts[flag] += 1
    slots, polls = counts["slots"], counts["polls"]
    valid, accepted = sum(ages.values()), sum(admissions.values())
    held_late = sum(n for age, n in ages.items() if age > 20)
    skipped = counts[BUSY]-counts[DEFERRED]
    return dict(episodes=len(traces), slots=slots, posted=counts[POST], fallback_posts=counts[FALLBACK],
                busy_releases=counts[BUSY], deferred_posts=counts[DEFERRED], busy_skips=skipped,
                stopped_slots=slots-counts[POST]-skipped, recovered_after_timeout=counts["recovered"],
                resumed_primary=counts["resumed"],
                accepted=accepted, accepted_over_20ms=0, accepted_per_slot=accepted/slots,
                deadline_misses=counts[TIMEOUT], discarded_returns=counts[DISCARD],
                outstanding_at_end=counts[POST]-accepted-counts[DISCARD],
                polls=polls, waiting_polls=counts[WAITING], held_polls=counts[HELD],
                held_over_20ms_polls=held_late, stopped_polls=counts[STOPPED],
                valid_coverage=valid/polls, within_20ms_coverage=(valid-held_late)/polls,
                adoption_age=distribution(admissions), valid_action_age=distribution(ages),
                stop_episodes=sum(stops.values()), first_stop=distribution(stops))


def baseline(episodes):
    """Reconstruct the earlier one-model-per-slot accounting, without mailbox or stopping."""
    misses = calls = backup = 0
    for slots in episodes:
        remaining = 0
        for main_ns, alt_ns in slots:
            elapsed = alt_ns if remaining else main_ns
            backup += int(remaining > 0)
            calls += 1
            if elapsed > PERIOD_NS:
                misses += 1
                remaining = RECOVERY
            elif remaining:
                remaining -= 1
    return dict(calls=calls, fallback_calls=backup, over_20ms=misses, over_20ms_fraction=misses/calls)


def native(exe, episodes, policy, limit):
    blocks = []
    expected = bytearray()
    traces = []
    for slots in episodes:
        blocks.append(str(len(slots))+"\n")
        blocks.extend(f"{a} {b}\n" for a, b in slots)
        words = reference(slots, policy, limit)
        traces.append(words)
        if sys.byteorder != "little":
            words = words[:]
            words.byteswap()
        expected.extend(words.tobytes())
    actual = subprocess.run([exe, policy, str(limit)], input="".join(blocks).encode(),
                            stdout=subprocess.PIPE, check=True, timeout=120).stdout
    if actual != expected:
        mismatch = next((i for i, (a, b) in enumerate(zip(actual, expected)) if a != b),
                        min(len(actual), len(expected)))
        raise ValueError(f"C++/Python state disagreement at poll {mismatch//8}")
    return dict(**summarize(traces, limit), compared_polls=len(actual)//8,
                transcript_sha256=hashlib.sha256(actual).hexdigest())


def run(path, out, primary="horizon_ns", fallback="lead_ns", expected=None, compiler="g++"):
    if path.resolve() == out.resolve():
        raise ValueError("Input and report must be different files")
    groups, checksum = load(path, primary, fallback, expected)
    sources = (SOURCE/"relay_scheduler.hpp", SOURCE/"scheduler_test.cpp", Path(__file__))
    flags = ["-std=c++17", "-O2", "-pthread", "-Wall", "-Wextra", "-Werror", "-pedantic"]
    modes = {}
    with tempfile.TemporaryDirectory() as tmp:
        exe = Path(tmp)/"relay_check"
        subprocess.run([compiler, *flags, sources[1], "-o", exe], check=True, timeout=120)
        stress = json.loads(subprocess.check_output([exe], timeout=120))
        for mode in sorted({k[0] for k in groups}):
            episodes = [slots for key, slots in groups.items() if key[0] == mode]
            comparison = {p: native(exe, episodes, p, 60) for p in ("primary", "fallback", "adaptive", "skip_busy")}
            sensitivity = {str(cap): native(exe, episodes, "adaptive", cap) for cap in (40, 80)}
            modes[mode] = dict(previous_accounting=baseline(episodes), **comparison,
                               adaptive_other_caps_ms=sensitivity)
    report = dict(
        schema=1, raw_sha256=checksum, rows=sum(map(len, groups.values())), episodes=len(groups),
        primary_column=primary, fallback_column=fallback,
        source_sha256={p.name: digest(p) for p in sources}, flags=flags,
        compiler=subprocess.check_output([compiler, "--version"], text=True).splitlines()[0],
        native_test=stress, modes=modes,
        protocol=dict(
            actual="Compiled standalone C++17 code. Two real threads transfer 999 input floats and 29 "
                   "output floats per message with a test barrier. Timestamps are synthetic. Boundary tests "
                   "exercise deadline, clock, stale token, nonfinite, latching and restart cases.",
            replay="Recorded per-call wall durations drive simulated time in C++ and Python. Byte-for-byte "
                   "comparison of every poll's status, event flags, action sequence and age. No new inference, "
                   "robot, transport, actuator or closed-loop simulation. Service starts at dispatch.",
            reset="Separate mode/seed/case/repeat groups. Include every scheduled slot and all polls after "
                  "a stop. Count 2 ms through the last 20 ms deadline. Initial dispatch checked separately.",
            admission="At most one job. Release every 20 ms, poll every 2 ms. Accept at age <=20 ms only. "
                      "An expired job still occupies the worker until it returns. Keep only the latest sample "
                      "until its own deadline. The skip_busy comparator drops it immediately on busy release.",
            validity="Hold a previously accepted command while its source age is strictly below 60 ms. "
                     "Without a replacement at the cap, latch stopped and emit no action. Startup uses the same "
                     "cap and emits no command until first acceptance. Additional 40/80 ms caps are sensitivity tests.",
            coverage="valid_coverage counts adopted and held commands. within_20ms_coverage excludes older "
                     "holds. Pending jobs at stop or end have no admissible action. No automatic restart.",
            adaptive="After a timeout dispatch the alternate at the next free release. Return to primary after "
                     "50 consecutive timely alternate completions. This is a scheduling hypothesis only."))
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    tmp.replace(out)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, default=ARCHIVE)
    parser.add_argument("--out", type=Path, default=Path("review/g1-relay/realtime.json"))
    parser.add_argument("--primary", default="horizon_ns", help="Primary integer nanosecond column")
    parser.add_argument("--fallback", default="lead_ns", help="Alternate integer nanosecond column")
    parser.add_argument("--expected-sha256")
    parser.add_argument("--compiler", default="g++")
    args = parser.parse_args()
    result = run(args.csv, args.out, args.primary, args.fallback, args.expected_sha256, args.compiler)
    print(result["native_test"])
    for mode, table in result["modes"].items():
        print(mode, table["previous_accounting"], table["adaptive"])
