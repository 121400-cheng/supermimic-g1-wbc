"""Measure a paced Pivot worker with simulated sensor and transport delays."""

from __future__ import annotations

import argparse
import csv
import gzip
from hashlib import sha256
import io
import json
from pathlib import Path
import subprocess

OLD = Path("runs/g1_rebound/eval")
SOURCE = "d99d5cb72b56964e56b2b6d433ff529fd109fb135e81740e72e7710830cc3e72"
CASES = (
    "gap238_offset122_v79_combined",
    "gap257_offset-53_v83_noise",
    "gap278_offset94_v81_combined",
)
RAW = Path("runs/g1_pivot/live")
OUT = Path("review/g1-pivot")
BUILD = Path("/tmp/g1_pivot_sil")
RELAY = Path("runs/g1_relay/models/relay_s1/perceptive.onnx")
LEAD = Path("runs/g1_lead/models/lead_s1/perceptive.onnx")
META = Path("runs/g1_relay/eval/relay_s1/meta.txt")


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def schedule():
    return [
        (case, mode, rep)
        for rep in (1, 2)
        for case in CASES
        for mode in (("relay", "pivot") if rep == 1 else ("pivot", "relay"))
    ]


def command(exe, c, dest, mode):
    return [
        exe,
        OLD / (c["course"] + ".mjb"),
        RELAY,
        META,
        str(c["duration_s"]),
        str(c["speed_cm_s"] / 100),
        "0",
        "0",
        "0.73",
        dest / "plant.csv",
        *c["flags"],
        "--response",
        mode,
        "--diagnostics",
        dest / "diag.csv",
        "--pose-log",
        dest / "pose.bin",
        "--servo-report",
        dest / "servo.json",
        "--durations",
        "live",
        "--fallback",
        LEAD,
    ]


def capture(root, build):
    if sha(OLD / "matrix.json") != SOURCE:
        raise ValueError("Wrong Rebound study")
    cases = {
        v["case"]: v
        for v in json.loads((OLD / "matrix.json").read_bytes())["protocol"]["cases"]
    }
    exe = build / "g1_pivot_sim"
    paths = [
        exe,
        build / "base/libg1_controller.so",
        RELAY,
        LEAD,
        META,
        OLD / "matrix.json",
        *(OLD / (cases[k]["course"] + ".mjb") for k in CASES),
    ]
    inputs = {str(k): sha(k) for k in paths}
    root.mkdir(exist_ok=False, parents=True)
    (root / "inputs.json").write_text(json.dumps(inputs, indent=2))
    for i, (case, mode, rep) in enumerate(schedule()):
        c = cases[case]
        dest = root / f"{i:02d}"
        dest.mkdir()
        args = command(exe, c, dest, mode)
        (dest / "command.json").write_text(json.dumps(list(map(str, args))))
        print(i, case, mode, rep, flush=True)
        result = subprocess.run(args, check=True, timeout=90, stdout=subprocess.PIPE)
        (dest / "output.txt").write_bytes(result.stdout)
    if inputs != {str(k): sha(k) for k in paths}:
        raise ValueError("Inputs changed during the campaign")
    print("Capture complete", flush=True)


WALL = "tick begin controller fast finished write".split()
JOB = "slot submit start end".split()
DIAG = "sensor_us adopted seq timeout fallback holding_backup hit".split()
PLANT = "applied_seq action_age_us applied_age_us send_age_us packet_seq stop survived".split()
FIELDS = ["episode", *WALL, *JOB, *DIAG, *PLANT]
PERIOD = 2_000_000


def need(ok, msg):
    if not ok:
        raise ValueError(msg)


def table(path):
    with path.open(encoding="ascii", newline="") as f:
        return list(csv.DictReader(f))


def raw_rows(folder, i):
    jobs = iter(table(folder / "diag.csv.jobs"))
    plant, diag, wall = (
        table(folder / name) for name in ("plant.csv", "diag.csv", "diag.csv.wall")
    )
    records = []
    for t, (p, d, w) in enumerate(zip(plant, diag, wall, strict=True)):
        need(
            t == int(d["tick"]) == int(w["tick"])
            and abs(float(p["t"]) * 500 - t - 1) < 1e-6,
            "Tick drift",
        )
        need(
            p["policy_seq"] == d["seq"]
            and int(p["sensor_age_us"]) + int(d["sensor_us"]) == 2000 * t,
            "Clock drift",
        )
        j = {k: "0" for k in JOB}
        if int(d["posted"]):
            j = next(jobs, None)
            need(
                j and j["fallback"] == d["fallback"] and int(j["slot"]) > 0,
                "Missing job",
            )
        row = dict(episode=i)
        for record, columns in ((w, WALL), (j, JOB), (d, DIAG), (p, PLANT)):
            row.update({key: int(record[key]) for key in columns})
        records.append(row)
    need(next(jobs, None) is None, "Unexpected job")
    need(
        (folder / "pose.bin").stat().st_size == (len(records) + 1) * 37 * 8,
        "Wrong pose count",
    )
    return records


METRICS = (
    "lateness",
    "sample",
    "controller",
    "reflex",
    "diagnostics_and_write",
    "tick_compute",
    "sample_to_submit",
    "queue",
    "inference",
    "worker",
    "sample_to_finish",
    "sample_to_adopt",
    "transport",
    "first_applied",
    "applied",
    "first_sim",
    "applied_sim",
    "fast_sample_to_write",
    "hit_to_write",
)


def quantiles(values):
    vals = sorted(values)

    # Nearest rank, in milliseconds. Keep integer nanosecond resolution.
    def rank(pct):
        return vals[(len(vals) * pct + 99) // 100 - 1] / 1e6 if vals else None

    return dict(n=len(vals), p50=rank(50), p95=rank(95), p99=rank(99), max=rank(100))


def stats(records):
    pooled = {k: [] for k in METRICS}
    counts = dict(
        episodes=0,
        ticks=0,
        posted=0,
        adopted=0,
        timeout=0,
        stop=0,
        fall=0,
        passed=0,
        fallback_posts=0,
        tick_deadline_misses=0,
        late_starts=0,
        compute_over_2ms=0,
        deferred=0,
        hits=0,
        active_ticks=0,
    )
    for tickset, passed in records:
        values, result = trace(tickset)
        for k in METRICS:
            pooled[k].extend(values[k])
        for k, v in result.items():
            counts[k] += v
        counts["episodes"] += 1
        counts["passed"] += int(passed)
    counts["first_over_20ms"] = sum(v > 20_000_000 for v in pooled["first_applied"])
    counts["applied_at_least_60ms"] = sum(v >= 60_000_000 for v in pooled["applied"])
    counts["applied_sim_at_least_60ms"] = sum(
        v >= 60_000_000 for v in pooled["applied_sim"]
    )
    counts["first_sim_over_20ms"] = sum(v > 20_000_000 for v in pooled["first_sim"])
    return {**counts, **{k + "_ms": quantiles(v) for k, v in pooled.items()}}


def trace(rows):
    """Reconcile producer, worker, hold and delayed simulated receiver using independent clocks."""
    need(0 < len(rows) <= 3500, "Unexpected trial length")
    values = {k: [] for k in METRICS}
    counts = dict(
        ticks=len(rows),
        posted=0,
        adopted=0,
        timeout=0,
        stop=0,
        fall=0,
        fallback_posts=0,
        tick_deadline_misses=0,
        late_starts=0,
        compute_over_2ms=0,
        deferred=0,
        hits=0,
        active_ticks=0,
    )
    jobs = {}
    active = applied = last_end = 0
    timed_out = set()
    for t, r in enumerate(rows):
        begin, ctrl, fast, finish, write = (r[k] for k in WALL[1:])
        need(
            r["tick"] == t
            and (rows[t - 1]["write"] if t else 0)
            <= begin
            <= ctrl
            <= fast
            <= finish
            <= write,
            "Non-monotonic wall clock",
        )
        need(r["sensor_us"] == max(0, t - 4) * 2000, "Invalid or future sensor sample")
        need(
            all(
                r[k] in (0, 1)
                for k in (
                    "adopted",
                    "timeout",
                    "fallback",
                    "holding_backup",
                    "survived",
                    "stop",
                )
            )
            and r["hit"] in (-1, 0, 1),
            "Invalid flags",
        )
        need(
            t == len(rows) - 1 or (r["survived"] and not r["stop"]), "After termination"
        )
        late = begin - PERIOD * t
        need(late >= 0, "Early tick")
        counts["tick_deadline_misses"] += write > PERIOD * (t + 1)
        counts["late_starts"] += late >= PERIOD
        counts["compute_over_2ms"] += write - begin > PERIOD
        counts["timeout"] += r["timeout"]
        counts["hits"] += r["hit"] >= 0
        counts["stop"] += r["stop"]
        counts["fall"] += 1 - r["survived"]
        if t:
            values["lateness"].append(late)
            values["sample"].append(ctrl - begin)
            values["controller"].append(fast - ctrl)
            values["reflex"].append(finish - fast)
            values["diagnostics_and_write"].append(write - finish)
            values["tick_compute"].append(write - begin)
        if r["timeout"]:
            last = next(reversed(jobs), 0)
            need(
                last > active and last not in timed_out and (t - jobs[last][0]) == 10,
                "Wrong timeout",
            )
            timed_out.add(last)
        if r["adopted"]:
            active = r["seq"]
            need(
                active
                and active == next(reversed(jobs), 0)
                and active not in timed_out
                and active > rows[t - 1]["seq"],
                "Unknown or expired adoption",
            )
            source, end, fallback = jobs[active]
            need(
                end <= fast and (t - source) * PERIOD <= 20_000_000,
                "Future or stale inference",
            )
            counts["adopted"] += 1
            if source:
                values["sample_to_adopt"].append(fast - rows[source]["begin"])
        slot = r["slot"]
        if slot:
            need(
                slot == t // 10 + 1 and slot not in jobs,
                "Duplicate or wrong policy slot",
            )
            submit, start, end = r["submit"], r["start"], r["end"]
            need(
                last_end <= submit
                and ctrl <= submit <= fast
                and submit <= start <= end,
                "Invalid worker times",
            )
            last_end = end
            decision = (slot - 1) * 10
            source = rows[decision]["sensor_us"] // 2000
            need(
                0 <= source <= decision <= t < source + 10, "Late or future submission"
            )
            jobs[slot] = source, end, r["fallback"]
            counts["posted"] += 1
            counts["deferred"] += decision != t
            counts["fallback_posts"] += r["fallback"]
            if source:
                values["sample_to_submit"].append(submit - rows[source]["begin"])
                values["queue"].append(start - submit)
                values["inference"].append(end - start)
                values["worker"].append(end - submit)
                values["sample_to_finish"].append(end - rows[source]["begin"])
        else:
            need(
                not any(r[k] for k in ("submit", "start", "end", "fallback")),
                "Unexpected worker stamps",
            )
        if r["stop"]:
            need(
                not (
                    r["seq"]
                    or r["applied_seq"]
                    or r["applied_age_us"]
                    or r["action_age_us"]
                )
                and r["packet_seq"] == t + 1
                and not r["send_age_us"],
                "Invalid local damping",
            )
            continue
        need(r["seq"] == active, "Wrong held policy")
        if active:
            src, _, backup = jobs[active]
            need(
                r["action_age_us"] == (t - src) * 2000 < 60_000
                and r["holding_backup"] == backup,
                "Stale or restamped action",
            )
        else:
            need(
                not r["action_age_us"] and not r["holding_backup"], "Unexpected startup"
            )
        need(
            r["packet_seq"] == max(0, t - 3) and r["send_age_us"] == min(t, 4) * 2000,
            "Invalid command delay",
        )
        sent = r["packet_seq"] - 1
        seq = r["applied_seq"]
        need(
            seq == (rows[sent]["seq"] if sent >= 0 else 0) and seq >= applied,
            "Wrong actuator command",
        )
        if not seq:
            need(r["applied_age_us"] == 0, "Nonzero startup age")
            continue
        source = jobs[seq][0]
        need(
            0 <= source <= sent <= t and r["applied_age_us"] == (t - source) * 2000,
            "Invalid age at receiver",
        )
        counts["active_ticks"] += 1
        if source:
            # Policy inference is not rerun when the 500 Hz reflex updates an already held packet.
            age = write - rows[source]["begin"]
            values["transport"].append(write - rows[sent]["finished"])
            values["applied"].append(age)
            values["applied_sim"].append(r["applied_age_us"] * 1000)
            newer = rows[sent]["sensor_us"] // 2000
            values["fast_sample_to_write"].append(write - rows[newer]["begin"])
            if rows[sent]["hit"] >= 0:
                values["hit_to_write"].append(write - rows[sent]["begin"])
            if applied != seq:
                values["first_applied"].append(age)
                values["first_sim"].append(r["applied_age_us"] * 1000)
        applied = seq
    return values, counts


def encode(groups):
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=FIELDS, lineterminator="\n")
    writer.writeheader()
    for rows in groups:
        writer.writerows(rows)
    return gzip.compress(stream.getvalue().encode("ascii"), mtime=0)


def decode(blob):
    stream = io.StringIO(gzip.decompress(blob).decode("ascii"))
    reader = csv.DictReader(stream)
    need(reader.fieldnames == FIELDS, "Wrong clock schema")
    groups = [[] for _ in schedule()]
    for row in reader:
        values = {k: int(v) for k, v in row.items()}
        i = values["episode"]
        need(0 <= i < len(groups), "Unexpected trial")
        groups[i].append(values)
    need(all(groups), "Missing trial")
    return groups


def summarize(groups, passes):
    plan = schedule()
    entries = list(zip(groups, passes, plan, strict=True))
    return {
        mode: stats(
            [(r, p) for r, p, (_, arm, _) in entries if mode == "all" or mode == arm]
        )
        for mode in ("relay", "pivot", "all")
    }


def publish(root, out):
    from tools import eval_stride
    from tools.servo_stress import check_servo

    base = OLD / "matrix.json"
    inputs = json.loads((root / "inputs.json").read_bytes())
    native = [p for p in inputs if Path(p).name == "g1_pivot_sim"]
    need(
        len(native) == 1 and inputs[str(base.as_posix())] == sha(base) == SOURCE,
        "Wrong live inputs",
    )
    for filename, expected in inputs.items():
        if filename != native[0] and not filename.endswith("/libg1_controller.so"):
            need(sha(Path(filename)) == expected, "Live input changed")
    matrix = json.loads(base.read_bytes())
    cases = {c["case"]: c for c in matrix["protocol"]["cases"]}
    groups = []
    trials = []
    for i, (case, mode, rep) in enumerate(schedule()):
        d = root / f"{i:02d}"
        c = cases[case]
        scene = matrix["scenes"][c["course"]]
        need(
            inputs[(OLD / (c["course"] + ".mjb")).as_posix()] == scene["sha256"],
            "Wrong scene",
        )
        cmd = json.loads((d / "command.json").read_bytes())
        expected = command(Path(native[0]), c, d, mode)
        need(
            cmd == [Path(k).as_posix() if isinstance(k, Path) else k for k in expected],
            "Mixed recording",
        )
        rows = raw_rows(d, i)
        groups.append(rows)
        score = eval_stride.old.score(d / "plant.csv", c, scene["gaps_m"])
        result = eval_stride.command_score(dict(c, **score))
        check_servo(
            json.loads((d / "servo.json").read_bytes()),
            "combined",
            len(rows),
            result["stop"],
        )
        summary = stats([(rows, result["passed"])])
        need(
            summary["fall"] == result["fall"] and summary["stop"] == result["stop"],
            "Outcome mismatch",
        )
        files = (
            "command.json",
            "plant.csv",
            "diag.csv",
            "diag.csv.wall",
            "diag.csv.jobs",
            "servo.json",
            "pose.bin",
            "output.txt",
        )
        trials.append(
            dict(
                id=i,
                case=case,
                arm=mode,
                repeat=rep,
                sha256={k: sha(d / k) for k in files},
                max_lateral_m=result["max_lateral_m"],
                end_x_m=result["end_x_m"],
                summary=summary,
            )
        )
    compact = encode(groups)
    need(decode(compact) == groups, "Clock serialization mismatch")
    desc = {
        "scope": "Paced WSL MuJoCo SIL, ONNX worker runs concurrently. Three historical cases, s1, "
        "AB then BA, two runs per arm per case. Distinct host timing per run. No hardware measurement "
        "or inference about true passage rates. Both arms compute the 500 Hz scores. Relay is shadow only.",
        "clock": "Raw steady_clock stamps in ns, sensor and age stamps in simulated us. Each step starts at begin "
        "and attempts to write by (tick+1)*2 ms from episode origin; computation excludes physics after write. "
        "A late start is at least one full period behind schedule. Physics, fixed 8 ms sensor and "
        "8 ms transport delay, scheduler expiry and actuator ages in *_sim_ms use integer 2 ms ticks. "
        "The worker supplies measured queue and service time to that scheduler, and must actually finish "
        "before adoption. Late ticks may run back to back.",
        "stages": "sample covers simulated acquisition, scan and feedback. controller includes packing and "
        "scheduler. reflex is nominal PD plus observer and optional corrections. transport spans "
        "finished on the sent packet to plant.write_command return, including diagnostics logging. "
        "Worker submission through end overlaps caller stages. sample_to_adopt ends at fast just after poll.",
        "age": "First and all applied policy ages use write - begin[source sensor tick] from the original slot, "
        "including holds for all applied. The fast path starts instead at the sensor tick of the sent "
        "PD update. hit_to_write starts at the tick of the gate, including shadow gates in relay. "
        "Idle, emergency damping and policy sources at t=0 are excluded from active age distributions. "
        "Acquisition at t=0 predates begin. Tick durations exclude tick zero, worker durations exclude "
        "slot one. Counts include startup unless derived from durations.",
        "quantiles": "Nearest rank, pooled observations in ms. 20 ms first-application counts are descriptive. "
        "The controller checks age at adoption before transport. The last write precedes physics "
        "integration and is not a motor response timestamp.",
    }
    aggregate = summarize(groups, [r["summary"]["passed"] for r in trials])
    report = dict(
        protocol=desc,
        inputs=inputs,
        source_sha256=sha(Path(__file__)),
        evidence={"live.csv.gz": sha256(compact).hexdigest()},
        by_arm=aggregate,
        episodes=trials,
    )
    out.mkdir(parents=True, exist_ok=True)
    (out / "live.csv.gz").write_bytes(compact)
    (out / "live.json").write_bytes(
        (json.dumps(report, indent=2, allow_nan=False) + "\n").encode()
    )
    print(aggregate["all"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=RAW)
    p.add_argument("--build-dir", type=Path, default=BUILD)
    p.add_argument("--out", type=Path, default=OUT)
    p.add_argument(
        "--capture",
        action="store_true",
        help="Run serial acquisition in a fresh root before publishing",
    )
    a = p.parse_args()
    if a.capture:
        capture(a.root, a.build_dir)
    publish(a.root, a.out)
