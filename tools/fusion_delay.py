"""Post-hoc scan timing probes on five paired Fusion gap courses.

Reuse the main combined runs as references. Each extra condition gets two
independent native executions with full trace, CSV and servo digest checks.
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import json
from pathlib import Path
import tempfile

import numpy as np

from cpp_deploy.run_sil import TRACE
from tools import eval_fusion as study, replay_waits
from tools.eval_alignment import FIXED
from tools.eval_ascent import check, dump, score
from tools.servo_stress import check_servo, require
from tools.stairs import sha

SCHEDULES = {"combined": (20, 0), "repeat40": (40, 0), "delay40": (20, 40)}
ARMS = ("step", "fusion")
ACTORS = tuple(f"{arm}_s{i}" for arm in ARMS for i in (1, 2))
METRICS = ("passed", "clean_pass", "fall", "stop", "wall", "pit")


def matrix():
    refs = [c for c in study.matrix() if c["scene"] == "gap" and c["split"] == "holdout"
            and c["profile"] == "combined" and not c.get("stress")]
    require(len(refs) == len({c["course"] for c in refs}) == 5, "Expected five combined gap courses")
    probes = []
    for c in refs:
        flags = c["flags"]
        require("--masked-scan" in flags and not {"--noise", "--occluded", "--dropout"}.intersection(flags),
                "Expected unperturbed masked scans")
        for name, (period, delay) in SCHEDULES.items():
            if name == "combined":
                continue
            updated = flags.copy()
            for key, old, new in (("--scan-period-ms", 20, period), ("--scan-ms", 0, delay)):
                require(flags.count(key) == 1 and flags[flags.index(key)+1] == str(old), f"Unexpected {key}")
                updated[flags.index(key)+1] = str(new)
            probes.append(dict(c, split="probe", case=c["case"]+"_"+name, schedule=name, flags=updated))
    return refs, probes


def scan_clock(ages, schedule, trace=None):
    """Check every pre-step timestamp. Count repeats only among real 50 Hz inputs."""
    period, lag = (ms * 1000 for ms in SCHEDULES[schedule])
    now = np.arange(len(ages), dtype=np.int64) * 2000
    stamp = np.maximum(0, now - lag) // period * period
    require(len(now) and np.array_equal(now - stamp, ages), "Incorrect scan age")
    if trace is not None:
        require(np.array_equal(trace["now_us"], now) and np.array_equal(trace["scan_timestamp_us"], stamp),
                "Trace disagrees with the scan clock")
        scan = trace["scan"]
        # The masked FIFO contains zero placeholders until the first scan arrives.
        # That real scan also has stamp 0. The transition is not a held payload.
        require(np.isfinite(scan).all() and not scan[now < lag].any(), "Invalid scan or startup payload")
        held = (np.diff(stamp) == 0) & (now[:-1] >= lag)
        require(np.array_equal(scan[1:][held], scan[:-1][held]), "Held scan changed without acquisition")
    policy = slice(None, None, 10)
    stamps = stamp[policy]
    startup = int(np.count_nonzero(now[policy] < lag))
    delivered = stamps[startup:]
    require(len(delivered) >= 2, "Insufficient policy decisions")
    return dict(decisions=len(stamps), startup=startup,
                repeated_stamps=int(np.count_nonzero(np.diff(stamps) == 0)),
                held_after_startup=int(np.count_nonzero(np.diff(delivered) == 0)),
                age_us=dict(Counter(str(int(age)) for age in ages[policy])))


def clocks(csv, schedule, trace=None):
    """The legacy checker assumes fresh scans. Keep all other combined link clocks unchanged."""
    with csv.open() as f:
        names = next(f).strip().split(",")
        data = np.loadtxt(f, delimiter=",", ndmin=2).view([(k, "f8") for k in names]).ravel()
    period, lag = SCHEDULES[schedule]
    link = replace(FIXED, scan_period_ms=period, scan_ms=lag)
    expected = replay_waits.timeline(len(data), link, np.zeros((len(data)+9)//10, dtype=int))
    valid = data["stop"] == 0
    failed = (data["fail_drop"] + data["fail_height"] + data["fail_tilt"]) > 0
    require(np.array_equal(failed, data["survived"] == 0) and not (failed | ~valid)[:-1].any(),
            "Inconsistent termination")
    require(not any(data[k].any() for k in ("rx_fault", "dropped", "rejected")), "Transport fault")
    for key, value in expected.items():
        require(np.array_equal(data[key][valid], value[valid]), f"Incorrect {key}")
    if trace is not None:
        sensor = np.arange(len(data)) * 2000 - expected["sensor_age_us"]
        require(np.array_equal(trace["timestamp_us"], sensor), "Wrong trace sensor clock")
    return scan_clock(data["scan_age_us"], schedule, trace)


def totals(rows):
    require(len(rows) == len({(r["actor"], r["course"], r["schedule"]) for r in rows}) == 60,
            "Missing or duplicate pairing")
    keys = [(seed, c["course"]) for seed in ("s1", "s2") for c in matrix()[0]]

    def group(arm, schedule):
        found = {(r["actor"].split("_")[1], r["course"]): r for r in rows
                 if r["schedule"] == schedule and r["actor"] in (arm+"_s1", arm+"_s2")}
        require(set(found) == set(keys), "Missing arm, course or seed")
        return found

    def compare(new, ref):
        return {k: dict(gained=[f"{s}/{c}" for s, c in keys if new[s, c][k] and not ref[s, c][k]],
                        lost=[f"{s}/{c}" for s, c in keys if ref[s, c][k] and not new[s, c][k]])
                for k in ("passed", "clean_pass")}

    def counts(part):
        return dict(n=len(part), **{k: sum(r[k] for r in part) for k in METRICS})

    result = {}
    for name, (period, lag) in SCHEDULES.items():
        arms = {arm: group(arm, name) for arm in ARMS}
        stats = result[name] = dict(period_ms=period, lag_ms=lag)
        for arm, part in arms.items():
            stats[arm] = counts(part.values())
            stats[arm]["by_seed"] = {s: counts([r for (seed, _), r in part.items() if seed == s])
                                     for s in ("s1", "s2")}
        stats["fusion_vs_step"] = compare(arms["fusion"], arms["step"])
        if name != "combined":
            stats["vs_combined"] = {a: compare(arms[a], group(a, "combined")) for a in ARMS}
        timing = [r["clock"] for r in rows if r["schedule"] == name]
        stats["clock"] = {k: sum(t[k] for t in timing)
                          for k in ("decisions", "startup", "repeated_stamps", "held_after_startup")}
        stats["clock"]["age_us"] = dict(sum((Counter(t["age_us"]) for t in timing), Counter()))
    return result


def run(root, build, out, jobs, verify=False):
    require(jobs in (1, 2), "Use at most two workers")
    src, dest = root/"eval", root/"delay"
    if not verify and (dest.exists() or out.exists()):
        raise FileExistsError("Existing probe results. Use --verify to regenerate and compare.")
    refs, probes = matrix()
    doc = study.freeze(src, build, study.sources()[0], True)
    source_sha = sha(src/"summary.json")
    source = json.loads((src/"summary.json").read_bytes())
    check(src/"matrix.json", source["matrix_sha256"])
    require(source["complete"] and set(source["models"]) == study.ACTORS, "Incomplete main evaluation")
    study.stride.old.audit.check_order(source["episodes"], study.ACTORS, doc["protocol"]["cases"])
    main = {(r["actor"], r["case"]): r for r in source["episodes"]}
    models = {}
    reference = []
    for actor in ACTORS:
        info = source["models"][actor]
        models[actor] = src/info["relative_path"]
        check(models[actor], info["sha256"])
        check(src/actor/"meta.txt", study.CONTROL_SHA)
        for c in refs:
            row = main[actor, c["case"]]
            csv = src/row["csv"]
            verified = study.measure(actor, c, csv, src/row["servo_file"], doc["scenes"], {}, row["cpp"], True)
            require(row == verified, f"Changed reference {csv}")
            reference.append(dict(row, schedule="combined", clock=clocks(csv, "combined")))

    def execute(actor, c, folder, trace):
        csv = folder/(c["case"]+".csv")
        servo = folder/(c["case"]+".servo.json")
        spec = dict(c, flags=[*c["flags"], "--trace", str(trace)])
        stdout = study.stride.old.simulate(build, src, models[actor], src/actor/"meta.txt", spec, csv, servo)
        return dict(cpp=stdout, csv_sha256=sha(csv), servo_sha256=sha(servo), trace_sha256=sha(trace))

    def trial(pair):
        actor, c = pair
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            trace = folder/"trace.bin"
            hashes = execute(actor, c, folder, trace)
            csv, servo = folder/(c["case"]+".csv"), folder/(c["case"]+".servo.json")
            gaps = doc["scenes"][c["course"]]["gaps_m"]
            row = study.stride.command_score({**c, **score(csv, c, gaps)})
            study.stride.verify_command(csv, row, gaps)
            check_servo(json.loads(servo.read_bytes()), c["profile"], row["ticks"], row["stop"])
            require(trace.stat().st_size == row["ticks"] * TRACE.itemsize, "Wrong trace length")
            clock = clocks(csv, c["schedule"], np.fromfile(trace, dtype=TRACE))
            target = directory/actor
            if verify:
                check(target/csv.name, hashes["csv_sha256"])
                check(target/servo.name, hashes["servo_sha256"])
            else:
                repeat = folder/"repeat"
                repeat.mkdir()
                require(hashes == execute(actor, c, repeat, repeat/"trace.bin"),
                        f"Non-reproducible native run {actor}/{c['case']}")
                for path in (csv, servo):
                    (target/path.name).write_bytes(path.read_bytes())
            return dict(row, **hashes, actor=actor, csv=f"{actor}/{csv.name}",
                        servo_file=f"{actor}/{servo.name}", clock=clock)

    with tempfile.TemporaryDirectory(dir=root if not verify else None) as tmp:
        directory = dest if verify else Path(tmp)/"delay"
        if not verify:
            for actor in ACTORS:
                (directory/actor).mkdir(parents=True)
        with ThreadPoolExecutor(max_workers=jobs) as pool:
            rows = list(pool.map(trial, [(a, c) for a in ACTORS for c in probes]))
        check(src/"summary.json", source_sha)
        check(src/"matrix.json", source["matrix_sha256"])
        for actor, path in models.items():
            check(path, source["models"][actor]["sha256"])
        report = dict(schema=1, main_summary_sha256=source_sha, main_matrix_sha256=source["matrix_sha256"],
                      probe_sha256=sha(Path(__file__)), references=len(reference), probes=len(rows),
                      native_runs_per_probe=2, matching=["stdout", "csv", "servo", "trace"],
                      scope="Post-hoc closed-loop SIL sensitivity on five reused gap courses and two seeds. "
                            "Counts include failures. Direct paired comparisons reuse the same course and seed.",
                      clock_scope="500 Hz native telemetry checked at every tick. Histograms include all 50 Hz "
                                  "decisions. Repeated stamps include the masked FIFO startup zeros. "
                                  "Held counts exclude startup and the first actual delivery.",
                      schedules=totals(reference + rows))
        raw = dict(report, episodes=rows)
        summary = directory/"summary.json"
        if verify:
            require(json.loads(summary.read_bytes()) == raw, "Stored native results differ")
            require(json.loads(out.read_bytes()) == dict(report, summary_sha256=sha(summary)),
                    "Review differs from native results")
        else:
            dump(summary, raw)
            directory.rename(dest)
            out.parent.mkdir(parents=True, exist_ok=True)
            dump(out, dict(report, summary_sha256=sha(dest/"summary.json")))
        return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--build-dir", type=Path, default=Path("/tmp/g1_fusion_sil"))
    p.add_argument("--root", type=Path, default=Path("runs/g1_fusion"))
    p.add_argument("--out", type=Path, default=Path("review/g1-fusion/delay.json"))
    p.add_argument("--jobs", type=int, choices=(1, 2), default=2)
    p.add_argument("--verify", action="store_true", help="Replay all probes and compare without writing.")
    args = p.parse_args()
    result = run(args.root, args.build_dir, args.out, args.jobs, args.verify)
    for name, stats in result["schedules"].items():
        print(name, {arm: (stats[arm]["passed"], stats[arm]["clean_pass"]) for arm in ARMS}, stats["clock"])
