"""Post-hoc Rebound receiver test: enforce <60 ms at the simulated actuator on a 2 ms grid."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import shutil
import tempfile

import numpy as np

from tools import eval_rebound as ev
from tools.servo_stress import require
from tools.step_data import check, sha
from tools.train_step import write_json

BASE = "742f33fb34c2e0e7aff45ba774704e343268517f811185302bb81fcce4ab120f"
ACTORS = ("stress_s1", "stress_s2")
POSE = 37 * 8


def change(case):
    flags = case["flags"].copy()
    key = "--source-timeout-ms"
    require(flags.count(key) == 1 and flags[flags.index(key)+1] == "120", "Unexpected baseline receiver")
    flags[flags.index(key)+1] = "58"
    return dict(case, flags=flags)


def exposure(seq, age, stop, rx):
    require(len(seq) and np.isin(stop, [0, 1]).all() and np.isin(rx, [0, 1]).all()
            and not stop[:-1].any() and (rx <= stop).all(), "Bad termination")
    # The receiver can keep a stale sequence number on a damping packet.
    # The terminal stop row carries no active policy target.
    active = (seq > 0) & ~stop.astype(bool)
    require((age[active] >= 0).all() and not (age[active] % 2000).any(), "Off-grid actuator age")
    late = np.flatnonzero(active & (age >= 60000))
    return dict(active_ticks=int(active.sum()), max_applied_us=int(age[active].max(initial=0)),
                over_age_ticks=len(late), first_over_age_tick=int(late[0]) if len(late) else None,
                stop=bool(stop[-1]), receiver_stop=bool(rx[-1]))


def measure(path, row):
    with path.open(encoding="ascii") as stream:
        fields = stream.readline().strip().split(",")
        cols = ("applied_seq", "applied_age_us", "stop", "rx_fault")
        data = np.loadtxt(stream, delimiter=",", dtype=np.int64, ndmin=2, usecols=[fields.index(k) for k in cols])
    result = exposure(*data.T)
    require(len(data) == row["ticks"] and result["stop"] == row["stop"], "Termination mismatch")
    return dict(result, ticks=row["ticks"], passed=row["passed"], fall=row["fall"],
                end_x_m=row["end_x_m"], link=row["cpp"].split("link=")[-1],
                hashes={k: row[k] for k in ev.HASHES.values()})


def match(before, after, original, modified, root, dest):
    first = before["first_over_age_tick"]
    require(not before["receiver_stop"] and after["over_age_ticks"] == 0, "Unexpected exposure")
    if first is None:
        require(before == after, "Unexposed trajectory changed")
        return before["ticks"]
    require(after["ticks"] == first+1 and after["receiver_stop"] and after["link"] == "source_timeout",
            "Wrong receiver stop")
    for key, lines in (("csv", first+1), ("diag", first+2)):
        # Controller diagnostics on the intervening tick are also unchanged.
        left = (root/original[key]).read_bytes().splitlines(keepends=True)
        right = (dest/modified[key]).read_bytes().splitlines(keepends=True)
        require(len(right) == first+2 and left[:lines] == right[:lines], "Changed prefix "+key)
    # Pose 0 is the initial condition, pose (k+1) follows integration of tick k.
    old = (root/original["pose"]).read_bytes()
    new = (dest/modified["pose"]).read_bytes()
    require(old[:(first+1)*POSE] == new[:(first+1)*POSE], "Pre-intervention physics changed")
    return first


def totals(rows):
    def collect(phase):
        parts = [x[phase] for x in rows]
        counts = {k: sum(p[k] for p in parts)
                  for k in ("ticks", "active_ticks", "over_age_ticks", "stop", "receiver_stop", "fall", "passed")}
        return dict(counts, max_applied_us=max(p["max_applied_us"] for p in parts),
                    over_age_episodes=sum(p["over_age_ticks"] > 0 for p in parts))

    before, after = collect("before"), collect("after")
    pairs = [(r["before"], r["after"]) for r in rows]
    return dict(episodes=len(rows), before=before, after=after,
                identical=sum(a == b for a, b in pairs),
                shortened_ticks=before["ticks"]-after["ticks"],
                removed_active_ticks=before["active_ticks"]-after["active_ticks"],
                new_stops=sum(not a["stop"] and b["stop"] for a, b in pairs),
                fall_to_stop=sum(a["fall"] and b["stop"] for a, b in pairs),
                controller_to_receiver=sum(a["stop"] and b["receiver_stop"] for a, b in pairs),
                losses=sum(a["passed"] and not b["passed"] for a, b in pairs),
                gains=sum(not a["passed"] and b["passed"] for a, b in pairs))


def run(root, build, output, jobs):
    source = root/"summary.json"
    check(source, BASE)
    doc = ev.relay.read(source)
    check(root/"matrix.json", doc["matrix_sha256"])
    matrix = ev.relay.read(root/"matrix.json")
    spec, scenes = matrix["protocol"], matrix["scenes"]
    require(doc["complete"] and spec["cases"] == ev.matrix() and spec["clock"] == ev.CLOCK
            and spec["timing_sha256"] == ev.RAW_SHA, "Different experiment")
    for name, digest in spec["native"].items():
        check(build/name, digest)
    check(Path(ev.__file__), spec["sources"]["tools/eval_rebound.py"])
    check(ev.OLD/"summary.json", spec["relay_summary"])
    weights = ev.relay.read(ev.OLD/"summary.json")["models"]
    cases = {c["case"]: c for c in spec["cases"]}
    rows = [r for r in doc["episodes"] if r["actor"] in ACTORS]
    require(len(rows) == len({(r["actor"], r["case"]) for r in rows}) == 48, "Missing reference")
    groups = ev.timings()
    with tempfile.TemporaryDirectory(prefix="receiver-") as temp, ThreadPoolExecutor(max_workers=jobs) as pool:
        cache = Path(temp)
        models = {}
        for name in ("relay_s1", "relay_s2", "lead_s1", "lead_s2"):
            path = Path("runs/g1_"+name.split("_")[0])/"models"/name/"perceptive.onnx"
            models[name] = cache/(name+".onnx")
            shutil.copyfile(path, models[name])
            check(models[name], weights[name]["sha256"])
        shutil.copyfile(ev.OLD/"relay_s1/meta.txt", cache/"meta.txt")
        check(cache/"meta.txt", ev.relay.prior.CONTROL_SHA)
        for course, info in scenes.items():
            path = cache/(course+".mjb")
            shutil.copyfile(root/path.name, path)
            check(path, info["sha256"])
        for part in ("first", "second"):
            for actor in ACTORS:
                (cache/part/actor).mkdir(parents=True)

        def trial(r):
            actor = r["actor"]
            c = cases[r["case"]]
            require(all(r[k] == v for k, v in c.items()), "Mismatched case")
            replacement = change(c)
            arm, seed = actor.rsplit("_", 1)
            require(ev.schedule(groups, arm, seed, c) == ev.schedule(groups, arm, seed, replacement),
                    "Timing changed")
            runs = [ev.execute(build, cache, models, actor, replacement, cache/part/actor, groups, scenes)
                    for part in ("first", "second")]
            require(runs[0] == runs[1], "Different native rerun")
            for k, digest in ev.HASHES.items():
                check(root/r[k], r[digest])
            dest = cache/"first"
            a, b = measure(root/r["csv"], r), measure(dest/runs[0]["csv"], runs[0])
            common = match(a, b, r, runs[0], root, dest)
            subset = ("nongap" if c["scene"] != "gap" else "regression" if c["split"] == "regression"
                      else "noise" if c.get("stress") else "primary")
            return dict(actor=actor, case=c["case"], stratum=subset, identical_prefix_ticks=common,
                        before=a, after=b, shortened_ms=(a["ticks"]-b["ticks"])*2)

        results = list(pool.map(trial, rows))
    check(source, BASE)
    report = dict(summary_sha256=BASE, matrix_sha256=doc["matrix_sha256"], timing_sha256=ev.RAW_SHA,
                  native=spec["native"], source_sha256=sha(Path(__file__)),
                  repetitions=2, native_runs=2*len(rows), prefix_exact=True,
                  baseline_timeout_ms=120, receiver_timeout_ms=58, overall=totals(results),
                  by_stratum={k: totals([r for r in results if r["stratum"] == k])
                              for k in ("primary", "noise", "regression", "nongap")},
                  episodes=results,
                  scope="Post-hoc Rebound stress only. Change --source-timeout-ms from 120 to 58. "
                        "Strict > timeout on 2 ms ticks enforces source age <60 ms for nonzero active "
                        "policy commands at the simulated receiver. Idle and damping are excluded. "
                        "The original source stamps, delay schedules, actions and physics must match before "
                        "the first violation. Stops censor later behavior. A fall replaced by a stop is not a recovery.")
    write_json(output, report)
    print(json.dumps(report["overall"]), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ev.ROOT)
    p.add_argument("--build-dir", type=Path, default=ev.BUILD)
    p.add_argument("--output", type=Path, default=ev.REVIEW/"receiver.json")
    p.add_argument("--jobs", type=int, choices=range(1, 9), default=6)
    args = p.parse_args()
    run(args.root, args.build_dir, args.output, args.jobs)
