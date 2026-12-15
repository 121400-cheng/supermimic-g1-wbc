"""Pin and time both Anchor control paths at the actual C++ step boundary."""

from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import time
import numpy as np
from tools import eval_anchor as ev, reach_bench as original
from tools import span_bench as base
from tools.step_data import check, sha
from tools.servo_stress import require

REPORT = ev.REVIEW / "bench.json"
GROUPS = ("primary", "both")
ARMS = ("short", "anchor")


# Keep the original ABBA experiment and mask word. The shadow runs the
# short-only variant on exactly the causal observations that drive Anchor.
WRAPPER = (
    original.WRAPPER.replace('"tide"+', '"short"+')
    .replace('"reach@"', '"anchor@"')
    .replace("Expected Reach", "Expected Anchor")
    .replace("first Reach command", "first Anchor command")
)


def build(temp):
    for key in (
        "cpp_deploy",
        "tools/pivot_rt",
        "tools/arc_rt",
        "tools/span_rt",
        "tools/span_future",
        "tools/tide_rt",
        "tools/tide_pose",
        "tools/reach_priority",
        "tools/anchor_rt",
        "tools/cadence_rt",
        "tools/foresight_rt",
        "tools/rebound_rt",
        "tools/relay_rt",
    ):
        dst = temp / key
        dst.parent.mkdir(exist_ok=True)
        dst.symlink_to(Path(key).resolve(), target_is_directory=True)
    rt = Path("tools/reach_rt")
    dest = temp / rt
    shutil.copytree(rt, dest)
    file = dest / "CMakeLists.txt"
    cmake = file.read_text()
    token = '"Reflex reflex_;" "reach::Control reflex_;"'
    require(cmake.count(token) == 1, "Missing wrapper hook")
    cmake = cmake.replace(
        token,
        '"Reflex reflex_;" "reach_probe::Paired reflex_;"\n  "reflex_(mode)" "reflex_(mode,path)"',
    )
    token = "control_reach.hpp"
    require(cmake.count(token) == 1, "Missing include hook")
    file.write_text(cmake.replace(token, "probe.hpp"))
    probe = temp / "build/runner/probe.hpp"
    probe.parent.mkdir(parents=True, exist_ok=True)
    probe.write_text(WRAPPER, encoding="ascii")
    subprocess.run(
        ["bash", temp / "tools/anchor_rt/build.sh", temp / "build"],
        check=True,
        env={**os.environ, "CMAKE_BUILD_PARALLEL_LEVEL": "3"},
        timeout=160,
    )
    (temp / "g1_span_sim").symlink_to(temp / "build/runner/g1_anchor_sim")
    return sha(file)


def observations(temp):
    root = ev.ROOT
    doc = ev.read(root / "summary.json")
    require(doc["complete"], "Unfinished matrix")
    check(root / "matrix.json", doc["matrix_sha256"])
    spec = ev.read(root / "matrix.json")
    for name, h in spec["protocol"]["sources"].items():
        check(Path(name), h)
    lookup = {(r["actor"], r["case"]): r for r in doc["episodes"]}
    schedule = ev.pv.old.timings()
    cases = [r for r in ev.matrix() if r["group"] in GROUPS]
    require(len(cases) == 10, "Unexpected matched cases")
    for c in cases:
        name = c["course"] + ".mjb"
        shutil.copyfile(root / name, temp / name)
        check(temp / name, spec["scenes"][c["course"]]["sha256"])
    shutil.copyfile(ev.pv.old.OLD / "relay_s1/meta.txt", temp / "meta.txt")
    check(temp / "meta.txt", ev.pv.old.relay.prior.CONTROL_SHA)
    for seed in ev.SEEDS:
        actor = "anchor_" + seed
        (temp / actor).mkdir()
        lead = "lead_" + seed
        shutil.copyfile(
            Path("runs/g1_lead/models") / lead / "perceptive.onnx",
            temp / (lead + ".onnx"),
        )
        check(temp / (lead + ".onnx"), spec["protocol"]["models"][lead])
        name = "relay_" + seed
        dest = temp / (name + ".onnx")
        shutil.copyfile(Path("runs/g1_relay/models") / name / "perceptive.onnx", dest)
        check(dest, spec["protocol"]["models"][name])
    return cases, schedule, spec, lookup


def collect(temp):
    cases, schedule, spec, lookup = observations(temp)
    probe = build(temp)
    allowed = sorted(os.sched_getaffinity(0))
    cpu = allowed[-1]
    manifest = []
    before = base.snapshot(cpu)
    start = time.monotonic()
    try:
        os.sched_setaffinity(0, {cpu})
        for seed in ev.SEEDS:
            actor = "anchor_" + seed
            for c in cases:
                row = ev.prior_stage.prior_stage.prior_stage.execute(
                    temp, temp, actor, c, schedule, spec["scenes"]
                )
                old = lookup[actor, row["case"]]
                for h in ev.HASHES.values():
                    require(row[h] == old[h], "Instrumented run changed " + h)
                diag = temp / row["diag"]
                pin, invol, vol = map(
                    int, Path(str(diag) + ".switches").read_text().split()
                )
                require(pin == cpu, "Unpinned replay")
                path = Path(str(diag) + ".times")
                require(
                    path.stat().st_size == 64 * old["ticks"], "Missing controller calls"
                )
                manifest.append(
                    dict(
                        actor=actor,
                        case=row["case"],
                        group=c["group"],
                        ticks=row["ticks"],
                        involuntary=invol,
                        voluntary=vol,
                        diag=row["diag"],
                        sha256={h: row[h] for h in ev.HASHES.values()},
                    )
                )
                print(len(manifest), row["case"], row["ticks"], flush=True)
    finally:
        os.sched_setaffinity(0, set(allowed))
    after = base.snapshot(cpu)
    busy = {
        k: 1 - (after[k][1] - before[k][1]) / (after[k][0] - before[k][0])
        for k in ("all", "pin")
    }
    data = dict(
        episodes=manifest,
        cmake_sha256=probe,
        host=dict(
            pinned_cpu=cpu,
            logical_cpus=len(allowed),
            elapsed_s=time.monotonic() - start,
            load_1m_before=before["load_1m"],
            load_1m_after=after["load_1m"],
            busy=busy,
            wsl="microsoft" in Path("/proc/sys/kernel/osrelease").read_text().lower(),
            cpu_model=next(
                line.split(":", 1)[-1].strip()
                for line in Path("/proc/cpuinfo").read_text().splitlines()
                if line.startswith("model name")
            ),
            compiler=subprocess.check_output(
                ["g++", "-dumpfullversion"], text=True
            ).strip(),
        ),
    )
    (temp / "manifest.json").write_text(json.dumps(data))
    return data


def masks(table):
    require(
        table.ndim == 2 and table.shape[1] == 8 and len(table) > 0,
        "Invalid timing trace",
    )
    u, v = table[:, 4], table[:, 5]
    for m in (u, v):
        require(
            np.all(m < 16384)
            and all(np.all(((m >> off) & 3) < 3) for off in (0, 7, 9))
            and np.all(((m >> 4) & 7) <= 5),
            "Invalid controller state",
        )
    adaptive = (u >> 9) & 3
    early = (v >> 7) & 3
    require(
        np.array_equal(u & 0x2780, v & 0x2780),
        "Shared alarms or authorization diverged",
    )
    require(
        np.array_equal(u & 3, adaptive)
        and np.all(((v & 3) == 0) | ((v & 3) == adaptive)),
        "Alarm selection diverged",
    )

    def accepted(m):
        return ((m & 3) != 0) & (((m >> 4) & 7) == 0) & (((m >> 2) & 3) == 1)

    a, b = accepted(u), accepted(v)
    alarm = (adaptive != 0) | (early != 0)
    return dict(
        all=np.ones(len(v), bool),
        either_alarm=alarm,
        both_accepted=a & b,
        short_accepted=a,
        anchor_accepted=b,
        preparation=(adaptive == 0) & (early > 0),
        anchor_active=(v & 12) > 0,
        stance_or_waist=(v & 0x1800) > 0,
        permit=(v & 0x2000) > 0,
        suppressed=(adaptive > 0) & ((v & 3) == 0),
        quiet=(((u | v) & 15) == 0) & ~alarm,
    )


def timing(rows, reverse=None):
    result = original.timing(rows, reverse)
    if result is not None:
        result["short"] = result.pop("tide")
        result["anchor"] = result.pop("reach")
    return result


def analyze(temp, manifest):
    episodes = manifest["episodes"]
    results = [original.trace(temp, r) for r in episodes]
    x = np.concatenate(results)
    flags = masks(x)
    host = manifest["host"]
    for name in ("voluntary", "involuntary"):
        host[name + "_switches"] = sum(r[name] for r in episodes)
    report = dict(
        host=host,
        cmake_sha256=manifest["cmake_sha256"],
        episodes=episodes,
        events_sha256=hashlib.sha256(x[:, 4:7].tobytes()).hexdigest(),
        unique_ticks={k: int(m.sum()) for k, m in flags.items()},
        pooled={k: timing(x[m]) for k, m in flags.items()},
        by_order={
            key: {
                k: timing(x[flags[k]], i)
                for k in ("all", "both_accepted", "anchor_accepted")
            }
            for i, key in enumerate(("short_first", "anchor_first"))
        },
        by_group={
            key: timing(
                np.concatenate(
                    [
                        a
                        for r, a in zip(episodes, results, strict=True)
                        if r["group"] == key
                    ]
                )
            )
            for key in GROUPS
        },
        clock_ns=base.stats(x[:, 7]),
    )
    return report


def bundle(runs):
    require(len(runs) > 0, "No timing trials")
    for r in runs[1:]:
        for key in ("cmake_sha256", "events_sha256", "unique_ticks"):
            require(r[key] == runs[0][key], "Replay mismatch on " + key)
        for a, b in zip(r["episodes"], runs[0]["episodes"], strict=True):
            require(
                all(
                    a[k] == b[k] for k in ("actor", "case", "group", "ticks", "sha256")
                ),
                "Trajectory divergence",
            )
    src = ev.read(ev.ROOT / "matrix.json")["protocol"]["sources"]
    for path in (
        Path("tools/reach_bench.py"),
        Path("tools/anchor_bench.py"),
        Path("tools/span_bench.py"),
    ):
        src[path.as_posix()] = sha(path)
    return dict(
        sources=src,
        probe_sha256=hashlib.sha256(WRAPPER.encode("ascii")).hexdigest(),
        matrix_sha256=sha(ev.ROOT / "matrix.json"),
        summary_sha256=sha(ev.ROOT / "summary.json"),
        budget_ns=base.BUDGET_NS,
        order=["short", "anchor", "anchor", "short"],
        trials=runs,
        scope="Pinned non-isolated Linux CPU. On each physical Anchor replay tick, four independent controller instances consume identical inputs. Only the first Anchor command drives the simulated plant. Short is evaluated in shadow. Both consume the two raw alarms. All five Anchor trace hashes must match the frozen matrix.",
        measured="Complete reach::Control::step, from an existing low-level policy target through the observers, branch-specific prediction, planning, drive and torque projection. Includes support and waist handling in Anchor. Excludes upstream policy, packet preparation, transport, physics, duplicate checks and logging. No end-to-end or hard deadline guarantee.",
        interpretation="Two samples per arm per tick. Includes episode starts and unadjusted steady-clock overhead. Quantiles use nearest observations. Signed paired changes use Anchor minus Short in each adjacent pair. Accepted means a chosen hit, stage one and no rejection. Shared scheduling load may dominate tails. Repeated runs on the same scenarios do not increase the unique observation count.",
    )


def save(data, out):
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes((json.dumps(data, indent=2, allow_nan=False) + "\n").encode())
    print(sha(out))
    for r in data["trials"]:
        print(r["host"])
        print(r["unique_ticks"])
        for key in ("all", "both_accepted", "anchor_accepted"):
            print(key, r["pooled"][key])


def run(out):
    with tempfile.TemporaryDirectory(prefix="g1-anchor-bench-") as directory:
        temp = Path(directory)
        save(bundle([analyze(temp, collect(temp))]), out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=REPORT)
    run(parser.parse_args().out)
