"""Isolated single-core Accord search timing and exact-key installation memo experiment."""

from __future__ import annotations
import csv
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import time

import numpy as np

from tools import eval_accord as ev
from tools.servo_stress import require
from tools.step_data import check, sha
from tools.train_step import write_json

OUT = ev.REVIEW / "timing.json"
PROBE = Path("tools/accord_timing/probe.hpp")
SCRIPT = Path("tools/accord_rt/build.sh")
MODES = ("release", "accord", "cached")
REPEATS = 3
SCOPE = "if(tr.search && tr.motion && mode.place) {"
SOURCE = """                accord::Installed installed(q[3],bus,rise,path);
                installed.configure(tr.ends,mix,scenario==1);"""


def patch(original, cached):
    def replace(text, needle, value):
        require(text.count(needle) == 1, "Changed native hook " + needle)
        return text.replace(needle, value)

    text = replace(
        original,
        '#include "./installed.hpp"',
        '#include "./installed.hpp"\n#include "./probe.hpp"',
    )
    insert = (
        SCOPE
        + "\n    accord_timing::Timer timer{tr.tested,tr.variant,tr.installSolves};"
    )
    if cached:
        insert += "\n    accord_timing::Memo memo;"
        text = replace(
            text,
            SOURCE,
            "                const auto& installed=memo.get(q[3],bus,rise,path,tr.ends,mix,scenario,center,timer.hits);",
        )
    return replace(text, SCOPE, insert)


def build(root, plan):
    """Run the pinned shell configuration, editing only generated temporary headers."""
    dest = root / "build"
    recipe = SCRIPT.read_text()
    require(
        recipe.count("cmake --build") == 1 and "g1_reach_sim -j 4" in recipe,
        "Different build recipe",
    )
    configure = recipe.split("cmake --build")[0].replace("${BASH_SOURCE[0]}", "$0")
    output = {}
    with (root / "build.log").open("wb") as f:
        subprocess.run(
            ["bash", "-c", configure, str(SCRIPT.resolve()), str(dest)],
            check=True,
            stdout=f,
        )
        folder = dest / "pact/strata/tempo/landing/anchor/runner"
        target = folder / "anchor_plan.hpp"
        source = target.read_text()
        shutil.copyfile(PROBE, folder / "probe.hpp")
        for variant in ("original", "cached"):
            modified = patch(source, variant == "cached").encode()
            target.write_bytes(modified)
            result = subprocess.run(
                ["cmake", "--build", dest, "--target", "g1_reach_sim", "-j", "1"],
                stdout=f,
            )
            if result.returncode:
                raise RuntimeError((root / "build.log").read_text()[-2800:])
            require(target.read_bytes() == modified, "Build lost isolated patch")
            check(
                folder / "base/libg1_controller.so",
                plan["native"]["libg1_controller.so"],
            )
            path = root / variant
            path.mkdir()
            (path / "base").symlink_to(folder / "base", target_is_directory=True)
            shutil.copy2(folder / "g1_accord_sim", path / "g1_span_sim")
            output[variant] = dict(
                header_sha256=sha(target), native_sha256=sha(path / "g1_span_sim")
            )
            print("Built", variant, flush=True)
    return dict(
        original_generated_sha256=hashlib.sha256(source.encode()).hexdigest(),
        variants=output,
    )


def parse(path, diag, mode):
    probes = []
    if path.exists():
        for row in path.read_text().splitlines():
            tested, variant, requests, hits, wall, cpu = map(int, row.split())
            require(
                wall > 0
                and cpu > 0
                and 0 <= hits <= requests
                and (not hits or mode == "cached"),
                "Bad timer",
            )
            probes.append(
                dict(
                    tested=tested,
                    variant=variant,
                    requests=requests,
                    hits=hits,
                    wall_ns=wall,
                    cpu_ns=cpu,
                )
            )
    with diag.open("r", encoding="ascii", newline="") as stream:
        plans = [
            (
                int(row["tick"]),
                int(row["tested"]),
                int(row["variant"]),
                int(row["installSolves"]),
            )
            for row in csv.DictReader(stream)
            if int(row["tested"]) > 0
        ]
    require(len(plans) == len(probes), "Search count mismatch")
    for row, (tick, tested, variant, requests) in zip(probes, plans, strict=True):
        require(
            (tested, variant, requests)
            == (row["tested"], row["variant"], row["requests"]),
            "Wrong event",
        )
        row["tick"] = tick
    return probes


def identity(row):
    return {key: row[key] for key in ev.HASHES.values()}


def summary(events, key):
    samples = np.array([r[key] for r in events], float) * 1.0e-3
    require(len(samples) > 0, "No measured event")
    return dict(
        samples=len(samples),
        p50_us=float(np.median(samples)),
        p95_us=float(np.percentile(samples, 95)),
        max_us=float(samples.max()),
        over_2ms=int(np.sum(samples > 2000.0)),
    )


def summarize(rows):
    by_arm = {}
    for mode in MODES:
        events = [e for r in rows if r["mode"] == mode for e in r["events"]]
        by_arm[mode] = dict(
            wall=summary(events, "wall_ns"),
            cpu=summary(events, "cpu_ns"),
            requests=sum(e["requests"] for e in events),
            hits=sum(e["hits"] for e in events),
        )
    index = {(r["case"], r["repeat"], r["mode"]): r for r in rows}
    speed = []
    for row in rows:
        if row["mode"] != "accord":
            continue
        cached = index[row["case"], row["repeat"], "cached"]
        require(cached["sha256"] == row["sha256"], "Different cached trajectory")
        for a, b in zip(row["events"], cached["events"], strict=True):
            require(
                all(a[k] == b[k] for k in ("tick", "tested", "variant", "requests")),
                "Changed candidate order",
            )
            speed.append(
                [
                    a["wall_ns"] / b["wall_ns"],
                    a["cpu_ns"] / b["cpu_ns"],
                    int(b["hits"] > 0),
                ]
            )
    pair = np.array(speed)
    matched = {}
    for label, subset in (("all", pair), ("with_hits", pair[pair[:, 2] > 0])):
        if len(subset):
            matched[label] = dict(
                n=len(subset),
                median_wall_ratio=float(np.median(subset[:, 0])),
                median_cpu_ratio=float(np.median(subset[:, 1])),
                cpu_faster=int(np.sum(subset[:, 1] > 1.0)),
            )
    return dict(arms=by_arm, matched=matched)


def run():
    cpus = sorted(os.sched_getaffinity(0))
    os.sched_setaffinity(0, {cpus[-1]})
    load = list(os.getloadavg())
    model = next(
        line.split(":", 1)[1].strip()
        for line in Path("/proc/cpuinfo").read_text().splitlines()
        if line.startswith("model name")
    )
    root = ev.ROOT
    digest = sha(root / "matrix.json")
    matrix = ev.read(root / "matrix.json")
    plan = matrix["protocol"]
    for k, h in plan["sources"].items():
        check(Path(k), h)
    cases = [c for c in plan["cases"] if c["group"] == "primary"]
    require(
        len(cases) == 5 and all(not c["timed"] and not c["dynamic"] for c in cases),
        "Need 5 primary cases",
    )
    output = []
    with tempfile.TemporaryDirectory(prefix="accord-time-") as folder:
        wk = Path(folder)
        native = build(wk, plan)
        os.environ["ACCORD_SEARCH_LOG"] = str(wk / "measure")
        assets = {
            "meta.txt": (
                ev.pv.old.OLD / "relay_s1/meta.txt",
                ev.pv.old.relay.prior.CONTROL_SHA,
            ),
            "relay_s1.onnx": (
                Path("runs/g1_relay/models/relay_s1/perceptive.onnx"),
                plan["models"]["relay_s1"],
            ),
        }
        for c in cases:
            scene = c["course"]
            assets[scene + ".mjb"] = (
                root / (scene + ".mjb"),
                matrix["scenes"][scene]["sha256"],
            )
        for file, digest_file in assets.values():
            check(file, digest_file)
        log = wk / "measure"

        def one(c, mode, repeat):
            arm = "accord" if mode == "cached" else mode
            actor = arm + "_s1"
            with tempfile.TemporaryDirectory(dir=wk) as sub:
                temp = Path(sub)
                (temp / actor).mkdir()
                for key, (file, _) in assets.items():
                    (temp / key).symlink_to(file.resolve())
                if log.exists():
                    log.unlink()
                runner = wk / ("cached" if mode == "cached" else "original")
                r = ev.sim.execute(runner, temp, actor, c, None, matrix["scenes"])
                events = parse(log, temp / r["diag"], mode)
                return dict(
                    case=c["case"],
                    actor=actor,
                    mode=mode,
                    repeat=repeat,
                    sha256=identity(r),
                    events=events,
                )

        for mode in MODES:
            one(cases[0], mode, -1)
        print("Warm-up complete", flush=True)
        for repeat in range(REPEATS):
            for j, c in enumerate(cases):
                for k in range(3):
                    output.append(one(c, MODES[(k + j + repeat) % 3], repeat))
            print("Repetition", repeat, len(output), flush=True)
    for _ in range(90):
        doc = ev.read(root / "summary.json")
        if {"release_s1", "accord_s1"} <= set(doc["actors"]):
            break
        time.sleep(3)
    check(root / "matrix.json", digest)
    require(doc["matrix_sha256"] == digest, "Changed campaign")
    ref = {(r["case"], r["actor"]): r for r in doc["episodes"]}
    for row in output:
        r = ref[row["case"], row["actor"]]
        require(
            row["sha256"] == identity(r),
            "Output changed relative to the frozen main campaign",
        )
    stats = summarize(output)
    print(stats, flush=True)
    write_json(
        OUT,
        dict(
            matrix_sha256=digest,
            source_sha256=sha(Path(__file__)),
            probe_sha256=sha(PROBE),
            compiler=subprocess.check_output(
                ["g++", "-dumpfullversion"], text=True
            ).strip(),
            hardware=dict(
                cpu=model,
                available_cores=len(cpus),
                pinned_cpu=cpus[-1],
                loadavg_before=load,
                loadavg_after=list(os.getloadavg()),
            ),
            cases=[c["case"] for c in cases],
            repeats=REPEATS,
            warmups=3,
            hashes_verified=len(output) * len(ev.HASHES),
            build=native,
            rows=output,
            **stats,
            scope="WSL tr.search section only, not end-to-end. Wall time and thread CPU time on one pinned logical CPU under background load. Repeated runs of identical scenes. Candidate counts and solve requests unchanged. No hardware claim.",
            memo="Four local slots, two per scenario. Exact path, rise, mix, knee, bus and endpoint flags. Only Installed reused, never the support or capsule evaluations.",
        ),
    )


if __name__ == "__main__":
    run()
