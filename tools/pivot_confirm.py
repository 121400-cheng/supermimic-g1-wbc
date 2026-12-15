"""Post-hoc two-sample trigger study. Build an isolated variant without changing the audited controller."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import shutil
import subprocess
import tempfile

from tools import eval_pivot as ev
from tools import report_pivot as rp
from tools.pivot_review import records
from tools.servo_stress import require
from tools.step_data import sha, check
from tools.train_step import write_json

ANCHOR = "cc3188088750ec2c2d867e5f1610723c086effe01b4b1a79f8a1d0c5b774e440"
SINGLE = "if (!near || !armed_ || !(p[foot] >= .80f && p[foot] - p[1-foot] > .20f)) return -1;"
DOUBLE = """const int last = previous_;
        previous_ = -1;
        if (!near || !armed_ || !(p[foot] >= .80f && p[foot] - p[1-foot] > .20f)) return -1;
        previous_ = foot;
        if (last != foot) return -1;"""


def variant(source):
    key = "    bool armed_{true};"
    clear = "if (std::max(p[0], p[1]) < .40f) {"
    require(
        all(source.count(k) == 1 for k in (key, clear, SINGLE)), "Wrong gate source"
    )
    return (
        source.replace(key, key + "\n    int previous_{-1};")
        .replace(clear, clear + "\n            previous_ = -1;")
        .replace(SINGLE, DOUBLE)
    )


def run(jobs):
    matrix = ev.read(ev.ROOT / "matrix.json")
    plan = matrix["protocol"]
    check(ev.ROOT / "summary.json", ANCHOR)
    check(ev.ROOT / "matrix.json", ev.read(ev.ROOT / "summary.json")["matrix_sha256"])
    report = ev.read(ev.REVIEW / "summary.json")
    require(report["audit"]["summary_sha256"] == ANCHOR, "Wrong campaign")
    scores = ev.REVIEW / "scores.csv"
    check(scores, report["scores_sha256"])
    before = {(r["actor"], r["case"]): r for r in records(scores.read_bytes())}
    timings = ev.old.timings()
    with (
        tempfile.TemporaryDirectory(prefix="confirm-") as tmp,
        ThreadPoolExecutor(jobs) as pool,
    ):
        root = Path(tmp)
        for name, h in plan["sources"].items():
            check(Path(name), h)
        for d in ("cpp_deploy", "tools/pivot_rt", "tools/relay_rt"):
            shutil.copytree(
                d,
                root / d,
                ignore=shutil.ignore_patterns(
                    "__pycache__", "*.onnx", "*.bin", "build", "*.mjb"
                ),
                ignore_dangling_symlinks=True,
            )
        gate = root / "tools/pivot_rt/reflex.hpp"
        gate.write_text(variant(gate.read_text()))
        build = root / "build"
        subprocess.run(["bash", "tools/pivot_rt/build.sh", build], cwd=root, check=True)
        check(build / "base/libg1_controller.so", plan["native"]["libg1_controller.so"])
        for seed in ev.SEEDS:
            name = "relay_" + seed
            path = root / (name + ".onnx")
            shutil.copyfile(
                Path("runs/g1_relay/models") / name / "perceptive.onnx", path
            )
            check(path, plan["models"][name])
        shutil.copyfile(ev.old.OLD / "relay_s1/meta.txt", root / "meta.txt")
        check(root / "meta.txt", ev.old.relay.prior.CONTROL_SHA)
        for name, scene in matrix["scenes"].items():
            path = root / (name + ".mjb")
            shutil.copyfile(ev.ROOT / path.name, path)
            check(path, scene["sha256"])
        result = []
        for seed in ev.SEEDS:
            actor = "pivot_" + seed

            def trial(c):
                row = ev.execute(build, root, actor, c, timings, matrix["scenes"])
                return rp.measure(root, row)

            def repeat(c):
                return ev.execute(build, root, actor, c, timings, matrix["scenes"])

            (root / actor).mkdir()
            first = list(pool.map(trial, plan["cases"]))
            (root / actor).rename(root / (actor + "_first"))
            (root / actor).mkdir()
            second = list(pool.map(repeat, plan["cases"]))
            for x, y in zip(first, second, strict=True):
                require(
                    x["case"] == y["case"]
                    and all(x[k] == y[k] for k in ev.old.HASHES.values()),
                    "Confirmation variant repeat drift",
                )
            result.extend(first)
            print(actor, len(first), "cases replicated", flush=True)
        stats = {}
        for group in rp.GROUPS:
            rows = [r for r in result if r["group"] == group]
            ref = [before[r["actor"], r["case"]] for r in rows]
            stats[group] = dict(
                single=rp.subset(ref),
                double=rp.subset(rows),
                change=rp.pair(list(zip(rows, ref, strict=True))),
            )
        data = dict(
            source_sha256=sha(Path(__file__)),
            summary_sha256=ANCHOR,
            original_gate_sha256=plan["sources"]["tools/pivot_rt/reflex.hpp"],
            gate_sha256=sha(gate),
            native=sha(build / "g1_pivot_sim"),
            native_runs=2 * len(result),
            stats=stats,
            episodes=result,
            scope="Post-hoc, synchronous Pivot only. Require the same side to qualify at two consecutive 2 ms "
            "gates. Replay each of 50 episodes twice. No gain, policy or profile change. "
            "Cases were inspected before designing this test. No promotion.",
        )
        write_json(ev.REVIEW / "confirm.json", data)
        for k, v in stats.items():
            print(
                k,
                {
                    a: [
                        v[a][m]
                        for m in (
                            "passed",
                            "clean_pass",
                            "fall",
                            "before",
                            "detected",
                            "events",
                            "alarms",
                            "correct",
                        )
                    ]
                    for a in ("single", "double")
                },
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--jobs", type=int, default=6, choices=range(1, 9))
    run(p.parse_args().jobs)
