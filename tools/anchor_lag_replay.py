"""Replay frozen Reach Track trajectories and transport perturbations in temporary copies."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import os
import shutil
import subprocess

from tools import eval_reach as ev
from tools.step_data import check, sha
from tools.servo_stress import require
from tools.train_step import write_json

HISTORY = "0a6f236adcf03d79554abc6d77da266f01a982a13c2c8daf72354f8955aae295"
CAPTURE = "c27e4a30fd8dbd654165684cdae702b154ffa274f295d90e135422b8b11a3a92"
EXTRA = {"queue_jitter": (12, 4), "queue_late": (12, 0), "queue_slow": (16, 0)}


def hook():
    source = Path("tools/reach_rt/CMakeLists.txt").read_text()
    old = Path("tools/foresight_rt/capture.cmake").read_text()
    # Repeat the earlier capture using the same sender-side signals. Retain
    # the old diagnostic stream byte for byte to detect any unintended change.
    start = '  "e = reflex_.step"'
    end = '  "phase,strength,lateral,prediction"'
    require(
        old.count(start) == 1 and old.count(end) == source.count(end) == 1,
        "Capture hook",
    )
    block = old[old.index(start) : old.index(end)].replace(
        "!fault_ && out.policy_seq", "!fault_ && out.policy_seq && !out.estop_active"
    )
    name = '"reach::Effect e;"'
    require(source.count(name) == 1, "Target hook")
    return source.replace(name, '"reach::Effect e; auto target=out.q_des;"').replace(
        end, block + end
    )


def build(temp):
    for x in (
        "cpp_deploy",
        "tools/pivot_rt",
        "tools/tide_rt",
        "tools/arc_rt",
        "tools/span_future",
        "tools/span_rt",
        "tools/tide_pose",
        "tools/cadence_rt",
        "tools/foresight_rt",
        "tools/rebound_rt",
        "tools/relay_rt",
    ):
        (temp / x).parent.mkdir(parents=True, exist_ok=True)
        (temp / x).symlink_to(Path(x).resolve(), target_is_directory=True)
    src = Path("tools/reach_rt")
    rt = temp / src
    shutil.copytree(src, rt)
    (rt / "CMakeLists.txt").write_text(hook())
    folder = temp / "build"
    subprocess.run(
        ["bash", rt / "build.sh", folder],
        check=True,
        env=dict(os.environ, CMAKE_BUILD_PARALLEL_LEVEL="2"),
    )
    (folder / "g1_span_sim").symlink_to(folder / "g1_reach_sim")
    return folder


def cases(plan):
    result = []
    for c in plan["cases"]:
        if c["group"] in ("regression", "nongap"):
            continue
        result.append((c["group"], c))
        if c["group"] != "both":
            continue
        require(c["dynamic"] and c["timed"] and c["budget_ms"] == 8, "Unexpected queue")
        for label, (transport, jitter) in EXTRA.items():
            flags = c["flags"].copy()
            flags[flags.index("--actuator-ms") + 1] = str(transport)
            flags[flags.index("--jitter-ms") + 1] = str(jitter)
            result.append((label, dict(c, flags=flags)))
    require(len(result) == 45, "Wrong trial count")
    return result


def collect(temp):
    root = ev.ROOT
    check(root / "summary.json", HISTORY)
    doc = ev.read(root / "summary.json")
    check(root / "matrix.json", doc["matrix_sha256"])
    spec = ev.read(root / "matrix.json")
    plan = spec["protocol"]
    for k, v in plan["sources"].items():
        check(Path(k), v)
    require(doc["complete"], "Incomplete historical matrix")
    reference = {(r["actor"], r["case"]): r for r in doc["episodes"]}
    folder = build(temp)
    check(folder / "base/libg1_controller.so", plan["native"]["libg1_controller.so"])
    for name, h in plan["models"].items():
        dst = temp / (name + ".onnx")
        shutil.copyfile(
            Path("runs/g1_" + name.split("_")[0]) / "models" / name / "perceptive.onnx",
            dst,
        )
        check(dst, h)
    shutil.copyfile(ev.pv.old.OLD / "relay_s1/meta.txt", temp / "meta.txt")
    check(temp / "meta.txt", ev.pv.old.relay.prior.CONTROL_SHA)
    for name, s in spec["scenes"].items():
        dst = temp / (name + ".mjb")
        shutil.copyfile(root / dst.name, dst)
        check(dst, s["sha256"])
    timings = ev.pv.old.timings()
    pipeline = ev.prior_stage.prior_stage
    tasks = []
    for label, c in cases(plan):
        for seed in ev.SEEDS:
            actor = "track_" + seed
            target = temp / label
            if not target.exists():
                target.mkdir()
                for item in (
                    *temp.glob("*.mjb"),
                    *temp.glob("*.onnx"),
                    temp / "meta.txt",
                ):
                    (target / item.name).symlink_to(item)
            (target / actor).mkdir(exist_ok=True)
            tasks.append((target, actor, c))

    def process(task):
        target, actor, c = task
        row = pipeline.execute(folder, target, actor, c, timings, spec["scenes"])
        original = target.name not in EXTRA
        if original:
            match = reference[actor, c["case"]]
            for k, d in ev.HASHES.items():
                require(row[d] == match[d], "Replay mismatch " + row["case"] + " " + k)
        f = target / (row["diag"] + ".f32")
        require(f.stat().st_size == 116 * 4 * row["ticks"], "Incomplete features")
        return dict(row, link=target.name, original=original, features_sha256=sha(f))

    with ThreadPoolExecutor(2) as pool:
        rows = []
        for row in pool.map(process, tasks):
            rows.append(row)
            if len(rows) % 10 == 0:
                print("Anchor replay", len(rows), flush=True)
    require(sum(r["original"] for r in rows) == 60, "Incomplete coverage")
    write_json(
        temp / "replay.json",
        dict(
            episodes=rows,
            summary_sha256=HISTORY,
            matrix_sha256=doc["matrix_sha256"],
            hook_sha256=sha(temp / "tools/reach_rt/CMakeLists.txt"),
        ),
    )
