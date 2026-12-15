"""Run matched Pivot SIL with an immutable matrix, then rerun from scratch to verify."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import shutil
import subprocess
import tempfile

from tools import eval_rebound as old
from tools.servo_stress import check_servo, require
from tools.step_data import check, sha
from tools.train_step import write_json

ROOT = Path("runs/g1_pivot/eval")
REVIEW = Path("review/g1-pivot")
BUILD = Path("/tmp/g1_pivot_sil")
HISTORY = "742f33fb34c2e0e7aff45ba774704e343268517f811185302bb81fcce4ab120f"
ARMS = ("relay", "impedance", "preview", "pivot", "coarse", "timed_relay", "timed")
SEEDS = ("s1", "s2")
BACK = (
    "gap199_offset41_v82_combined",
    "gap238_offset122_v79_combined",
    "gap257_offset-53_v83_noise",
    "gap278_offset94_v81_combined",
)
ROUTES = (
    (203, -36, 81),
    (224, 116, 80),
    (239, -94, 79),
    (255, 67, 83),
    (276, -128, 82),
)
SCREEN = dict(
    min_new_gain=1,
    min_other_gain=0,
    min_clean_gain=0,
    max_fall_gain=0,
    max_extra_clip300_ms=0,
    max_stops=0,
    min_event_precision=0.7,
    min_event_recall=0.65,
    max_gain_cut=0.180001,
    max_bias_rad=0.009001,
    nongap_equal=True,
    promote=False,
)


def read(path):
    return json.loads(path.read_bytes())


def matrix():
    prior = old.matrix()
    bank = [c for c in prior if c["split"] == "holdout"]
    rows = [
        dict(c, group="regression", split="regression")
        for c in prior
        if c["case"] in BACK
    ]
    history = prior + old.relay.matrix()
    prev = old.relay.prior
    for family in (prev, prev.lead, prev.fusion, prev.step, prev.stride):
        history.extend(family.matrix())
    for i, (width, offset, speed) in enumerate((*ROUTES, (6, 104, 59), (0, 0, 74))):
        seed = 130701 + i
        if i < 5:
            name = f"gap{width}_offset{offset}"
            geometry = dict(width_mm=width, offset_mm=offset)
        elif width:
            name = f"h{width}_x{offset}_w32"
            geometry = dict(height_cm=width, approach_cm=offset, tread_cm=32)
        else:
            name, geometry = "flat_pivot", {}
        require(
            not any(x["course"] == name or x["seed"] == seed for x in history),
            "Repeated route " + name,
        )
        for c in bank[i * 3 : i * 3 + 3]:
            flags = c["flags"].copy()
            flags[flags.index("--seed") + 1] = str(seed)
            profile = "noise" if c.get("stress") else c["profile"]
            group = ("noise" if c.get("stress") else "primary") if i < 5 else "nongap"
            rows.append(
                dict(
                    c,
                    **geometry,
                    course=name,
                    group=group,
                    case=f"{name}_v{speed}_{profile}",
                    seed=seed,
                    speed_cm_s=speed,
                    flags=flags,
                )
            )
    require(len(rows) == len({c["case"] for c in rows}) == 25, "Unbalanced cases")
    return rows


def freeze(root, build):
    import mujoco
    import onnxruntime as ort

    check(old.ROOT / "summary.json", HISTORY)
    before = read(old.ROOT / "summary.json")
    check(old.ROOT / "matrix.json", before["matrix_sha256"])
    base = read(old.ROOT / "matrix.json")
    protocol = base["protocol"]
    check(build / "base/libg1_controller.so", protocol["native"]["libg1_controller.so"])
    require(
        (mujoco.__version__, ort.__version__) == (protocol["mujoco"], protocol["ort"]),
        "Wrong runtime",
    )
    sources = protocol["sources"].copy()
    for file, digest in sources.items():
        check(Path(file), digest)
    rt = Path("tools/pivot_rt")
    for file in (
        Path(__file__).relative_to(Path.cwd()),
        *sorted(rt.glob("*.hpp")),
        rt / "CMakeLists.txt",
        rt / "build.sh",
        Path("tools/eval_step.py"),
        Path("mujoco_deploy_utils.py"),
    ):
        sources[file.as_posix()] = sha(file)
    check(old.OLD / "summary.json", old.OLD_SHA)
    models = read(old.OLD / "summary.json")["models"]
    cases = matrix()
    plan = dict(
        cases=cases,
        arms=list(ARMS),
        seeds=list(SEEDS),
        screen=SCREEN,
        sources=sources,
        rebound_sha256=HISTORY,
        relay_sha256=old.OLD_SHA,
        timing_sha256=old.RAW_SHA,
        models={
            r + "_" + s: models[r + "_" + s]["sha256"]
            for r in ("relay", "lead")
            for s in SEEDS
        },
        native={
            "g1_pivot_sim": sha(build / "g1_pivot_sim"),
            "libg1_controller.so": sha(build / "base/libg1_controller.so"),
        },
        mujoco=mujoco.__version__,
        ort=ort.__version__,
        design="Timed arms replay the identical shared_cpu profile. Coarse checks the same binary "
        "observer every 20 ms, all other arms every 2 ms. Relay logs shadow events only.",
    )
    path = root / "matrix.json"
    if path.exists():
        doc = read(path)
        require(doc["protocol"] == plan, "Changed experiment inputs")
    else:
        root.mkdir(parents=True, exist_ok=True)
        scenes = {}
        for name, case in {c["course"]: c for c in cases}.items():
            scene = root / (name + ".mjb")
            if case["group"] == "regression":
                scenes[name] = base["scenes"][name]
                shutil.copyfile(old.ROOT / scene.name, scene)
            else:
                gaps = old.relay.prior.step.new_scene(scene, case)
                scenes[name] = dict(gaps_m=[list(x) for x in gaps], sha256=sha(scene))
        doc = dict(protocol=plan, scenes=scenes)
        write_json(path, doc)
    for c in cases:
        scene = doc["scenes"][c["course"]]
        check(root / (c["course"] + ".mjb"), scene["sha256"])
        old.relay.prior.stride.old.validate_geometry(c, scene["gaps_m"])
    return doc, before


def execute(build, temp, actor, case, timings, scenes):
    arm, seed = actor.rsplit("_", 1)
    folder = temp / actor
    files = {k: folder / (case["case"] + ext) for k, ext in old.FILES.items()}
    mode = {"timed": "pivot", "timed_relay": "relay"}.get(arm, arm)
    args = [
        build / "g1_pivot_sim",
        temp / (case["course"] + ".mjb"),
        temp / ("relay_" + seed + ".onnx"),
        temp / "meta.txt",
        str(case["duration_s"]),
        str(case["speed_cm_s"] / 100),
        "0",
        "0",
        "0.73",
        files["csv"],
        *case["flags"],
        "--response",
        mode,
        "--diagnostics",
        files["diag"],
        "--pose-log",
        files["pose"],
        "--servo-report",
        files["servo_file"],
    ]
    if arm.startswith("timed"):
        path = temp / (actor + "_" + case["case"] + ".ns")
        schedule = old.schedule(timings, arm, seed, case)
        path.write_text("".join(f"{a} {b}\n" for a, b in schedule), encoding="ascii")
        args += ["--durations", path, "--fallback", temp / ("lead_" + seed + ".onnx")]
    result = subprocess.run(args, text=True, capture_output=True, timeout=120)
    if result.returncode:
        raise RuntimeError(f"{actor} {case['case']} {result.stderr}")
    stride = old.relay.prior.stride
    gaps = scenes[case["course"]]["gaps_m"]
    info = stride.old.score(files["csv"], case, gaps)
    row = stride.command_score(dict(case, **info, actor=actor))
    size = files["pose"].stat().st_size
    ticks = size // (37 * 8) - 1
    require(
        size == (ticks + 1) * 37 * 8
        and 0 < ticks <= round(case["duration_s"] * 500)
        and row.get("ticks", ticks) == ticks,
        "Invalid trajectory",
    )
    row["ticks"] = ticks
    check_servo(
        read(files["servo_file"]),
        "baseline" if case["profile"] == "clean" else "combined",
        ticks,
        row["stop"],
    )
    for k, field in old.HASHES.items():
        row[k] = actor + "/" + files[k].name
        row[field] = sha(files[k])
    return row


def run(root, build, jobs, verify):
    spec, before = freeze(root, build)
    plan = spec["protocol"]
    cases = plan["cases"]
    prior = {(r["actor"], r["case"]): r for r in before["episodes"]}
    digest = sha(root / "matrix.json")
    timings = old.timings()
    path = root / "summary.json"
    doc = (
        read(path)
        if path.exists()
        else dict(matrix_sha256=digest, actors=[], episodes=[], complete=False)
    )
    actors = [a + "_" + s for a in ARMS for s in SEEDS]
    require(
        doc["matrix_sha256"] == digest
        and doc["actors"] == actors[: len(doc["actors"])]
        and (not verify or doc["complete"]),
        "Wrong audit state",
    )
    saved = sha(path) if verify else None
    matches = 0
    with (
        tempfile.TemporaryDirectory(prefix="g1-pivot-") as tmp,
        ThreadPoolExecutor(jobs) as pool,
    ):
        temp = Path(tmp)
        for name, h in plan["models"].items():
            target = temp / (name + ".onnx")
            shutil.copyfile(
                Path("runs/g1_" + name.split("_")[0])
                / "models"
                / name
                / "perceptive.onnx",
                target,
            )
            check(target, h)
        shutil.copyfile(old.OLD / "relay_s1/meta.txt", temp / "meta.txt")
        check(temp / "meta.txt", old.relay.prior.CONTROL_SHA)
        for name, scene in spec["scenes"].items():
            target = temp / (name + ".mjb")
            shutil.copyfile(root / target.name, target)
            check(target, scene["sha256"])
        for actor in actors:
            previous = [r for r in doc["episodes"] if r["actor"] == actor]
            if actor in doc["actors"]:
                require(
                    [r["case"] for r in previous] == [c["case"] for c in cases],
                    "Missing pair",
                )
                for r in previous:
                    for k, field in old.HASHES.items():
                        check(root / r[k], r[field])
                if not verify:
                    continue
            (temp / actor).mkdir()
            rows = list(
                pool.map(
                    lambda c: execute(build, temp, actor, c, timings, spec["scenes"]),
                    cases,
                )
            )
            if actor.rsplit("_", 1)[0] in ("relay", "timed_relay"):
                for row in rows:
                    if row["group"] == "regression":
                        ref = prior[actor, row["case"]]
                        require(
                            all(
                                ref[k] == row[k]
                                for k in ("csv_sha256", "pose_sha256", "servo_sha256")
                            ),
                            "Baseline parity failure",
                        )
                        matches += 1
            if verify:
                require(rows == previous, "Native repeat mismatch " + actor)
            else:
                dest = root / actor
                dest.mkdir()
                for f in (temp / actor).iterdir():
                    shutil.copyfile(f, dest / f.name)
                for row in rows:
                    for k, field in old.HASHES.items():
                        check(root / row[k], row[field])
                doc["episodes"].extend(rows)
                doc["actors"].append(actor)
                doc["complete"] = doc["actors"] == actors
                write_json(path, doc)
            print(actor, "verified" if verify else "saved", len(rows), flush=True)
    check(root / "matrix.json", digest)
    if verify:
        check(path, saved)
        require(matches == 16 and len(doc["episodes"]) == 350, "Wrong audit coverage")
        write_json(
            root.parent / "audit.json",
            dict(
                summary_sha256=saved,
                matrix_sha256=digest,
                episodes=len(doc["episodes"]),
                ticks=sum(r["ticks"] for r in doc["episodes"]),
                historical_matches=matches,
                native_regenerated=True,
            ),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--build-dir", type=Path, default=BUILD)
    p.add_argument("--jobs", type=int, choices=range(1, 9), default=6)
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    run(args.root, args.build_dir, args.jobs, args.verify)
