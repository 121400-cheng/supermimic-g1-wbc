"""Paired G1 Rebound closed loops, synchronous and recorded-service virtual scheduling."""

from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
from pathlib import Path
import shutil
import subprocess
import tempfile


from tools import eval_relay as relay
from tools.servo_stress import check_servo, require
from tools.step_data import check, sha
from tools.train_step import write_json

ROOT = Path("runs/g1_rebound/eval")
REVIEW = Path("review/g1-rebound")
BUILD = Path("/tmp/g1_rebound_sil")
OLD = relay.ROOT / "eval"
OLD_SHA = "938bcb872a66b736d13a3cdd5d5d5561e140c59effaa8c72d55c2b2a9fe7ff79"
RAW_SHA = "997fa7c898f714dca99835e672ed5f4b152a621a291b11c84ef598e90880e2fb"
ROUTES = ((199, 41, 82), (221, -104, 80), (238, 122, 79), (257, -53, 83), (278, 94, 81))
REGRESS = ("gap207_offset-67_v81_combined", "gap228_offset135_v78_combined", "gap273_offset-19_v82_combined")
ARMS = ("relay", "unload", "balance", "rebound", "timed_relay", "timed", "stress_relay", "stress")
CLOCK = {"timed": "shared_cpu", "stress": "host"}
NAMES = tuple(a + "_" + s for a in ARMS for s in relay.SEEDS)
FILES = dict(csv=".csv", servo_file=".servo.json", diag=".diag.csv", pose=".pose.bin")
HASHES = dict(csv="csv_sha256", servo_file="servo_sha256", diag="diag_sha256", pose="pose_sha256")
SCREEN = dict(
    primary_net_required=1,
    min_other_pass_net=0,
    min_clean_net=0,
    max_fall_net=0,
    max_stop=0,
    max_cutoff_clip_net_ms=0,
    non_gap_identical=True,
    max_bias_rad=0.065001,
    contact_precision_min=0.7,
    contact_recall_min=0.65,
    promote=False,
)


def matrix():
    source = relay.matrix()
    prior = relay.prior
    history = (
        source
        + prior.matrix()
        + prior.lead.matrix()
        + prior.fusion.matrix()
        + prior.step.matrix()
        + prior.stride.matrix()
    )
    cases = [dict(c, split="regression", timing_case=c["case"]) for c in source if c["case"] in REGRESS]
    bank = [r for r in source if r["split"] == "holdout"]
    for i, (w, x, speed) in enumerate((*ROUTES, (6, 99, 59), (0, 0, 73))):
        if i < 5:
            course, details = f"gap{w}_offset{x}", dict(width_mm=w, offset_mm=x)
        elif w:
            course, details = f"h{w}_x{x}_w32", dict(height_cm=w, approach_cm=x, tread_cm=32)
        else:
            course, details = "flat_rebound", {}
        seed = 107601 + i
        require(all(r["course"] != course and r["seed"] != seed for r in history), "Repeated route")
        for template in bank[i * 3 : i * 3 + 3]:
            flags = template["flags"].copy()
            flags[flags.index("--seed") + 1] = str(seed)
            profile = "noise" if template.get("stress") else template["profile"]
            cases.append(
                dict(
                    template,
                    **details,
                    course=course,
                    case=f"{course}_v{speed}_{profile}",
                    flags=flags,
                    seed=seed,
                    speed_cm_s=speed,
                    timing_case=template["case"],
                )
            )
    require(len({r["case"] for r in cases}) == len(cases) == 24, "Missing case")
    return cases


def clock_for(arm):
    return CLOCK.get(arm.split("_")[0])


def response(arm):
    if clock_for(arm):
        return "relay" if arm.endswith("_relay") else "rebound"
    return arm


def timings():
    raw = relay.REVIEW / "timing.csv"
    check(raw, RAW_SHA)
    groups = defaultdict(list)
    with raw.open(encoding="ascii", newline="") as f:
        for line in csv.DictReader(f):
            group = groups[line["mode"], line["seed"], line["case"]]
            require(int(line["tick"]) == 400 + len(group) * 10, "Unexpected timing slot")
            group.append((int(line["relay_ns"]), int(line["lead_ns"])))
    require(len(groups) == 84 and all(0 < len(v) <= 64 for v in groups.values()), "Missing timings")
    return dict(groups)


def schedule(groups, arm, seed, case):
    # Repeat a real contiguous interval. Align its first timestamp to policy slot 40.
    group = groups[clock_for(arm), seed, case["timing_case"]]
    return [group[(slot - 40) % len(group)] for slot in range(round(case["duration_s"] * 50))]


def freeze(root, build):
    import mujoco
    import onnxruntime as ort

    check(OLD / "summary.json", OLD_SHA)
    old = relay.read(OLD / "summary.json")
    check(OLD / "matrix.json", old["matrix_sha256"])
    previous = relay.read(OLD / "matrix.json")
    require(previous["protocol"]["cases"] == relay.matrix(), "Relay schedule drift")
    cases = matrix()
    sources = [
        Path("tools/eval_rebound.py"),
        Path("tools/relay_rt/relay_scheduler.hpp"),
        *[Path("tools/rebound_rt") / (k + ".hpp") for k in ("loop", "contact", "contact_weights", "recovery")],
        Path("cpp_deploy/CMakeLists.txt"),
        Path("cpp_deploy/src/main_cpp_sim.cpp"),
        Path("cpp_deploy/src/mujoco_backend.cpp"),
        Path("cpp_deploy/src/g1_realtime_controller.cpp"),
        *sorted(Path("cpp_deploy/include").glob("*.hpp")),
        Path("cpp_deploy/include/ort_c_api_min.h"),
        Path("tools/eval_ascent.py"),
        Path("tools/eval_stride.py"),
        Path("cpp_deploy/run_sil.py"),
        Path("cpp_deploy/gap_diagnostics.py"),
        Path("tools/stairs.py"),
    ]
    check(build / "libg1_controller.so", previous["protocol"]["native"]["libg1_controller.so"])
    protocol = dict(
        cases=cases,
        arms=list(ARMS),
        seeds=list(relay.SEEDS),
        screen=SCREEN,
        sources={k.as_posix(): sha(k) for k in sources},
        relay_summary=OLD_SHA,
        mujoco=mujoco.__version__,
        ort=ort.__version__,
        timing_sha256=RAW_SHA,
        clock=CLOCK,
        native={k: sha(build / k) for k in ("libg1_controller.so", "g1_rebound_sim")},
        timing="Cyclic 40..103 or earlier termination, aligned to slot 40, same seed and profile. "
        "Use original sensor age plus service against 20 ms, no clipping of late durations. "
        "ONNX timings from Relay do not include the new observer or transport.",
    )
    require(
        protocol["mujoco"] == previous["protocol"]["mujoco"] and protocol["ort"] == previous["protocol"]["ort"],
        "Runtime version mismatch",
    )
    root.mkdir(parents=True, exist_ok=True)
    path = root / "matrix.json"
    doc = relay.read(path) if path.exists() else None
    require(doc is None or doc["protocol"] == protocol, "Study already frozen with different sources")
    scenes = {}
    for key, case in {r["course"]: r for r in cases}.items():
        scene = root / (key + ".mjb")
        if doc:
            info = doc["scenes"][key]
        elif case["split"] == "regression":
            info = previous["scenes"][key]
            shutil.copyfile(OLD / scene.name, scene)
        else:
            gaps = relay.prior.step.new_scene(scene, case)
            info = dict(gaps_m=[list(g) for g in gaps], sha256=sha(scene))
        relay.prior.stride.old.validate_geometry(case, info["gaps_m"])
        check(scene, info["sha256"])
        scenes[key] = info
    if not doc:
        write_json(path, dict(protocol=protocol, scenes=scenes))
    return old, cases, scenes


def execute(build, cache, models, actor, c, folder, groups, scenes):
    arm, seed = actor.rsplit("_", 1)
    files = {k: folder / (c["case"] + ext) for k, ext in FILES.items()}
    args = [
        build / "g1_rebound_sim",
        cache / (c["course"] + ".mjb"),
        models["relay_" + seed],
        cache / "meta.txt",
        str(c["duration_s"]),
        str(c["speed_cm_s"] / 100),
        "0",
        "0",
        "0.73",
        files["csv"],
        *c["flags"],
        "--response",
        response(arm),
        "--diagnostics",
        files["diag"],
        "--pose-log",
        files["pose"],
        "--servo-report",
        files["servo_file"],
    ]
    delay = folder / (c["case"] + ".ns")
    if clock_for(arm):
        delay.write_text("".join(f"{x} {y}\n" for x, y in schedule(groups, arm, seed, c)), encoding="ascii")
        args.extend(["--durations", delay, "--fallback", models["lead_" + seed]])
    proc = subprocess.run(args, capture_output=True, text=True, timeout=120)
    if proc.returncode:
        raise RuntimeError(f"{actor}/{c['case']}: {proc.stderr}")
    if delay.exists():
        delay.unlink()
    log = files["csv"]
    info = relay.prior.stride.old.score(log, c, scenes[c["course"]]["gaps_m"])
    size = files["pose"].stat().st_size
    ticks = size // (37 * 8) - 1
    require(
        size == (ticks + 1) * 37 * 8
        and 0 < ticks <= round(c["duration_s"] * 500)
        and info.get("ticks", ticks) == ticks,
        "Bad pose length",
    )
    servo = relay.read(files["servo_file"])
    check_servo(servo, "baseline" if c["profile"] == "clean" else "combined", ticks, info["stop"])
    row = relay.prior.stride.command_score(dict(c, **info, actor=actor, cpp=proc.stdout.strip()))
    row["ticks"] = ticks
    for key, f in files.items():
        row[key] = actor + "/" + f.name
        row[HASHES[key]] = sha(f)
    return row


def run(root, build, jobs, verify, arms):
    old, cases, scenes = freeze(root, build)
    prior = {(r["actor"], r["case"]): r for r in old["episodes"] if r["case"] in REGRESS}
    groups, digest = timings(), sha(root / "matrix.json")
    out = root / "summary.json"
    doc = relay.read(out) if out.exists() else dict(matrix_sha256=digest, complete=False, episodes=[], actors=[])
    require(doc["matrix_sha256"] == digest and (not verify or doc["complete"]), "Incomplete or mixed study")
    saved = sha(out) if verify else None
    with tempfile.TemporaryDirectory(prefix="rebound-") as tmp, ThreadPoolExecutor(max_workers=jobs) as pool:
        cache = Path(tmp)
        models = {}
        for name in ("relay_s1", "relay_s2", "lead_s1", "lead_s2"):
            actor = Path("runs/g1_" + name.split("_")[0]) / "models" / name / "perceptive.onnx"
            models[name] = cache / (name + ".onnx")
            shutil.copyfile(actor, models[name])
            check(models[name], old["models"][name]["sha256"])
        shutil.copyfile(OLD / "relay_s1/meta.txt", cache / "meta.txt")
        check(cache / "meta.txt", relay.prior.CONTROL_SHA)
        for k, info in scenes.items():
            path = cache / (k + ".mjb")
            shutil.copyfile(root / path.name, path)
            check(path, info["sha256"])
        for name in NAMES:
            if not verify and name.rsplit("_", 1)[0] not in arms:
                continue
            previous = [r for r in doc["episodes"] if r["actor"] == name]
            if previous:
                require([r["case"] for r in previous] == [c["case"] for c in cases], "Missing trial")
                for row in previous:
                    for key, field in HASHES.items():
                        check(root / row[key], row[field])
                if not verify:
                    continue
            folder = cache / name
            folder.mkdir()

            def trial(c):
                row = execute(build, cache, models, name, c, folder, groups, scenes)
                ref = prior.get((name, c["case"]))
                if ref:
                    require(
                        all(row[k] == ref[k] for k in ("csv_sha256", "servo_sha256", "passed", "fall", "clean_pass")),
                        "Relay regression changed",
                    )
                return row

            rows = list(pool.map(trial, cases))
            if verify:
                require(rows == previous, "Failed independent reproduction " + name)
            else:
                require(not (root / name).exists(), "Unexpected previous outputs")
                with tempfile.TemporaryDirectory(dir=root) as stage:
                    built = Path(stage) / name
                    # Only bytes belong to the result. DrvFS cannot preserve POSIX owner/time metadata.
                    built.mkdir()
                    for path in folder.iterdir():
                        shutil.copyfile(path, built / path.name)
                    built.rename(root / name)
                doc["actors"].append(name)
                doc["episodes"].extend(rows)
                doc["complete"] = set(doc["actors"]) == set(NAMES)
                write_json(out, doc)
            print(name, len(rows), "verified" if verify else "saved", flush=True)
        check(root / "matrix.json", digest)
        if verify:
            check(out, saved)
            require(
                len(doc["episodes"]) == len(NAMES) * len(cases) and set(doc["actors"]) == set(NAMES),
                "Wrong final panel",
            )
            write_json(
                root.parent / "audit.json",
                dict(
                    matrix_sha256=digest,
                    summary_sha256=saved,
                    native_regenerated=True,
                    episodes=len(doc["episodes"]),
                    ticks=sum(r["ticks"] for r in doc["episodes"]),
                    regression_matches=len([r for r in prior if r[0].startswith("relay_")]),
                ),
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--build-dir", type=Path, default=BUILD)
    p.add_argument("--jobs", type=int, choices=range(1, 9), default=6)
    p.add_argument("--verify", action="store_true")
    p.add_argument("--arms", nargs="+", choices=ARMS, default=ARMS)
    args = p.parse_args()
    run(args.root, args.build_dir, args.jobs, args.verify, args.arms)
