"""G1 Reach. Freeze fresh matched routes, then compare interventions under identical physics."""

from __future__ import annotations
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import shutil
import tempfile

from tools import eval_tide as prior_stage
from tools.eval_span import HASHES, SEEDS, read, pv
from tools.servo_stress import require
from tools.step_data import check, sha
from tools.train_step import write_json

ROOT = Path("runs/g1_reach/eval")
REVIEW = Path("review/g1-reach")
BUILD = Path("/tmp/g1_reach_sil")
PRIOR = "e2ef8682c58790521d26027901e181c6b3984b78f4774d30f1e9f3316addf6a1"
POSE = "db2fd59847da3443cdbfc8890407e439e33197c0489d6dc7271f9791a54a35dd"
ARMS = ("relay", "tide", "pose", "track", "early", "place", "reach")
ACTORS = [a + "_" + s for a in ARMS for s in SEEDS]
GROUPS = prior_stage.GROUPS
ROUTES = (
    (215, 91, 81),
    (233, -113, 79),
    (249, 79, 82),
    (263, -102, 80),
    (275, 108, 81),
)
BACK = (
    "gap213_offset-101_v82_combined",
    "gap231_offset117_v80_combined_jitter",
    "gap247_offset-64_v81_clean",
    "gap261_offset96_v80_noise",
)
SCREEN = dict(
    min_primary_gain=1,
    min_other_gain=0,
    max_extra_falls=0,
    min_clean_gain=1,
    max_bias_rad=0.055001,
    max_ff_nm=4.00001,
    max_waist_rad=0.016001,
    max_stance_rad=0.030001,
    min_matched=18,
    min_lift_mm=1.0,
    min_clear_gain=1,
    min_early_gain_ms=12.0,
    max_stops=0,
    nongap_equal=True,
    promote=False,
)


def matrix():
    old = prior_stage.matrix()
    rows = [
        dict(r, group="regression", split="regression")
        for r in old
        if r["case"] in BACK
    ]
    history = (
        old
        + prior_stage.prior_stage.matrix()
        + prior_stage.prior_stage.prior_stage.matrix()
    )
    for i, (width, offset, speed) in enumerate((*ROUTES, (6, 119, 56), (0, 0, 74))):
        seed = 161729 + i
        if i < 5:
            course = f"gap{width}_offset{offset}"
            geom = dict(width_mm=width, offset_mm=offset)
        elif width:
            course = f"h{width}_x{offset}_w32"
            geom = dict(approach_cm=offset)
        else:
            course = "flat_reach"
            geom = {}
        require(
            all(r["course"] != course and r["seed"] != seed for r in history),
            "Old route",
        )
        # Preserve the actual historic jitter and queue templates, not new RNG phase.
        size = 6 if i < 5 else 3
        start = 4 + 6 * min(i, 5) + 3 * max(0, i - 5)
        for r in old[start : start + size]:
            flags = r["flags"].copy()
            flags[flags.index("--seed") + 1] = str(seed)
            name = (
                course
                + f"_v{speed}_"
                + r["case"].split("_v" + str(r["speed_cm_s"]) + "_")[1]
            )
            rows.append(
                dict(
                    r,
                    **geom,
                    flags=flags,
                    case=name,
                    course=course,
                    seed=seed,
                    speed_cm_s=speed,
                )
            )
    require(
        len(rows) == len({r["case"] for r in rows}) == 40
        and [sum(r["group"] == g for r in rows) for g in GROUPS] == [5] * 6 + [4, 6],
        "Unbalanced matrix",
    )
    return rows


def prepare(root=ROOT):
    staging = root.parent / "scenes.json"
    cases = matrix()
    if staging.exists():
        cached = read(staging)
        require(cached["cases"] == cases, "Stale route cache")
        return cached["scenes"]
    check(prior_stage.ROOT / "summary.json", PRIOR)
    check(
        prior_stage.ROOT / "matrix.json",
        read(prior_stage.ROOT / "summary.json")["matrix_sha256"],
    )
    base = read(prior_stage.ROOT / "matrix.json")
    root.mkdir(exist_ok=True, parents=True)
    scenes = {}
    for name, c in {c["course"]: c for c in cases}.items():
        dst = root / (name + ".mjb")
        if c["group"] == "regression":
            scenes[name] = base["scenes"][name]
            shutil.copyfile(prior_stage.ROOT / dst.name, dst)
        else:
            gaps = pv.old.relay.prior.step.new_scene(dst, c)
            scenes[name] = dict(gaps_m=[list(x) for x in gaps], sha256=sha(dst))
    write_json(staging, dict(cases=cases, scenes=scenes))
    return scenes


def freeze(root, build):
    import mujoco
    import onnxruntime as ort

    check(prior_stage.ROOT / "summary.json", PRIOR)
    prior = read(prior_stage.ROOT / "summary.json")
    check(prior_stage.ROOT / "matrix.json", prior["matrix_sha256"])
    base = read(prior_stage.ROOT / "matrix.json")
    p = base["protocol"]
    check(build / "base/libg1_controller.so", p["native"]["libg1_controller.so"])
    require(
        (mujoco.__version__, ort.__version__) == (p["mujoco"], p["ort"]),
        "Runtime changed",
    )
    sources = p["sources"].copy()
    for k, v in sources.items():
        check(Path(k), v)
    rt = Path("tools/reach_rt")
    for file in (
        Path(__file__),
        rt / "CMakeLists.txt",
        rt / "build.sh",
        *sorted(rt.glob("*.hpp")),
        *sorted(Path("tools/tide_pose").glob("*.hpp")),
    ):
        sources[
            file.relative_to(Path.cwd()).as_posix()
            if file.is_absolute()
            else file.as_posix()
        ] = sha(file)
    check(prior_stage.prior_stage.prior_stage.REVIEW / "fit.json", p["fit_sha256"])
    check(prior_stage.ROOT.parent / "pose/capture.json", POSE)
    plan = dict(
        cases=matrix(),
        arms=list(ARMS),
        seeds=list(SEEDS),
        screen=SCREEN,
        native={
            "g1_reach_sim": sha(build / "g1_reach_sim"),
            "libg1_controller.so": p["native"]["libg1_controller.so"],
        },
        tide_sha256=PRIOR,
        pose_sha256=POSE,
        fit_sha256=p["fit_sha256"],
        sources=sources,
        mujoco=p["mujoco"],
        ort=p["ort"],
        timing_sha256=p["timing_sha256"],
        models=p["models"],
        design="Relay and Tide baselines. Pose restores the nonlinear joint model. Track scores short-horizon candidates through the actuator. Early advances the alert, Place adds a fore-aft target, Reach adds support leg and waist. Score fixed Relay references and first warning union separately. No promotion.",
    )
    path = root / "matrix.json"
    if path.exists():
        spec = read(path)
        require(spec["protocol"] == plan, "Inputs changed after sealing")
    else:
        root.mkdir(exist_ok=True, parents=True)
        scenes = prepare(root)
        spec = dict(protocol=plan, scenes=scenes)
        write_json(path, spec)
    for c in plan["cases"]:
        scene = spec["scenes"][c["course"]]
        check(root / (c["course"] + ".mjb"), scene["sha256"])
        pv.old.relay.prior.stride.old.validate_geometry(c, scene["gaps_m"])
    return spec, prior


def run(root, build, jobs, verify):
    spec, prior = freeze(root, build)
    plan = spec["protocol"]
    cases = plan["cases"]
    ref = {(r["actor"], r["case"]): r for r in prior["episodes"]}
    joint = read(prior_stage.ROOT.parent / "pose/capture.json")
    for r in joint["episodes"]:
        ref[("pose_" + r["actor"][-2:], r["case"])] = r
    digest = sha(root / "matrix.json")
    timings = pv.old.timings()
    path = root / "summary.json"
    doc = (
        read(path)
        if path.exists()
        else dict(actors=[], episodes=[], complete=False, matrix_sha256=digest)
    )
    require(
        doc["matrix_sha256"] == digest
        and doc["actors"] == ACTORS[: len(doc["actors"])]
        and len(doc["episodes"]) == len(doc["actors"]) * len(cases)
        and (not verify or doc["complete"]),
        "Mixed or incomplete study",
    )
    saved = sha(path) if verify else None
    matches = 0
    with (
        tempfile.TemporaryDirectory(prefix="reach-") as tmp,
        ThreadPoolExecutor(jobs) as pool,
    ):
        temp = Path(tmp)
        # Keep the verified argument builder and plant checks unchanged.
        (temp / "g1_span_sim").symlink_to((build / "g1_reach_sim").resolve())
        for name, digest_model in plan["models"].items():
            target = temp / (name + ".onnx")
            shutil.copyfile(
                Path("runs/g1_" + name.split("_")[0])
                / "models"
                / name
                / "perceptive.onnx",
                target,
            )
            check(target, digest_model)
        shutil.copyfile(pv.old.OLD / "relay_s1/meta.txt", temp / "meta.txt")
        check(temp / "meta.txt", pv.old.relay.prior.CONTROL_SHA)
        for name, scene in spec["scenes"].items():
            target = temp / (name + ".mjb")
            shutil.copyfile(root / target.name, target)
            check(target, scene["sha256"])
        for actor in ACTORS:
            previous = [r for r in doc["episodes"] if r["actor"] == actor]
            if actor in doc["actors"]:
                require(
                    [r["case"] for r in previous] == [c["case"] for c in cases],
                    "Missing trial",
                )
                for r in previous:
                    for k, h in HASHES.items():
                        check(root / r[k], r[h])
                if not verify:
                    continue
            (temp / actor).mkdir()
            rows = list(
                pool.map(
                    lambda c: prior_stage.prior_stage.execute(
                        temp, temp, actor, c, timings, spec["scenes"]
                    ),
                    cases,
                )
            )
            for r in rows:
                key = (actor, r["case"])
                if key in ref:
                    require(
                        all(
                            r[k] == ref[key][k]
                            for k in (
                                "csv_sha256",
                                "servo_sha256",
                                "pose_sha256",
                                "drive_sha256",
                            )
                        ),
                        "Broken baseline " + str(key),
                    )
                    matches += 1
            if verify:
                require(rows == previous, "Repeat mismatch " + actor)
            else:
                folder = root / actor
                folder.mkdir(exist_ok=True)
                for src in (temp / actor).iterdir():
                    target = folder / src.name
                    if target.exists():
                        check(target, sha(src))
                    else:
                        shutil.copyfile(src, target)
                for r in rows:
                    for k, h in HASHES.items():
                        check(root / r[k], r[h])
                doc["episodes"].extend(rows)
                doc["actors"].append(actor)
                doc["complete"] = doc["actors"] == ACTORS
                write_json(path, doc)
            print(actor, "verified" if verify else "saved", len(rows), flush=True)
    check(root / "matrix.json", digest)
    if verify:
        check(path, saved)
        require(matches == 24 and len(doc["episodes"]) == 560, "Wrong audit coverage")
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
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--build-dir", type=Path, default=BUILD)
    parser.add_argument("--jobs", type=int, choices=range(1, 13), default=10)
    parser.add_argument("--verify", action="store_true")
    opts = parser.parse_args()
    run(opts.root, opts.build_dir, opts.jobs, opts.verify)
