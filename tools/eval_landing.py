"""G1 Landing. Freeze matched generalization, fault reproduction and negative controls."""

from __future__ import annotations
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import shutil
import tempfile
from tools import eval_anchor as prior_stage, eval_span as sim, anchor_check
from tools.eval_span import HASHES, SEEDS, read, pv
from tools.servo_stress import require
from tools.step_data import check, sha
from tools.train_step import write_json

ROOT = Path("runs/g1_landing/eval")
REVIEW = Path("review/g1-landing")
BUILD = Path("/tmp/g1_landing_sil/anchor/runner")
PRIOR = "3f225a785e0cf0000b37e006ba3888347ccbd2cc0ceeb9cd9b64a1ad21b63bf9"
TRACE = "7b86e56b20ae91c44a648af39cc3673287e3cc584f18a7095313e0c80e4120ac"
REPLICATION = "294fe0b1ba41b7957c702c16d95f25bddca60b5d5512d4ed4eacff25c288cec0"
ARMS = (
    "relay",
    "tide",
    "short",
    "lite",
    "gate",
    "rescue",
    "balance",
    "drive",
    "landing",
    "anchor",
)
ACTORS = [a + "_" + s for a in ARMS for s in SEEDS]
GROUPS = ("primary", "jitter", "dynamic", "both", "stress")
ROUTES = (
    (223, -97, 80),
    (239, 117, 81),
    (247, -128, 79),
    (261, 86, 82),
    (269, -102, 80),
)
BACK = (
    "gap226_offset-123_v81_combined_both",
    "gap244_offset104_v80_combined_both",
    "gap244_offset104_v80_combined",
)
SCREEN = dict(
    comparators=["tide", "short", "anchor", "rescue"],
    pass_gain=1,
    max_extra_falls=0,
    min_clean_gain=0,
    minimum_stress_gain=0,
    post_window_ms=600,
    support_n=40,
    consecutive_ticks=5,
    min_paired=20,
    max_tilt_delta_deg=0.0,
    max_drift_delta_mm=0.0,
    max_bias_rad=0.055001,
    max_ff_nm=4.00001,
    max_waist_rad=0.016001,
    max_stance_rad=0.030001,
    reproduce_both_losses=True,
    nongap_equal=True,
    max_stops=0,
    promote=False,
)


def matrix():
    old = prior_stage.matrix()
    extra = anchor_check.cases()
    history = (
        old
        + extra
        + prior_stage.prior_stage.matrix()
        + prior_stage.prior_stage.prior_stage.matrix()
        + read(prior_stage.prior_stage.REVIEW / "priority.json")["protocol"]["cases"]
    )
    rows = [
        dict(c, group="regression", split="regression")
        for c in extra
        if c["case"] in BACK
    ]
    for i, (width, offset, speed) in enumerate(ROUTES):
        seed = 310621 + i
        course = f"gap{width}_offset{offset}"
        require(
            all(c["course"] != course and c["seed"] != seed for c in history),
            "Reused route",
        )
        source = {c["group"]: c for c in old[4 + 6 * i : 10 + 6 * i]}
        for link in GROUPS:
            c = source["both" if link == "stress" else link]
            flags = c["flags"].copy()
            flags[flags.index("--seed") + 1] = str(seed)
            if link == "stress":
                flags[flags.index("--actuator-ms") + 1] = "12"
                flags[flags.index("--jitter-ms") + 1] = "4"
            rows.append(
                dict(
                    c,
                    case=f"{course}_v{speed}_{link}",
                    course=course,
                    speed_cm_s=speed,
                    offset_mm=offset,
                    width_mm=width,
                    seed=seed,
                    flags=flags,
                    group=link,
                )
            )
    rows.extend(
        c for c in old if c["group"] == "nongap" and c["case"].endswith("_combined")
    )
    require(
        len(rows) == len({c["case"] for c in rows}) == 30
        and len({c["course"] for c in rows}) == 9,
        "Matrix coverage",
    )
    return rows


def references():
    root = prior_stage.REVIEW
    check(root / "trace.json", TRACE)
    check(root / "replication.json", REPLICATION)
    data = read(root / "trace.json")
    extra = read(root / "replication.json")
    ref = {
        (a + "_" + r["seed"], r["case"]): v
        for r in data["rows"]
        for a, v in r["arms"].items()
        if r["case"] in BACK
    }
    ref.update(
        {
            ("tide_" + r["seed"], r["case"]): r
            for r in extra["rows"]
            if r["arm"] == "tide" and r["case"] in BACK
        }
    )
    return ref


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
        if c["group"] == "nongap":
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
    rt = Path("tools/landing_rt")
    for file in (
        Path(__file__),
        rt / "CMakeLists.txt",
        rt / "build.sh",
        *sorted(rt.glob("*.hpp")),
        *sorted(rt.glob("*.inc")),
        rt / "overlay.py",
        Path("tools/anchor_check.py"),
    ):
        sources[
            file.relative_to(Path.cwd()).as_posix()
            if file.is_absolute()
            else file.as_posix()
        ] = sha(file)
    plan = dict(
        cases=matrix(),
        arms=list(ARMS),
        seeds=list(SEEDS),
        screen=SCREEN,
        native={
            "g1_landing_sim": sha(build / "g1_landing_sim"),
            "libg1_controller.so": p["native"]["libg1_controller.so"],
        },
        anchor_sha256=PRIOR,
        trace_sha256=TRACE,
        replication_sha256=REPLICATION,
        fit_sha256=p["fit_sha256"],
        sources=sources,
        mujoco=p["mujoco"],
        ort=p["ort"],
        timing_sha256=p["timing_sha256"],
        models=p["models"],
        design="Five new routes x two frozen policies x five links. Gate or Lite replay the earlier decompositions. Rescue adds guarded missing-preview recovery. Balance and Drive independently add post-landing cost and motor inversion. Landing uses both. Three targeted previous conditions and two non-gap controls excluded from primary comparison.",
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
    ref.update(references())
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
        tempfile.TemporaryDirectory(prefix="landing-") as tmp,
        ThreadPoolExecutor(jobs) as pool,
    ):
        temp = Path(tmp)
        # Keep the verified argument builder and plant checks unchanged.
        (temp / "g1_span_sim").symlink_to((build / "g1_landing_sim").resolve())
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
                    lambda c: sim.execute(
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
            print(
                actor,
                "verified" if verify else "saved",
                len(rows),
                sum(r["passed"] for r in rows if r["group"] in GROUPS),
                flush=True,
            )
    check(root / "matrix.json", digest)
    if verify:
        check(path, saved)
        require(matches == 40 and len(doc["episodes"]) == 600, "Wrong audit coverage")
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
