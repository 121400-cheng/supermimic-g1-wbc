"""G1 Accord. Freeze matched generalization, fault reproduction and negative controls."""

from __future__ import annotations
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import shutil
import tempfile
from tools import eval_pact as prior_stage, eval_span as sim
from tools.eval_span import HASHES, SEEDS, read, pv
from tools.servo_stress import require
from tools.step_data import check, sha
from tools.train_step import write_json

ROOT = Path("/tmp/g1_accord/eval")
REVIEW = Path("review/g1-accord")
BUILD = Path("/tmp/g1_accord/build/pact/strata/tempo/landing/anchor/runner")
PRIOR = "a5b827cf81bdfdf39f77b8c303497a09d0277ff1cf7b6f45668a1b2491d515d2"
ARMS = ("contact", "fusion", "strata", "release", "paired", "forecast", "accord")
ACTORS = [a + "_" + s for a in ARMS for s in SEEDS]
GROUPS = prior_stage.GROUPS
ROUTES = (
    (215, -102, 81),
    (231, 106, 80),
    (244, -98, 82),
    (253, 111, 79),
    (265, -115, 80),
)
BACK = (
    "gap218_offset114_v81_primary",
    "gap239_offset117_v81_primary",
    "gap269_offset-102_v80_primary",
    "gap271_offset108_v80_primary",
    "gap271_offset108_v80_jitter",
    "gap216_offset-97_v81_stress",
    "gap216_offset-97_v81_both",
    "gap229_offset112_v80_primary",
    "gap242_offset-116_v82_jitter",
    "gap255_offset89_v79_primary",
    "gap255_offset89_v79_dynamic",
    "gap255_offset89_v79_stress",
    "gap268_offset-105_v80_jitter",
)
SCREEN = dict(
    prior_stage.SCREEN,
    candidates=["paired", "forecast", "accord"],
    comparators=["release", "strata"],
    min_clearance_delta_mm=0.0,
    min_geometry_pairs=30,
    max_added_forced=0,
    max_added_high=0,
    max_added_installed_rmse_mrad=0.0,
    min_installed_pairs=30,
)


def matrix():
    check(prior_stage.ROOT / "summary.json", PRIOR)
    hist = read(prior_stage.ROOT / "summary.json")
    check(prior_stage.ROOT / "matrix.json", hist["matrix_sha256"])
    old = read(prior_stage.ROOT / "matrix.json")["protocol"]["cases"]
    history = old.copy()
    for name in (
        "strata",
        "tempo",
        "landing",
        "anchor",
        "reach",
        "tide",
        "span",
        "arc",
        "foresight",
    ):
        path = Path("runs/g1_" + name + "/eval/matrix.json")
        if path.exists():
            history.extend(read(path)["protocol"]["cases"])
    for name in ("g1-strata/arrival", "g1-tempo/dose", "g1-landing/choice"):
        history.extend(read(Path("review") / (name + ".json"))["protocol"]["cases"])
    rows = [
        dict(c, group="regression", split="regression")
        for c in old
        if c["case"] in BACK
    ]
    for i, (width, offset, speed) in enumerate(ROUTES):
        seed = 610213 + i
        course = f"gap{width}_offset{offset}"
        require(
            all(c["course"] != course and c["seed"] != seed for c in history),
            "Reused route",
        )
        for c in old[13 + 5 * i : 18 + 5 * i]:
            link = c["group"]
            require(link in GROUPS, "Incorrect template")
            flags = c["flags"].copy()
            flags[flags.index("--seed") + 1] = str(seed)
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
        len(rows) == len({c["case"] for c in rows}) == 40
        and len({c["course"] for c in rows}) == 16,
        "Matrix coverage",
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
        if c["group"] in ("regression", "nongap"):
            scenes[name] = base["scenes"][name]
            stream(prior_stage.ROOT / dst.name, dst)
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
    rt = Path("tools/accord_rt")
    for file in (
        Path(__file__),
        rt / "CMakeLists.txt",
        rt / "build.sh",
        *sorted(rt.glob("*.hpp")),
        *sorted(rt.glob("*.inc")),
        rt / "overlay.py",
        Path("tools/pact_release.inc"),
        Path("review/g1-pact/release.json"),
        Path("review/g1-pact/challenge.json"),
        Path("review/g1-landing/choice.json"),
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
            "g1_accord_sim": sha(build / "g1_accord_sim"),
            "libg1_controller.so": p["native"]["libg1_controller.so"],
        },
        pact_sha256=PRIOR,
        fit_sha256=p["fit_sha256"],
        sources=sources,
        mujoco=p["mujoco"],
        ort=p["ort"],
        timing_sha256=p["timing_sha256"],
        models=p["models"],
        design="Five unseen courses x 5 links x 2 policies. Historical and nongap controls separate. Strata and Pact Contact/Fusion frozen. Release: switched support. Paired substitutes ends. Forecast adds installation prediction with legacy receiver. Accord combines both.",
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


def stream(src, dst):
    # Bound the DrvFS read buffer. Large MJB sendfile calls may return ENOMEM.
    with src.open("rb") as source, dst.open("xb") as target:
        shutil.copyfileobj(source, target, length=1024 * 1024)


def run(root, build, jobs, verify):
    spec, prior = freeze(root, build)
    plan = spec["protocol"]
    cases = plan["cases"]
    ref = {(r["actor"], r["case"]): r for r in prior["episodes"]}
    for study in ("release", "challenge"):
        for row in read(Path("review/g1-pact") / (study + ".json"))["rows"]:
            ref["release_" + row["seed"], row["case"]] = row["release"]
    expected = sum((a, c["case"]) in ref for a in ACTORS for c in cases)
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
        tempfile.TemporaryDirectory(prefix="accord-") as tmp,
        ThreadPoolExecutor(jobs) as pool,
    ):
        temp = Path(tmp)
        # Keep the verified argument builder and plant checks unchanged.
        (temp / "g1_span_sim").symlink_to((build / "g1_accord_sim").resolve())
        for name, digest_model in plan["models"].items():
            target = temp / (name + ".onnx")
            stream(
                Path("runs/g1_" + name.split("_")[0])
                / "models"
                / name
                / "perceptive.onnx",
                target,
            )
            check(target, digest_model)
        stream(pv.old.OLD / "relay_s1/meta.txt", temp / "meta.txt")
        check(temp / "meta.txt", pv.old.relay.prior.CONTROL_SHA)
        for name, scene in spec["scenes"].items():
            target = temp / (name + ".mjb")
            target.symlink_to((root / target.name).resolve())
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
                        stream(src, target)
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
        require(
            matches == expected > 0
            and len(doc["episodes"]) == len(cases) * len(ACTORS),
            "Wrong audit coverage",
        )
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
