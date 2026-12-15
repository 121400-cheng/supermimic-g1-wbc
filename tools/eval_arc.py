"""Arc matched SIL. The route and arm matrix is sealed before the first native job."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import shutil
import subprocess
import tempfile

from tools import eval_pivot as pv
from tools import eval_foresight as prior_stage
from tools import eval_cadence as cadence
from tools.foresight_capture import HISTORY
from tools.eval_pivot import read, SEEDS
from tools.servo_stress import check_servo, require
from tools.step_data import check, sha
from tools.train_step import write_json

ROOT = Path("runs/g1_arc/eval")
REVIEW = Path("review/g1-arc")
BUILD = Path("/tmp/g1_arc_sil")
PRIOR = "5041355eeb04ff154d3ede9d1c56b2fc582f2383e779891120d191c975e76a46"
ARMS = ("relay", "predict", "combined", "cue", "fixed", "swing", "powered", "arc")
ACTORS = [a + "_" + s for a in ARMS for s in SEEDS]
BACK = (
    "gap206_offset-81_v81_combined",
    "gap221_offset103_v83_combined_jitter",
    "gap258_offset89_v82_combined",
    "gap272_offset-123_v80_noise",
)
ROUTES = (
    (209, 94, 82),
    (227, -119, 80),
    (243, 58, 83),
    (259, -72, 81),
    (273, 111, 79),
)
GROUPS = (
    "primary",
    "clean",
    "noise",
    "jitter",
    "dynamic",
    "both",
    "regression",
    "nongap",
)
SCREEN = dict(
    min_primary_gain=1,
    min_other_gain=0,
    min_clean_gain=0,
    max_fall_gain=0,
    max_stops=0,
    min_alarm_precision=0.60,
    min_event_recall=0.45,
    min_short_recall=0.25,
    min_delivery_lead_ms=20,
    max_eta_mae_ms=15.0,
    max_bias_rad=0.040001,
    max_ff_nm=4.00001,
    min_toe_mm=1.0,
    min_contact_avoided=1,
    nongap_equal=True,
    promote=False,
)
FILES = dict(pv.old.FILES, drive_file=".drive.json")
HASHES = dict(pv.old.HASHES, drive_file="drive_sha256")


def matrix():
    prior = prior_stage.matrix()
    bank = [r for r in prior if r["group"] in ("clean", "primary", "noise", "nongap")]
    rows = [
        dict(c, group="regression", split="regression")
        for c in prior
        if c["case"] in BACK
    ]
    history = (
        prior + cadence.matrix() + pv.matrix() + pv.old.matrix() + pv.old.relay.matrix()
    )
    base = pv.old.relay.prior
    for stage in (base, base.lead, base.fusion, base.step, base.stride):
        history.extend(stage.matrix())
    for i, (width, offset, speed) in enumerate((*ROUTES, (6, 111, 57), (0, 0, 72))):
        seed = 141411 + i
        if i < 5:
            name = f"gap{width}_offset{offset}"
            geom = dict(width_mm=width, offset_mm=offset)
        elif width:
            name = f"h{width}_x{offset}_w32"
            geom = dict(height_cm=width, approach_cm=offset, tread_cm=32)
        else:
            name, geom = "flat_arc", {}
        require(
            all(x["course"] != name and x["seed"] != seed for x in history),
            "Repeated route " + name,
        )
        for template in bank[i * 3 : i * 3 + 3]:
            flags = template["flags"].copy()
            flags[flags.index("--seed") + 1] = str(seed)
            profile = "noise" if template.get("stress") else template["profile"]
            group = (
                ("primary" if profile == "combined" else profile) if i < 5 else "nongap"
            )
            c = dict(
                template,
                **geom,
                course=name,
                group=group,
                case=f"{name}_v{speed}_{profile}",
                flags=flags,
                seed=seed,
                speed_cm_s=speed,
            )
            rows.append(c)
            if i < 5 and profile == "combined":
                for g in ("dynamic", "jitter", "both"):
                    other = flags.copy()
                    if g == "jitter":
                        other[other.index("--actuator-ms") + 1] = "12"
                        other[other.index("--jitter-ms") + 1] = "4"
                    rows.append(dict(c, case=c["case"] + "_" + g, group=g, flags=other))
    for c in rows:
        c.update(
            dynamic=c["dynamic"]
            if c["group"] == "regression"
            else c["group"] in ("dynamic", "both"),
            budget_ms=0 if c["profile"] == "clean" else 8,
            timed=c["group"] == "both",
        )
    require(len(rows) == len({c["case"] for c in rows}) == 40, "Unbalanced study")
    return rows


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
    rt = Path("tools/arc_rt")
    for file in (
        Path("tools/eval_arc.py"),
        Path("tools/arc_fit.py"),
        Path("tools/arc_geometry.py"),
        rt / "CMakeLists.txt",
        rt / "build.sh",
        *sorted(rt.glob("*.hpp")),
    ):
        sources[file.as_posix()] = sha(file)
    fit = read(REVIEW / "fit.json")
    require(
        fit["summary_sha256"] == HISTORY
        and fit["header_sha256"] == sha(rt / "horizon.hpp")
        and fit["weights_sha256"] == sha(rt / "horizon_weights.hpp")
        and fit["signals_sha256"] == sha(Path("tools/foresight_rt/signals.hpp"))
        and fit["capture_sha256"] == sha(prior_stage.ROOT.parent / "capture/index.json")
        and fit["source_sha256"] == sha(Path("tools/arc_fit.py")),
        "Observer lineage mismatch",
    )
    geometry = read(REVIEW / "geometry.json")
    require(
        geometry["summary_sha256"] == PRIOR
        and geometry["header_sha256"] == sha(rt / "swing.hpp")
        and geometry["n"] == 1000,
        "Geometry audit",
    )
    plan = dict(
        cases=matrix(),
        arms=list(ARMS),
        seeds=list(SEEDS),
        screen=SCREEN,
        native={
            "g1_arc_sim": sha(build / "g1_arc_sim"),
            "libg1_controller.so": p["native"]["libg1_controller.so"],
        },
        foresight_sha256=PRIOR,
        geometry_sha256=sha(REVIEW / "geometry.json"),
        fit_sha256=sha(REVIEW / "fit.json"),
        sources=sources,
        mujoco=p["mujoco"],
        ort=p["ort"],
        timing_sha256=p["timing_sha256"],
        models=p["models"],
        design="Primary 8+8 ms. Both adds dynamic drive and queue. Jitter changes actual actuator to 12 +/-4 ms. Fixed/adaptive horizons and inverse on/off paired. Accuracy measured on Relay clean, primary, noise. Geometry measured at first Relay alert on six new conditions. SIL only.",
    )
    path = root / "matrix.json"
    if path.exists():
        spec = read(path)
        require(spec["protocol"] == plan, "Inputs changed after sealing")
    else:
        root.mkdir(exist_ok=True, parents=True)
        scenes = {}
        for name, c in {c["course"]: c for c in plan["cases"]}.items():
            dst = root / (name + ".mjb")
            if c["group"] == "regression":
                scenes[name] = base["scenes"][name]
                shutil.copyfile(prior_stage.ROOT / dst.name, dst)
            else:
                gaps = pv.old.relay.prior.step.new_scene(dst, c)
                scenes[name] = dict(gaps_m=[list(x) for x in gaps], sha256=sha(dst))
        spec = dict(protocol=plan, scenes=scenes)
        write_json(path, spec)
    for c in plan["cases"]:
        scene = spec["scenes"][c["course"]]
        check(root / (c["course"] + ".mjb"), scene["sha256"])
        pv.old.relay.prior.stride.old.validate_geometry(c, scene["gaps_m"])
    return spec, prior


def execute(build, temp, actor, c, timings, scenes):
    arm, seed = actor.rsplit("_", 1)
    files = {k: temp / actor / (c["case"] + ext) for k, ext in FILES.items()}
    drive = "dynamic" if c["dynamic"] else "nominal"
    args = [
        build / "g1_arc_sim",
        temp / (c["course"] + ".mjb"),
        temp / ("relay_" + seed + ".onnx"),
        temp / "meta.txt",
        str(c["duration_s"]),
        str(c["speed_cm_s"] / 100),
        "0",
        "0",
        "0.73",
        files["csv"],
        *c["flags"],
        "--response",
        arm + "@" + str(c["budget_ms"]),
        "--diagnostics",
        files["diag"],
        "--pose-log",
        files["pose"],
        "--servo-report",
        files["servo_file"],
        "--drive-profile",
        drive,
        "--drive-report",
        files["drive_file"],
    ]
    if c["timed"]:
        path = temp / (actor + "_" + c["case"] + ".ns")
        schedule = pv.old.schedule(timings, "timed", seed, c)
        path.write_text("".join(f"{x} {y}\n" for x, y in schedule), encoding="ascii")
        args += ["--durations", path, "--fallback", temp / ("lead_" + seed + ".onnx")]
    result = subprocess.run(args, capture_output=True, text=True, timeout=120)
    if result.returncode:
        raise RuntimeError(f"{actor} {c['case']} {result.stderr}")
    stride = pv.old.relay.prior.stride
    info = stride.old.score(files["csv"], c, scenes[c["course"]]["gaps_m"])
    row = stride.command_score(dict(c, **info, actor=actor))
    nbytes = files["pose"].stat().st_size
    ticks = nbytes // (37 * 8) - 1
    require(
        nbytes == (ticks + 1) * 37 * 8
        and 0 < ticks <= round(c["duration_s"] * 500)
        and ticks == row.get("ticks", ticks),
        "Invalid pose length",
    )
    row["ticks"] = ticks
    check_servo(
        read(files["servo_file"]),
        "baseline" if c["profile"] == "clean" else "combined",
        ticks,
        row["stop"],
    )
    d = read(files["drive_file"])
    require(
        d["profile"] == drive
        and d["joint_ticks"] == 29 * ticks
        and d["invalid_inputs"] == 0
        and d["peak_output_ratio"] <= 1.000001
        and (c["dynamic"] or d["dynamic_clipped"] == 0),
        "Bad drive summary",
    )
    for k, h in HASHES.items():
        row[k] = actor + "/" + files[k].name
        row[h] = sha(files[k])
    return row


def run(root, build, jobs, verify):
    spec, prior = freeze(root, build)
    plan = spec["protocol"]
    cases = plan["cases"]
    ref = {(r["actor"], r["case"]): r for r in prior["episodes"]}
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
        tempfile.TemporaryDirectory(prefix="arc-") as tmp,
        ThreadPoolExecutor(jobs) as pool,
    ):
        temp = Path(tmp)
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
                    lambda c: execute(build, temp, actor, c, timings, spec["scenes"]),
                    cases,
                )
            )
            for r in rows:
                key = (actor, r["case"])
                if key in ref:
                    require(
                        all(
                            r[k] == ref[key][k]
                            for k in ("csv_sha256", "servo_sha256", "pose_sha256")
                        ),
                        "Broken baseline " + str(key),
                    )
                    matches += 1
            if verify:
                require(rows == previous, "Repeat mismatch " + actor)
            else:
                folder = root / actor
                folder.mkdir()
                for src in (temp / actor).iterdir():
                    shutil.copyfile(src, folder / src.name)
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
        require(matches == 24 and len(doc["episodes"]) == 640, "Wrong audit coverage")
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
    parser.add_argument("--jobs", type=int, choices=range(1, 9), default=8)
    parser.add_argument("--verify", action="store_true")
    opts = parser.parse_args()
    run(opts.root, opts.build_dir, opts.jobs, opts.verify)
