"""Exploratory Span replay with a bounded historical pose regressor."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import shutil
import subprocess
import tempfile
from tools import eval_span as ev
from tools import span_fit as fit
from tools.step_data import check, sha
from tools.servo_stress import require
from tools.train_step import write_json

ROOT = ev.ROOT.parent / "future"
PREDICT = fit.MODEL.with_name("predict.hpp")


ARC_EDGE = Path("review/g1-arc/edge.json")
ARC_SHA = "0542725d477f2448bac17d85bf1c2b21ffbe9664945e31e75eeb46e802f19735"


def modify(s, margin=False, prior=False):
    require(not (margin and prior), "Isolate the two clearance interventions")
    if prior:
        # An accepted alarm warrants a minimum lift even if the nominal pose
        # predicts clearance. Only the older Arc/Relay deficit sets the floor.
        check(ARC_EDGE, ARC_SHA)
        deficit = (
            ev.read(ARC_EDGE)["stats"]["relay_before"]["median_shortfall_mm"] * 0.001
        )
        require(0.003 < deficit < 0.021, "Historical floor out of range")
        key = ".012-clearance,.003,.021"
        require(s.count(key) == 1, "Missing lift floor hook")
        s = s.replace(key, f".012-clearance,{deficit:.17g},.021")
    for key, value in (
        ("#pragma once", '#pragma once\n#include "../span_future/predict.hpp"'),
        ("auto a=q;", "auto a=q;const auto delta=future::predict(x,t);"),
        ("std::clamp((.001*x[111]+.70*t)*x[12+6*side+j],-.36,.36)", "delta[6*side+j]"),
        (
            "const double at=lip-x[42]*t;",
            "const double at=lip-x[42]*t;const auto dz=span::future::predict(x,t)[12];",
        ),
        ("clearance=cut.z-terrain_.deck", "clearance=cut.z-terrain_.deck+dz"),
    ):
        require(s.count(key) == 1, "Missing predictor hook")
        s = s.replace(key, value)
    if margin:
        # Use only the independent historical calibration split. Add one
        # measured vertical RMS error to the clearance requirement. Keep
        # the old 21 mm request limit and all authority limits unchanged.
        sigma = ev.read(fit.OUT)["scores"]["80"]["calibrate"]["fit_height_mm"] * 0.001
        key = ".012-clearance"
        require(s.count(key) == 1, "Missing margin hook")
        s = s.replace(key, f"(.012+{sigma:.17g})-clearance")
    return s


def build(where, margin=False, prior=False):
    source = Path("tools/span_rt")
    rt = where / source
    rt.mkdir(parents=True)
    for rel in (
        "cpp_deploy",
        "tools/pivot_rt",
        "tools/arc_rt",
        "tools/span_future",
        "tools/cadence_rt",
        "tools/foresight_rt",
        "tools/rebound_rt",
        "tools/relay_rt",
    ):
        (where / rel).symlink_to(Path(rel).resolve(), target_is_directory=True)
    for f in source.iterdir():
        if f.is_file():
            shutil.copyfile(f, rt / f.name)
    header = rt / "planner.hpp"
    header.write_text(
        modify(header.read_text(encoding="utf8"), margin, prior), encoding="utf8"
    )
    folder = where / "build"
    subprocess.run(["bash", rt / "build.sh", folder], check=True)
    return folder, sha(header)


def collect(temp, margin=False, prior=False):
    output = ROOT.with_name("prior" if prior else "margin") if margin or prior else ROOT
    root = ev.ROOT
    doc = ev.read(root / "summary.json")
    check(root / "matrix.json", doc["matrix_sha256"])
    spec = ev.read(root / "matrix.json")
    for k, h in spec["protocol"]["sources"].items():
        check(Path(k), h)
    require(doc["complete"], "Incomplete Span study")
    cases = [c for c in ev.matrix() if c["group"] not in ("regression", "nongap")]
    folder, header_hash = build(temp, margin, prior)
    for c in cases:
        file = c["course"] + ".mjb"
        shutil.copyfile(root / file, temp / file)
        check(temp / file, spec["scenes"][c["course"]]["sha256"])
    for name, h in spec["protocol"]["models"].items():
        dst = temp / (name + ".onnx")
        shutil.copyfile(
            Path("runs/g1_" + name.split("_")[0]) / "models" / name / "perceptive.onnx",
            dst,
        )
        check(dst, h)
    shutil.copyfile(ev.pv.old.OLD / "relay_s1/meta.txt", temp / "meta.txt")
    check(temp / "meta.txt", ev.pv.old.relay.prior.CONTROL_SHA)
    work = [("span_" + s, c) for c in cases for s in ev.SEEDS]
    timings = ev.pv.old.timings()

    def execute(item):
        a, c = item
        return ev.execute(folder, temp, a, c, timings, spec["scenes"])

    with ThreadPoolExecutor(6) as pool:
        for s in ev.SEEDS:
            (temp / ("span_" + s)).mkdir()
        data = list(pool.map(execute, work))
        for s in ev.SEEDS:
            path = temp / ("span_" + s)
            path.rename(temp / ("repeat_" + s))
            path.mkdir()
        require(data == list(pool.map(execute, work)), "Unstable timing replay")

    output.mkdir(parents=True, exist_ok=True)
    for r in data:
        for k, h in ev.HASHES.items():
            dest = output / r[k]
            dest.parent.mkdir(parents=True, exist_ok=True)
            if not dest.exists():
                shutil.copyfile(temp / r[k], dest)
            check(dest, r[h])
    write_json(
        output / "capture.json",
        dict(
            episodes=data,
            summary_sha256=sha(root / "summary.json"),
            header_sha256=header_hash,
            model_sha256=sha(fit.MODEL),
            predict_sha256=sha(PREDICT),
            repeated=len(data),
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    variants = parser.add_mutually_exclusive_group()
    variants.add_argument("--margin", action="store_true")
    variants.add_argument("--prior", action="store_true")
    args = parser.parse_args()
    check(fit.MODEL, ev.read(fit.OUT)["weights_sha256"])
    with tempfile.TemporaryDirectory(prefix="span-future-") as tmp:
        collect(Path(tmp), args.margin, args.prior)
