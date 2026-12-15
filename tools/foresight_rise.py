"""Post hoc timing ablation: vary only the rise of Predict, hold peak and release fixed."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import shutil
import subprocess
import tempfile

import numpy as np

from tools import eval_foresight as ev
from tools import foresight_toe as toe
from tools.servo_stress import require
from tools.report_rebound import read
from tools.step_data import sha, check
from tools.train_step import write_json


def build(where):
    source = Path("tools/foresight_rt")
    rt = where / source
    rt.mkdir(parents=True)
    for rel in (
        "cpp_deploy",
        "tools/pivot_rt",
        "tools/cadence_rt",
        "tools/rebound_rt",
        "tools/relay_rt",
    ):
        (where / rel).symlink_to(Path(rel).resolve(), target_is_directory=True)
    for f in source.iterdir():
        if f.is_file():
            shutil.copyfile(f, rt / f.name)
    header = rt / "anticipate.hpp"
    before = header.read_text(encoding="utf8")
    key = "(t-8.f)/12.f"
    require(before.count(key) == 1, "Unexpected controller")
    # First sample is 15.625% of peak; samples 2, 3, 4 reach 50, 84.375, 100%.
    header.write_text(before.replace(key, "(t-actuator_ms+2.f)/8.f"), encoding="utf8")
    folder = where / "build"
    subprocess.run(["bash", rt / "build.sh", folder], check=True)
    return folder, sha(header)


def summarize(rows):
    paired = [r for r in rows if r["base_mm"] is not None]
    a = np.array([r["base_mm"] for r in paired])
    b = np.array([r["early_mm"] for r in paired])
    require(len(a) > 0, "Empty paired reference")
    return dict(
        n=len(rows),
        matched=len(paired),
        higher=int((b > a).sum()),
        median_base_mm=float(np.median(a)),
        median_early_mm=float(np.median(b)),
        median_difference_mm=float(np.median(b - a)),
        over_one_mm=int((b >= 1).sum()),
        max_early_mm=float(b.max()),
        nearby=sum(r["nearby"] for r in paired),
        gains=sum(r["passed"] and not r["old_pass"] for r in rows),
        losses=sum(not r["passed"] and r["old_pass"] for r in rows),
        old_pass=sum(r["old_pass"] for r in rows),
        passed=sum(r["passed"] for r in rows),
        old_fall=sum(r["old_fall"] for r in rows),
        fall=sum(r["fall"] for r in rows),
        stops=sum(r["stop"] for r in rows),
        old_clip_ms=sum(r["old_clip_ms"] for r in rows),
        clip_ms=sum(r["clip_ms"] for r in rows),
    )


def run():
    import mujoco as mj

    root = ev.ROOT
    doc = ev.read(root / "summary.json")
    check(root / "matrix.json", doc["matrix_sha256"])
    spec = ev.read(root / "matrix.json")
    for k, h in spec["protocol"]["sources"].items():
        check(Path(k), h)
    refs = {(r["actor"], r["case"]): r for r in doc["episodes"]}
    evidence = ev.read(ev.REVIEW / "toe.json")
    check(root / "summary.json", evidence["summary_sha256"])
    first = {(r["actor"], r["case"]): r for r in evidence["rows"]}
    cases = [c for c in ev.matrix() if c["group"] not in ("regression", "nongap")]
    with tempfile.TemporaryDirectory(prefix="rise-") as tmp:
        temp = Path(tmp)
        folder, header_hash = build(temp)
        for c in cases:
            file = c["course"] + ".mjb"
            shutil.copyfile(root / file, temp / file)
            check(temp / file, spec["scenes"][c["course"]]["sha256"])
        for name, h in spec["protocol"]["models"].items():
            dst = temp / (name + ".onnx")
            shutil.copyfile(
                Path("runs/g1_" + name.split("_")[0])
                / "models"
                / name
                / "perceptive.onnx",
                dst,
            )
            check(dst, h)
        shutil.copyfile(ev.pv.old.OLD / "relay_s1/meta.txt", temp / "meta.txt")
        check(temp / "meta.txt", ev.pv.old.relay.prior.CONTROL_SHA)
        work = [("predict_" + s, c) for c in cases for s in ev.SEEDS]
        timings = ev.pv.old.timings()

        def execute(item):
            a, c = item
            return ev.execute(folder, temp, a, c, timings, spec["scenes"])

        with ThreadPoolExecutor(8) as pool:
            for s in ev.SEEDS:
                (temp / ("predict_" + s)).mkdir()
            data = list(pool.map(execute, work))
            for s in ev.SEEDS:
                path = temp / ("predict_" + s)
                path.rename(temp / ("first_" + s))
                path.mkdir()
            require(data == list(pool.map(execute, work)), "Unstable timing replay")
        out = []
        for r in data:
            case = r["case"]
            prior = refs[r["actor"], case]
            relay = "relay_" + r["actor"][-2:]
            ctrl = refs[relay, case]
            h = first.get((relay, case))
            matched = h and h["before"] is not None
            d = read(temp / r["diag"], ("pulse", "lift", "bias"))
            p = read(temp / r["csv"], ("saturated", "left_wall", "right_wall"))
            check(root / prior["csv"], prior["csv_sha256"])
            old = read(root / prior["csv"], ("saturated",))
            starts = np.flatnonzero(d["pulse"] >= 0)
            require(
                d["lift"].max() <= 0.006001 and d["bias"].max() <= 0.006001,
                "Amplitude limit",
            )
            if h:
                require(
                    len(starts)
                    and 2 * starts[0] == h["pulse_ms"]
                    and d["pulse"][starts[0]] == h["foot"],
                    "First alert changed",
                )
            else:
                require(
                    not len(starts) and r["pose_sha256"] == prior["pose_sha256"],
                    "Inactive mismatch",
                )
            base = early = None
            nearby = False
            if matched:
                model = mj.MjModel.from_binary_path(str(temp / (r["course"] + ".mjb")))
                state = mj.MjData(model)
                ids = toe.geometry(model, h["foot"])
                check(root / ctrl["pose"], ctrl["pose_sha256"])
                poses = [
                    np.fromfile(path, dtype="<f8").reshape(-1, 37)
                    for path in (root / ctrl["pose"], temp / r["pose"])
                ]
                k = int(starts[0]) + 1
                require(
                    poses[0][:k].tobytes() == poses[1][:k].tobytes(),
                    "Divergent initial pose",
                )
                t = h["baseline_onset_ms"] // 2
                heights = [
                    toe.heights(model, state, ids, arr[t - 1])[0] for arr in poses
                ]
                base = h["before"][0]
                early = float(heights[1] - heights[0])
                ticks = (
                    np.flatnonzero(p[("left_wall", "right_wall")[h["foot"]]] > 0) + 1
                )
                onsets = ticks[np.diff(ticks, prepend=-100) > 20]
                nearby = bool(np.any(np.abs(onsets - t) <= 5))
            out.append(
                dict(
                    actor=r["actor"],
                    case=case,
                    group=r["group"],
                    base_mm=base,
                    early_mm=early,
                    nearby=nearby,
                    passed=r["passed"],
                    old_pass=prior["passed"],
                    old_fall=prior["fall"],
                    fall=r["fall"],
                    stop=r["stop"],
                    clip_ms=2 * int((p["saturated"] > 0).sum()),
                    old_clip_ms=2 * int((old["saturated"] > 0).sum()),
                    **{k: r[k] for k in ev.HASHES.values()},
                )
            )
    stats = {"all": summarize(out)}
    for g in dict.fromkeys(r["group"] for r in out):
        subset = [r for r in out if r["group"] == g]
        if any(r["early_mm"] is not None for r in subset):
            stats[g] = summarize(subset)
    write_json(
        ev.REVIEW / "rise.json",
        dict(
            stats=stats,
            rows=out,
            source_sha256=sha(Path(__file__)),
            summary_sha256=evidence["summary_sha256"],
            toe_sha256=sha(ev.REVIEW / "toe.json"),
            header_sha256=header_hash,
            repeated=len(out),
            promote=False,
            scope="Exploratory rise-only modification of Predict, 60 previously examined conditions. "
            "Start at the alert and reach the same six mrad knee peak at +6 ms. Fixed release. "
            "Height relative to Relay at two ms before the same reference onset. No parameter selection.",
        ),
    )
    print(stats["all"])


if __name__ == "__main__":
    run()
