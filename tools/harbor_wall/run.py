"""One four-arm matched wall replay per invocation. Linux, serial, never overwrite."""

import argparse
import fcntl
from pathlib import Path
from tempfile import TemporaryDirectory
import mujoco as mj
import numpy as np

from tools.bridge_review import ROOT, digest, require, verify_sources
from tools.foresight_toe import geometry
from tools.harbor_handoff import run as native, protocol as pr
from tools.harbor_wall import plan, measure

WORK = Path("/tmp/g1_harbor_wall")
BIN = (
    WORK
    / "build/expiry"
    / native.BIN.parent.relative_to(native.WORK / "build")
    / "g1_harbor_wall_sim"
)
OBS = native.hc.OBS + "left_wall right_wall packet_seq applied_seq stop".split()


def capture(root, loader, scenes, schedule, group, arm):
    case = group["case"]
    actor = arm + "_s2"
    (root / actor).mkdir()
    v = native.ev.sim.execute(loader, root, actor, case, schedule, scenes)
    score = native.ep.metrics(root, v, "pulse")
    row = {
        k: score[k]
        for k in [
            "actor",
            "case",
            "diag_sha256",
            "events",
            *plan.SCORES,
            *plan.PHYSICAL,
        ]
    }
    d = native.ac.columns((root / v["diag"]).read_bytes(), native.FIELDS)
    d.update(native.ac.columns((root / v["csv"]).read_bytes(), OBS))
    pose = np.fromfile(root / v["pose"], "<f8").reshape(-1, 37)
    require(
        len(pose) == row["ticks"] + 1
        and np.allclose(pose[1:, 0], d["t"], rtol=0, atol=1e-8)
        and np.allclose(d["t"], (1 + d["tick"]) * 0.002, rtol=0, atol=1e-8),
        "Pose clock",
    )
    require(
        not d["hReject"].any()
        and not (d["mismatch"] * d["planAdmit"]).any()
        and np.all(d["stage"][d["hScale"] < 1] > 0),
        "Permission",
    )
    entry = group["entry"]
    row["prefix"] = native.prefix(d, entry)
    require(row["prefix"] == group["prefix"], "Pre-entry divergence")
    if arm in group["references"]:
        require(
            all(row[k] == v for k, v in group["references"][arm].items()),
            "Parent score or trajectory drift",
        )
    at = native.indices(d["planAdmit"])
    row["admissions"] = at
    row["posts"] = native.indices(d["planPost"])
    row["predict_us_max"] = float(d["hCost"].max())
    row["predict_over_2ms"] = int(np.count_nonzero(d["hCost"] > 2000))
    windows = []
    for t in at:
        cut = native.indices(d["stage"][t:] == 0)
        w = native.interval(d, t, t + cut[0] if cut else row["ticks"])
        windows.append(w)
    row["peak_n"] = windows[0]["peak_n"]
    row["entry_phase"] = measure.phase(d, entry)
    row["envelope"] = [
        [i, round(float(d["hScale"][i]), 9)] for i in native.indices(d["hScale"] < 1)
    ]
    row["release"] = None
    if row["envelope"]:
        first = row["envelope"][0][0]
        begin = max(t for t in at if t <= first)
        end = min(begin + 96, row["ticks"])
        lows = native.indices(d["hBlend"][first:end] < 0.5)
        row["release"] = first + lows[0] if lows else end
    row["rx"] = measure.arrivals(d)
    row["applied"] = native.indices(d["hApplied"])
    row["gains"] = [
        [i, float(d["stance"][i]), float(d["waist"][i])] for i, _ in group["envelope"]
    ]
    return row, d, pose


def run(batch):
    dest = plan.OUT / (batch + ".json")
    require(not dest.exists(), "Batch already archived")
    spec = plan.locked()
    g = spec["groups"][batch]
    case = g["case"]
    sources = [
        plan.OUT / "protocol.json",
        *(
            plan.HERE / n
            for n in (
                "CMakeLists.txt",
                "build.sh",
                "overlay.py",
                "plan.py",
                "measure.py",
                "run.py",
            )
        ),
        *(
            ROOT / f
            for f in (
                "cpp_deploy/src/mujoco_backend.cpp",
                "tools/arc_edge.py",
                "tools/foresight_toe.py",
                "tools/eval_span.py",
            )
        ),
    ]
    hashes = {p.relative_to(ROOT).as_posix(): digest(p) for p in sources}
    verify_sources(pr.raw(plan.parent.OUT / "build.json")["sources"])
    require(
        digest(BIN.with_name("harbor_pack.inc")) == spec["pack"], "Prediction weights"
    )
    build = dict(native=digest(BIN), sources=hashes, mujoco=mj.__version__)
    receipt = plan.OUT / "build.json"
    if receipt.exists():
        require(pr.raw(receipt) == build, "Different build")
    preflight = native.check_resources()
    schedule = native.ev.pv.old.timings()
    with TemporaryDirectory(dir="/dev/shm", prefix="harbor-wall-") as tmp:
        root = Path(tmp)
        _, files, scenes = native.hc.ec.prepare(root, [(case, "s2")])
        require(scenes[case["course"]] == g["scene"], "Scene changed")
        model = mj.MjModel.from_binary_path(str(root / (case["course"] + ".mjb")))
        state = mj.MjData(model)
        ids = [geometry(model, i) for i in (0, 1)]
        loader = root / "split"
        loader.mkdir()
        (loader / "g1_span_sim").symlink_to(BIN)
        rows = {}
        poses = {}
        for arm in spec["arms"]:
            row, d, pose = capture(root, loader, scenes, schedule, g, arm)
            first = measure.contact(model, state, ids, pose, d)
            require(row["wall"] == (first is not None), "Wall scoring mismatch")
            row["first"] = first
            if arm == "hexpire":
                anchor = first
            row["matched"] = measure.window(model, state, ids, pose, d, anchor)
            row["own"] = (
                measure.window(model, state, ids, pose, d, first)
                if first and first != anchor
                else None
            )
            rows[arm] = row
            poses[arm] = pose
            print(
                batch,
                arm,
                "wall",
                first["tick"] if first else None,
                "pass",
                row["passed"],
                "fall",
                row["fall"],
                "rx",
                row["rx"][:1],
                flush=True,
            )
        for a, r in rows.items():
            r["pose_change_ms"] = {
                b: measure.first_change(poses[a], poses[b]) for b in plan.ARMS[:2]
            }
        assets = {
            p.name: digest(p) for p in files if p.name in ("relay_s2.onnx", "meta.txt")
        }
    verify_sources(hashes)
    require(digest(BIN) == build["native"], "Executable changed")
    pr.save_once(receipt, build)
    pr.save_once(
        dest,
        dict(
            batch=batch,
            resources=preflight,
            assets=assets,
            scene=scenes[case["course"]],
            build=digest(plan.OUT / "build.json"),
            rows=rows,
        ),
    )
    print("Saved", dest, digest(dest))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("batch", choices=list(plan.CASES))
    args = cli.parse_args()
    with (native.WORK / "handoff.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args.batch)
