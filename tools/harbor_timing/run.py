"""Serial data recovery with the exact existing wall binary and parent score."""

import argparse
import fcntl
import gzip
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import mujoco as mj
import numpy as np

from tools import arc_edge as geo
from tools.bridge_review import ROOT, digest, require, verify_sources
from tools.harbor_handoff.protocol import raw, save_once
from tools.harbor_timing import plan
from tools.harbor_wall import measure, run as wall


def geometry(model, state, ids, x):
    a, b, r, _, axis = geo.segments(model, state, ids)
    rear = np.min(np.minimum(a[:, 0], b[:, 0]) - r)
    pitch = math.degrees(math.atan2(axis[2], math.hypot(axis[0], axis[1])))
    return (
        round(float((rear - x) * 1000), 10),
        round(pitch, 11),
        round(float(axis[0]), 8),
    )


def observe(model, state, ids, poses, d, arm, g):
    geo.setup(model, state, poses[0])
    x = geo.edge(model, state, 2, -1)[0]
    require(abs(x - g["x_m"]) < 1e-10, "Wall face")
    for ms in range(g["from_ms"], g["to_ms"] + 1, 2):
        i = ms // 2 - 1
        geo.setup(model, state, poses[i + 1])
        row = dict(arm=arm, ms=ms)
        for k, foot in enumerate(("left", "right")):
            a, p, u = geometry(model, state, ids[k], x)
            tag = foot[0].upper()
            row.update(
                {
                    tag + "_x": a,
                    tag + "_pitch": p,
                    tag + "_forward": u,
                    tag + "_fz": float(d[foot + "_support_fz"][i]),
                    tag + "_wall": int(d[foot + "_wall"][i]),
                }
            )
        row["support"] = (
            "".join(v[0].upper() for v in measure.phase(d, i)["loaded"]) or "-"
        )
        yield row


def replay(batch):
    output = plan.OUT / (batch + ".csv.gz")
    receipt = plan.OUT / (batch + ".json")
    require(not output.exists() and not receipt.exists(), "Already collected")
    spec = plan.locked()
    g = spec["groups"][batch]
    base = raw(plan.wall.OUT / (batch + ".json"))
    old = raw(plan.wall.OUT / "protocol.json")["groups"][batch]
    build = raw(plan.wall.OUT / "build.json")
    require(
        mj.__version__ == build["mujoco"] and digest(wall.BIN) == spec["native"],
        "Different build",
    )
    sources = {
        p.relative_to(ROOT).as_posix(): digest(p)
        for p in (
            Path(__file__).resolve(),
            plan.HERE / "plan.py",
            plan.OUT / "protocol.json",
            plan.OUT / "events.csv",
        )
    }
    state0 = wall.native.check_resources()
    case = old["case"]
    schedule = wall.native.ev.pv.old.timings()
    data = []
    times = {}
    with TemporaryDirectory(dir="/dev/shm", prefix="harbor-timing-") as tmp:
        root = Path(tmp)
        _, files, scenes = wall.native.hc.ec.prepare(root, [(case, "s2")])
        require(
            scenes[case["course"]] == base["scene"]
            and {p.name: digest(p) for p in files if p.name in base["assets"]}
            == base["assets"],
            "Different assets",
        )
        loader = root / "observe"
        loader.mkdir()
        (loader / "g1_span_sim").symlink_to(wall.BIN)
        model = mj.MjModel.from_binary_path(str(root / (case["course"] + ".mjb")))
        state = mj.MjData(model)
        ids = [wall.geometry(model, k) for k in (0, 1)]
        for arm in plan.ARMS:
            r, d, poses = wall.capture(root, loader, scenes, schedule, old, arm)
            parent = base["rows"][arm]
            for k, v in r.items():
                if k not in (
                    "events",
                    "diag_sha256",
                    "predict_us_max",
                    "predict_over_2ms",
                ):
                    require(v == parent[k], "Mismatch " + arm + " " + k)
            require(
                [dict(e, solver_us=0) for e in r["events"]]
                == [dict(e, solver_us=0) for e in parent["events"]],
                "Planning changed",
            )
            if arm == "hwatch":
                watch = poses
            require(
                measure.first_change(watch, poses) == parent["pose_change_ms"]["hwatch"]
                and measure.contact(model, state, ids, poses, d) == parent["first"],
                "Contact drift",
            )
            times[arm] = [e["solver_us"] for e in r["events"]]
            data.extend(observe(model, state, ids, poses, d, arm, g))
            print(batch, arm, "verified", r["ticks"], flush=True)
    verify_sources(sources)
    require(digest(wall.BIN) == spec["native"], "Changed during capture")
    buf = plan.csv_bytes(data)
    with output.open("xb") as f:
        f.write(gzip.compress(buf, mtime=0))
    save_once(
        receipt,
        dict(
            batch=batch,
            resources=state0,
            sources=sources,
            solver_us=times,
            parent=digest(plan.wall.OUT / (batch + ".json")),
            native=spec["native"],
            frames=len(data),
            trace=digest(output),
        ),
    )
    print(digest(receipt))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("batch", choices=plan.BATCHES)
    args = cli.parse_args()
    with (wall.native.WORK / "handoff.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        replay(args.batch)
