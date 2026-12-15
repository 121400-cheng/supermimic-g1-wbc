"""Matched short open-loop probes from Harbor poses. Linux CPU only."""

import io
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from tools.bridge_review import digest, require
from tools.harbor_handoff.protocol import raw, save_once
from tools.harbor_next import protocol as p
from tools.harbor_timing.plan import save_table

OUT = p.BASE / "05-transfer" / "harbor"
KEYS = ("267", "262")
ARMS = ("noop", "half")
N = 10


def compare(states, key, arm, anchor):
    a, b = states
    require(
        states.shape == (2, N + 1, 73) and np.isfinite(states).all(),
        "Incomplete states",
    )
    # qpos 36, qvel 35, max |control|, geometric contact buffer count
    require(
        np.array_equal(a[0, :71], b[0, :71]) and not states[:, :, 71].any(),
        "Input drift",
    )
    return [
        dict(
            gap_mm=key,
            arm="base" if arm == "noop" else arm,
            anchor_ms=2 * anchor,
            dt_ms=2 * i,
            root_mm=1000 * float(np.linalg.norm(x[:3] - y[:3])),
            max_joint_mrad=1000 * float(abs(x[7:36] - y[7:36]).max()),
            max_dq_rad_s=float(abs(x[42:71] - y[42:71]).max()),
            c_contacts=int(x[72]),
            warp_contacts=int(y[72]),
        )
        for i, (x, y) in enumerate(zip(a, b))
        if i
    ]


def probe(m, wm, pose, anchor):
    import mujoco as mj
    import mujoco_warp as mw
    import warp as wp

    d = mj.MjData(m)
    d.qpos[:] = pose[anchor, 1:]
    mj.mj_differentiatePos(m, d.qvel, 0.002, pose[anchor - 1, 1:], pose[anchor, 1:])
    w = mw.put_data(m, d, nworld=1, nconmax=128, njmax=512)
    # Same representable initial state. No drives, historical torques or policies.
    d.qpos[:] = w.qpos.numpy()[0]
    d.qvel[:] = w.qvel.numpy()[0]
    output = []
    for i in range(N + 1):
        if i:
            mj.mj_step(m, d)
            mw.step(wm, w)
            wp.synchronize()
        count = int(w.nacon.numpy().ravel()[0])
        require(count < 128 and d.ncon < 128, "Contact capacity")
        output.append(
            [
                np.r_[d.qpos, d.qvel, max(abs(d.ctrl)), d.ncon],
                np.r_[
                    w.qpos.numpy()[0],
                    w.qvel.numpy()[0],
                    abs(w.ctrl.numpy()).max(),
                    count,
                ],
            ]
        )
    return np.array(output).transpose((1, 0, 2))


def run():
    import mujoco as mj
    import mujoco_warp as mw
    import warp as wp
    from tools.harbor_wall import run as wall
    from tools.harbor_fork.run import sha

    require(not (OUT / "raw.npz").exists(), "Already captured")
    wp.config.quiet = True
    wp.init()
    wp.set_device("cpu")
    spec = wall.plan.locked()
    preflight = wall.native.check_resources()
    results = {}
    inputs = {}
    for key in KEYS:
        g = spec["groups"][key]
        case = g["case"]
        with TemporaryDirectory(dir="/dev/shm", prefix="harbor-dual-") as tmp:
            root = Path(tmp)
            _, _, scenes = wall.native.hc.ec.prepare(root, [(case, "s2")])
            require(scenes[case["course"]] == g["scene"], "Changed scene")
            m = mj.MjModel.from_binary_path(str(root / (case["course"] + ".mjb")))
            require(
                m.nq == 36
                and m.nv == 35
                and m.nu == 29
                and abs(m.opt.timestep - 0.002) < 1e-10,
                "Wrong model",
            )
            wm = mw.put_model(m)
            pair = [raw(p.OUT / f"{key}-{a}.json") for a in ARMS]
            anchor = min(i for r in pair for i in r["child"]["walls"]) + 1 - 5
            for arm, r in zip(ARMS, pair, strict=True):
                path = p.OUT / r["trace"]
                require(digest(path) == r["sha256"], "Changed trajectory")
                with np.load(path, allow_pickle=False) as f:
                    pose = f["pose"]
                name = key + "_" + arm
                inputs[name] = dict(anchor=anchor, sha256=r["sha256"], source=path.name)
                results[name] = probe(m, wm, pose, anchor)
                print(
                    key,
                    arm,
                    "peak",
                    max(
                        x["max_dq_rad_s"]
                        for x in compare(results[name], key, arm, anchor)
                    ),
                    flush=True,
                )
    buf = io.BytesIO()
    np.savez_compressed(buf, **results)
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "raw.npz").open("xb") as f:
        f.write(buf.getvalue())
    save_once(
        OUT / "receipt.json",
        dict(
            inputs=inputs,
            archive=sha(buf.getvalue()),
            preflight=preflight,
            source=digest(Path(__file__)),
            mujoco=mj.__version__,
            warp_mujoco=mw.__version__,
            scope="Ten 2 ms zero-control steps. Finite-difference velocities, fresh warm start. CPU native vs Warp on the same model; not a policy replay.",
        ),
    )


def verify():
    receipt = raw(OUT / "receipt.json")
    path = OUT / "raw.npz"
    require(
        digest(path) == receipt["archive"]
        and digest(Path(__file__)) == receipt["source"],
        "Probe drift",
    )
    rows = []
    with np.load(path, allow_pickle=False) as f:
        for key in KEYS:
            for arm in ARMS:
                name = key + "_" + arm
                inp = receipt["inputs"][name]
                require(digest(p.OUT / inp["source"]) == inp["sha256"], "Trace changed")
                rows.extend(compare(f[name], key, arm, inp["anchor"]))
    return rows


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collect", action="store_true")
    if parser.parse_args().collect:
        run()
    save_table(OUT / "steps.csv", verify())
