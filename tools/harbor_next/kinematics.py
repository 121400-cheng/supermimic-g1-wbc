"""Post-processing only. Compute G1 centroidal quantities from the retained qpos."""

import io
from pathlib import Path
from tempfile import TemporaryDirectory

import mujoco as mj
import numpy as np

from tools import arc_edge as geo
from tools.bridge_review import digest, require
from tools.harbor_handoff.protocol import raw, save_once
from tools.harbor_next import protocol as p
from tools.harbor_wall import run as wall
from tools.harbor_fork.run import sha


def feet(m, d, ids, edge):
    x, top, y, extent = edge
    result = []
    for foot in ids:
        a, b, r, _, axis = geo.segments(m, d, foot)
        require(
            np.all(np.maximum(abs(a[:, 1] - y), abs(b[:, 1] - y)) + r < extent),
            "Outside wall width",
        )
        z = [geo.vertical(u, v, h, x) for u, v, h in zip(a, b, r, strict=True)]
        sliced = [(w - top) * 1000 for w in z if w is not None]
        rear = (np.minimum(a[:, 0], b[:, 0]) - r).min() - x
        result.extend(
            (
                rear * 1000,
                np.degrees(np.arctan2(axis[2], np.hypot(*axis[:2]))),
                1000 * (np.minimum(a[:, 2], b[:, 2]) - r - top).min(),
                min(sliced, default=np.nan),
            )
        )
    return result


def reconstruct(model, ids, pose, stop):
    d = mj.MjData(model)
    root = int(model.jnt_bodyid[0])
    require(
        model.nq == 36
        and model.nv == 35
        and model.jnt_type[0] == mj.mjtJoint.mjJNT_FREE
        and abs(model.opt.timestep - 0.002) < 1e-12
        and model.body_subtreemass[root] > 0,
        "Wrong G1 topology",
    )
    geo.setup(model, d, pose[p.EDGE])
    edge = geo.edge(model, d, 2, -1)
    values = []
    for i in range(p.EDGE, stop + 1):
        d.qpos[:] = pose[i, 1:]
        mj.mj_differentiatePos(model, d.qvel, 0.002, pose[i - 1, 1:], d.qpos)
        mj.mj_fwdPosition(model, d)
        mj.mj_comVel(model, d)
        mj.mj_subtreeVel(model, d)
        geom = feet(model, d, ids, edge)
        row = [
            *d.subtree_com[root],
            *d.subtree_linvel[root],
            *d.subtree_angmom[root],
            d.qpos[2],
            *geom,
        ]
        # Half-step is purely geometric interpolation on the joint manifold.
        # No integration of forces, contact state or hidden solver caches.
        if i > p.EDGE and min(abs(geom[0]), abs(geom[4])) < 400:
            q = pose[i - 1, 1:].copy()
            mj.mj_integratePos(model, q, d.qvel, 0.001)
            d.qpos[:] = q
            mj.mj_fwdPosition(model, d)
            half = feet(model, d, ids, edge)
            row.extend((half[3], half[7]))
        else:
            row.extend((np.nan, np.nan))
        values.append(row)
    data = np.array(values, dtype="<f8")
    require(
        np.isfinite(data[:, [i for i in range(18) if i not in (13, 17)]]).all(),
        "Nonfinite state",
    )
    return data, float(edge[0])


def run():
    spec = p.locked()
    version = raw(p.plan.OUT / "build.json")["mujoco"]
    require(mj.__version__ == version, "MuJoCo drift")
    p.DYNAMICS.mkdir(exist_ok=True)
    for key in p.GROUPS:
        receipt = p.DYNAMICS / (key + ".json")
        dest = p.DYNAMICS / (key + ".npz")
        if receipt.exists():
            saved = raw(receipt)
            require(
                digest(dest) == saved["sha256"]
                and saved["source"] == digest(Path(__file__)),
                "Existing file drift",
            )
            continue
        require(not dest.exists(), "Unverified data")
        case = p.plan.locked()["groups"][key]["case"]
        require(case["seed"] == spec["cases"][key]["seed"], "Wrong seed")
        old = raw(p.plan.OUT / (key + ".json"))
        with TemporaryDirectory(dir="/dev/shm", prefix="g1-kin-") as tmp:
            root = Path(tmp)
            _, assets, scenes = wall.native.hc.ec.prepare(root, [(case, "s2")])
            require(
                scenes[case["course"]] == old["scene"]
                and {f.name: digest(f) for f in assets if f.name in old["assets"]}
                == old["assets"],
                "Scene drift",
            )
            model = mj.MjModel.from_binary_path(str(root / (case["course"] + ".mjb")))
            ids = [wall.geometry(model, i) for i in (0, 1)]
            inputs = {}
            results = {}
            for arm in p.ARMS:
                rec = p.OUT / f"{key}-{arm}.json"
                r = raw(rec)
                path = p.OUT / r["trace"]
                require(digest(path) == r["sha256"], "Invalid input")
                with np.load(path, allow_pickle=False) as f:
                    pose = f["pose"]
                require(
                    sha(pose.tobytes()) == r["child"]["score"]["pose_sha256"],
                    "Pose drift",
                )
                # Stop at the last sample strictly before first positive wall.
                stop = min([len(pose) - 1, 2800, *r["child"]["walls"]])
                values, edge = reconstruct(model, ids, pose, stop)
                inputs[arm] = digest(rec)
                results[arm] = values
            buf = io.BytesIO()
            np.savez_compressed(buf, **results)
        with dest.open("xb") as f:
            f.write(buf.getvalue())
        save_once(
            receipt,
            dict(
                key=key,
                source=digest(Path(__file__)),
                inputs=inputs,
                mujoco=version,
                start_ms=2 * p.EDGE,
                edge_x_m=edge,
                sha256=digest(dest),
                fields="cx cy cz vx vy vz hx hy hz pelvis_z L_rear L_pitch L_sole L_slice R_rear R_pitch R_sole R_slice mid_L_slice mid_R_slice".split(),
                units="SI centroidal states, angular momentum kg m^2/s, foot lengths mm and pitch deg. NaN slice = no intersection or no sample.",
            ),
        )
        print(key, edge, [len(z) for z in results.values()], flush=True)


if __name__ == "__main__":
    run()
