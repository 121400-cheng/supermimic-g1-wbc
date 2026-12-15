"""Kinematics-only fixtures. The estimators never see forces or post-step state."""

import io
from itertools import product
from pathlib import Path
import numpy as np

from tools.bridge_review import digest, require
from tools.harbor_edge import plan as p
from tools.harbor_edge.distance import capsule_box_gap
from tools.harbor_handoff.protocol import raw, save_once
from tools.harbor_response import records as rec

BACKENDS = ("native", "warp")
OFFSETS = tuple(range(-2, 3))


def poses(key):
    """Take just qpos. Warp open and closed starts come from the preceding tick."""
    sources = {}
    with np.load(p.BASE / (key + ".npz")) as tape:
        for side in ("normal", "child"):
            first = tape[side + "_init"][:36]
            seq = tape[side + "_closed"][:-1, :36]
            q = np.vstack((first, seq))
            require(
                np.array_equal(q, tape[side][-rec.STEPS :, 8:44].astype("<f4")),
                "Wrong pre-pose",
            )
            sources[side] = q
        if key == "267-half":
            with np.load(rec.DRIVE / (key + ".npz")) as original:
                starts = {
                    "open": tape["child_open"][p.AT - 1, :36],
                    "closed": sources["child"][p.AT],
                    "native": original["child"][p.AT - rec.STEPS, 8:44],
                }
            extra = []
            for name, offset in product(p.STARTS, OFFSETS):
                row = starts[name].astype("<f4")
                for _ in range(abs(offset)):
                    row[2] = np.nextafter(row[2], np.float32(offset))
                extra.append(row)
            sources["sweep"] = np.array(extra)
    return np.vstack(list(sources.values())).astype("<f4")


def gaps(geometry):
    # Rows are deck, then foot 34 and foot 35. Row fields are xyz, R, size.
    box = geometry[0]
    return np.array(
        [
            capsule_box_gap(
                g[:3],
                g[3:12].reshape(3, 3)[:, 2],
                g[13],
                g[12],
                box[:3],
                box[3:12].reshape(3, 3),
                box[12:15],
            )
            for g in geometry[1:]
        ]
    )


def geometry(xyz, rot, size):
    ix = [p.DECK, *p.FEET]
    return np.column_stack([xyz[ix], rot[ix].reshape(3, 9), size[ix]]).astype("<f8")


def collect(folder):
    import fcntl
    from tempfile import TemporaryDirectory
    from tools.harbor_next import experiment as e
    from tools.harbor_response import worker as w

    p.frozen()
    path = folder / "poses.npz"
    require(
        not path.exists() and not (folder / "poses.json").exists(), "Existing fixture"
    )
    groups = raw(rec.old.plan.OUT / "protocol.json")["groups"]
    cases = [(groups[k[:3]]["case"], "s2") for k in p.PAIRS]
    w.wp.config.quiet = True
    w.wp.init()
    w.wp.set_device("cpu")
    arrays = {}
    with (
        (e.native.WORK / "handoff.lock").open("a") as lock,
        TemporaryDirectory(dir="/dev/shm", prefix="g1-pose-") as tmp,
    ):
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        resources = e.native.check_resources()
        root = Path(tmp)
        _, _, scenes = e.native.hc.ec.prepare(root, cases)
        for key, (case, _) in zip(p.PAIRS, cases, strict=True):
            route = case["course"]
            meta = raw(p.BASE / (key + ".json"))
            require(
                scenes[route] == raw(rec.old.plan.OUT / (key[:3] + ".json"))["scene"]
                and w.mj.__version__ == meta["identity"]["mujoco"]
                and w.mw.__version__ == meta["warp"],
                "Wrong scene or backend",
            )
            with np.load(rec.DRIVE / (key + ".npz")) as f:
                m, _ = w.prepare_model(
                    root / (route + ".mjb"), meta["joint_names"], rec.layout(f["child"])
                )
            d = w.mj.MjData(m)
            wm = w.mw.put_model(m)
            wd = w.mw.put_data(m, d, nworld=1, nconmax=128, njmax=512)
            data = []
            for q in poses(key):
                d.qpos[:] = q
                wd.qpos.assign(np.ascontiguousarray(q[None, :]))
                w.mj.mj_fwdKinematics(m, d)
                w.mw.kinematics(wm, wd)
                w.wp.synchronize()
                data.append(
                    [
                        geometry(d.geom_xpos, d.geom_xmat, m.geom_size),
                        geometry(
                            wd.geom_xpos.numpy()[0],
                            wd.geom_xmat.numpy()[0],
                            wm.geom_size.numpy()[0],
                        ),
                    ]
                )
            arrays[key] = np.array(data)
            arrays[key + "_q"] = poses(key)
            print(key, arrays[key].shape, flush=True)
    buf = io.BytesIO()
    np.savez_compressed(buf, **arrays)
    folder.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as f:
        f.write(buf.getvalue())
    save_once(
        folder / "poses.json",
        dict(
            source=digest(Path(__file__)),
            protocol=digest(p.OUT / "protocol.json"),
            sha256=digest(path),
            resources=resources,
            backend_order=list(BACKENDS),
            geoms=[p.DECK, *p.FEET],
            fields="xyz, row-major local to world rotation, size",
            inputs="float32 qpos only, no integration",
        ),
    )


if __name__ == "__main__":
    import argparse

    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, default=p.OUT)
    collect(cli.parse_args().out)
