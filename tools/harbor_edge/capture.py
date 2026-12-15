"""CPU-only one-step contact audit, using immutable Harbor input tapes."""

from copy import copy
import fcntl
from hashlib import sha256
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
from tools.bridge_review import require, digest
from tools.harbor_edge import plan as p
from tools.harbor_edge.distance import capsule_box_gap
from tools.harbor_handoff.protocol import raw, save_once
from tools.harbor_next import experiment as e
from tools.harbor_response import records as rec, worker as w


def signature(vector):
    return sha256(np.asarray(vector, dtype="<f8").tobytes()).hexdigest()


def filtered(m, sham):
    """Both marked geoms still collide with every ordinary 1/1 geom."""

    def eligibility(model):
        c = model.geom_contype[:, None] & model.geom_conaffinity[None, :]
        return np.triu((c | c.T) != 0, k=1)

    changed = copy(m)
    before = eligibility(m)
    changed.geom_contype[[p.TARGET, p.DECK]] = 2
    if sham:
        changed.geom_conaffinity[p.DECK] |= 2
    expected = before.copy()
    expected[p.DECK, p.TARGET] = sham
    require(
        np.array_equal(expected, eligibility(changed))
        and before[p.DECK, p.TARGET]
        and np.array_equal(eligibility(m), before),
        "Collision filter leaked",
    )
    return changed


def model_check(m):
    require(
        m.npair == 0
        and m.opt.cone == w.mj.mjtCone.mjCONE_PYRAMIDAL
        and m.opt.integrator == w.mj.mjtIntegrator.mjINT_EULER
        and m.geom(p.DECK).name == "gap_deck_2"
        and m.geom_type[p.DECK] == w.mj.mjtGeom.mjGEOM_BOX
        and all(
            m.geom_type[i] == w.mj.mjtGeom.mjGEOM_CAPSULE
            and m.geom_bodyid[i] == m.body("robot/right_ankle_roll_link").id
            for i in p.FEET
        )
        and all(m.geom_margin[i] == m.geom_gap[i] == 0 for i in (p.DECK, *p.FEET)),
        "Unexpected geometry or constraint encoding",
    )


def snapshot(engine):
    return np.concatenate(
        [getattr(engine.w, k).numpy()[0] for k in ("qpos", "qvel", "qacc_warmstart")]
    )


def warp_forces(engine):
    d = engine.w
    n = int(d.nacon.numpy()[0])
    ne = int(d.nefc.numpy()[0])
    require(
        0 <= n < 128 and 0 <= ne < 512 and not d.contact.worldid.numpy()[:n].any(),
        "Warp row cap/world",
    )
    if n == 0:
        return 0, ne, []
    ids = w.wp.array(np.arange(n, dtype=np.int32), dtype=w.wp.int32)
    forces = w.wp.zeros(n, dtype=w.wp.spatial_vector)
    w.mw.contact_force(engine.wm, d, ids, False, forces)
    w.wp.synchronize()
    return n, ne, forces.numpy()[:, 0]


def measurement(m, d, engine=None):
    warp = engine is not None
    if warp:
        n, ne, fn = warp_forces(engine)
        ids = d.efc.id.numpy()[0]
        values = d.efc.force.numpy()[0]
        pos = d.geom_xpos.numpy()[0]
        rotation = d.geom_xmat.numpy()[0]
        size = engine.wm.geom_size.numpy()[0]
    else:
        n, ne = int(d.ncon), int(d.nefc)
        ids, values = d.efc_id, d.efc_force
        pos, rotation, size = d.geom_xpos, d.geom_xmat.reshape(-1, 3, 3), m.geom_size

    def arr(field):
        x = getattr(d.contact, field)
        return x.numpy()[:n] if warp else x

    pairs, dist, xyz, dim, frame, addr = map(
        arr, ("geom", "dist", "pos", "dim", "frame", "efc_address")
    )
    other = []
    hits = []
    for i, (g0, g1) in enumerate(pairs):
        pair = sorted((int(g0), int(g1)))
        normal = frame[i].reshape(3, 3)[0]
        if pair != [p.DECK, p.TARGET]:
            other.append(
                [int(g0), int(g1), float(dist[i]), *xyz[i].tolist(), *normal.tolist()]
            )
        if pair[0] != p.DECK or pair[1] not in p.FEET:
            continue
        if warp:
            adr = int(addr[i, 0])
            force = float(fn[i])
            require(d.contact.adhesion.numpy()[i] == 0, "Unexpected adhesion")
        else:
            adr = int(addr[i])
            buf = np.zeros(6)
            w.mj.mj_contactForce(m, d, i, buf)
            force = float(buf[0])
        count = 1 if dim[i] == 1 else 2 * (int(dim[i]) - 1)
        if adr >= 0:
            require(
                adr + count <= ne and np.all(ids[adr : adr + count] == i),
                "Wrong constraint rows",
            )
            rows = values[adr : adr + count].tolist()
        else:
            rows = []
        require(
            np.isclose(sum(rows), force, rtol=2e-6, atol=1e-7),
            "Force decoder disagreement",
        )
        hits.append(
            dict(
                geoms=[int(g0), int(g1)],
                pos_m=xyz[i].tolist(),
                foot_normal=(normal if g0 == p.DECK else -normal).tolist(),
                dist_m=float(dist[i]),
                adr=adr,
                dim=int(dim[i]),
                row_n=rows,
                normal_n=force,
                impulse_ns=force * p.DT,
            )
        )
    k = p.DECK
    gaps = [
        capsule_box_gap(
            pos[i],
            rotation[i, :, 2],
            size[i, 1],
            size[i, 0],
            pos[k],
            rotation[k],
            size[k],
        )
        for i in p.FEET
    ]
    return dict(ncon=n, nefc=ne, others=signature(sorted(other)), gap_m=gaps, hits=hits)


def measure_step(m, engine, frame, dofs, ankle):
    require(np.array_equal(snapshot(engine), frame[8:114]), "Warp initial state")
    d = w.native_state(m, frame)
    w.mj.mj_step(m, d)
    result = engine.advance(frame)
    # Forwarding here would erase the contact data that produced this velocity.
    delta = result[36 + dofs] - d.qvel[dofs]
    peak = int(np.argmax(abs(delta)))
    a = measurement(m, d)
    b = measurement(m, engine.w, engine)
    for record, vel, state in [
        (a, d.qvel, np.r_[d.qpos, d.qvel]),
        (b, result[36:], result),
    ]:
        record.update(ankle_rad_s=float(vel[ankle]), post=signature(state))
    return dict(
        tick=int(frame[0]),
        state=signature(frame[8:114]),
        input=signature(frame[114:178]),
        z_m=float(frame[10]),
        native=a,
        warp=b,
        worst_index=peak,
        peak_rad_s=float(abs(delta[peak])),
    )


def initial_state(m, wm, tape, original):
    sources = dict(
        open=original["child"][-rec.STEPS :], closed=tape["child"][-rec.STEPS :]
    )
    states = {}
    for label, frames in sources.items():
        x = w.Integration(m, wm, frames[0])
        for i in range(p.AT):
            x.advance(frames[i])
        states[label] = snapshot(x)
        x.advance(frames[p.AT])
        require(
            np.array_equal(x.steps, tape["child_" + label][: p.AT + 1]),
            "Prefix mismatch",
        )
    states["native"] = sources["open"][p.AT, 8:114].astype("<f4")
    return sources, states


def paired(m, wm, tape, original, dofs, ankle):
    sources, states = initial_state(m, wm, tape, original)
    previous = {
        (r["start"], r["inputs"]): r for r in raw(p.BASE / "restart.json")["probes"]
    }
    rows = []
    for variant, ulps in p.VARIANTS.items():
        model, backend = m, wm
        if variant in ("sham", "omit34"):
            model = filtered(m, variant == "sham")
            backend = w.mw.put_model(model)
        for start, before in states.items():
            for inputs, frames in sources.items():
                frame = frames[p.AT].copy()
                frame[8:114] = before
                frame[114:178] = frame[114:178].astype("<f4")
                for _ in range(abs(ulps)):
                    frame[10] = np.nextafter(np.float32(frame[10]), np.float32(ulps))
                engine = w.Integration(model, backend, frame)
                row = measure_step(model, engine, frame, dofs, ankle)
                if variant == "original":
                    ref = previous[start, inputs]
                    for key in ("native", "warp"):
                        require(
                            row[key]["ankle_rad_s"] == ref[key + "_rad_s"],
                            "Original restart drift",
                        )
                rows.append(dict(variant=variant, start=start, inputs=inputs, **row))
        print("Restart", variant, len(rows), flush=True)
    return rows


def windows(m, wm, tape, dofs, ankle, pair):
    rows = []
    for side in ("normal", "child"):
        frames = tape[side][-rec.STEPS :]
        engine = w.Integration(m, wm, frames[0])
        for step, record in enumerate(frames):
            frame = record.copy()
            frame[8:114] = snapshot(engine)
            frame[114:178] = record[114:178].astype("<f4")
            row = measure_step(m, engine, frame, dofs, ankle)
            require(
                np.array_equal(engine.steps[-1], tape[side + "_closed"][step]),
                "Warp continuation drift",
            )
            rows.append(dict(pair=pair, side=side, **row))
        print("Verified", pair, side, len(frames), flush=True)
    return rows


def capture(dest):
    p.frozen()
    require(not dest.exists(), "Existing evidence")
    w.wp.config.quiet = True
    w.wp.init()
    w.wp.set_device("cpu")
    versions = dict(
        mujoco=w.mj.__version__,
        mujoco_warp=w.mw.__version__,
        warp=w.wp.__version__,
        numpy=np.__version__,
        python=sys.version.split()[0],
    )
    scan = []
    group = raw(rec.old.plan.OUT / "protocol.json")["groups"]
    cases = [(group[key[:3]]["case"], "s2") for key in p.PAIRS]
    with (
        (e.native.WORK / "handoff.lock").open("a") as lock,
        TemporaryDirectory(dir="/dev/shm", prefix="g1-edge-") as tmp,
    ):
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        resources = e.native.check_resources()
        root = Path(tmp)
        _, _, scenes = e.native.hc.ec.prepare(root, cases)
        for pair, (case, _) in zip(p.PAIRS, cases, strict=True):
            meta = raw(p.BASE / (pair + ".json"))
            course = case["course"]
            require(
                scenes[course] == raw(rec.old.plan.OUT / (pair[:3] + ".json"))["scene"]
                and versions["mujoco"] == meta["identity"]["mujoco"]
                and versions["mujoco_warp"] == meta["warp"],
                "Model drift",
            )
            with (
                np.load(p.BASE / (pair + ".npz")) as tape,
                np.load(rec.DRIVE / (pair + ".npz")) as original,
            ):
                ref = rec.layout(original["child"])
                m, _ = w.prepare_model(
                    root / (course + ".mjb"), meta["joint_names"], ref
                )
                model_check(m)
                wm = w.mw.put_model(m)
                dofs = ref["dof"][0].astype(int)
                ankle = dofs[meta["joint_names"].index(p.JOINT)]
                if pair == "267-half":
                    probes = paired(m, wm, tape, original, dofs, ankle)
                scan.extend(windows(m, wm, tape, dofs, ankle, pair))
    save_once(
        dest,
        dict(
            protocol=digest(p.OUT / "protocol.json"),
            device="cpu",
            sources={
                s: digest(p.HERE / s) for s in ("plan.py", "capture.py", "distance.py")
            },
            versions=versions,
            resources=resources,
            probes=probes,
            scan=scan,
        ),
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=p.OUT / "capture.json")
    capture(parser.parse_args().out)
