"""One-step paired restart at the observed 267 mm ankle-velocity outlier."""

from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np

from tools.bridge_review import digest, require
from tools.harbor_handoff.protocol import raw, save_once
from tools.harbor_response import records as rec

OUT = rec.LOOP
PAIR = "267-half"
AT = 19


def geometry(m, ids, dist):
    right = m.body("robot/right_ankle_roll_link").id
    contact = []
    for (a, b), gap in zip(ids, dist, strict=True):
        if min(a, b) < 0:
            continue
        if right not in m.geom_bodyid[[a, b]]:
            continue
        contact.append([int(a), int(b), float(gap) * 1000])
    return sorted(contact)


def collect():
    import fcntl
    from tools.harbor_response import worker as w
    from tools.harbor_next import experiment as e

    dest = OUT / "restart.json"
    require(not dest.exists(), "Refuse repeat")
    meta = raw(OUT / (PAIR + ".json"))
    require(
        digest(OUT / (PAIR + ".npz")) == meta["sha256"]
        and digest(rec.DRIVE / (PAIR + ".npz")) == meta["reference"]
        and digest(rec.HERE / "worker.py") == meta["worker"],
        "Different probe",
    )
    case = raw(rec.old.plan.OUT / "protocol.json")["groups"]["267"]["case"]
    w.wp.config.quiet = True
    w.wp.init()
    w.wp.set_device("cpu")
    with (
        (e.native.WORK / "handoff.lock").open("a") as lock,
        TemporaryDirectory(dir="/dev/shm", prefix="g1-restart-") as work,
    ):
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        resources = e.native.check_resources()
        root = Path(work)
        _, _, scenes = e.native.hc.ec.prepare(root, [(case, "s2")])
        require(
            scenes[case["course"]] == raw(rec.old.plan.OUT / "267.json")["scene"],
            "Scene mismatch",
        )
        with (
            np.load(OUT / (PAIR + ".npz")) as tape,
            np.load(rec.DRIVE / (PAIR + ".npz")) as native,
        ):
            live = tape["child"][-40:]
            origin = native["child"][-40:]
            ref = rec.layout(native["child"])
            m, _ = w.prepare_model(
                root / (case["course"] + ".mjb"), meta["joint_names"], ref
            )
            wm = w.mw.put_model(m)
            idx = int(
                ref["dof"][0, meta["joint_names"].index("right_ankle_pitch_joint")]
            )
            state = {}
            # Reconstruct the actual Warp warm starts. The native sensor bridge's
            # qacc_warmstart cannot substitute for Warp's solver history.
            for label, z in (("open", origin), ("closed", live)):
                run = w.Integration(m, wm, z[0])
                for i in range(AT):
                    run.advance(z[i])
                pre = np.r_[
                    run.w.qpos.numpy()[0],
                    run.w.qvel.numpy()[0],
                    run.w.qacc_warmstart.numpy()[0],
                ]
                run.advance(z[AT])
                require(
                    np.array_equal(
                        np.array(run.steps), tape["child_" + label][: AT + 1]
                    ),
                    "Cannot reproduce history",
                )
                state[label] = pre
            state["native"] = origin[AT, 8:114].astype("<f4")
            probes = []
            for name, before in state.items():
                for control, z in (("open", origin), ("closed", live)):
                    frame = z[AT].copy()
                    frame[8:114] = before
                    frame[114:178] = frame[114:178].astype("<f4")
                    native_d = w.native_state(m, frame)
                    run = w.Integration(m, wm, frame)
                    require(
                        np.array_equal(run.initial, frame[8:114]), "Unequal input state"
                    )
                    w.mj.mj_step(m, native_d)
                    v = run.advance(frame)
                    count = int(run.w.nacon.numpy().ravel()[0])
                    c_hits = geometry(m, native_d.contact.geom, native_d.contact.dist)
                    w_hits = geometry(
                        m,
                        run.w.contact.geom.numpy()[:count],
                        run.w.contact.dist.numpy()[:count],
                    )
                    probes.append(
                        dict(
                            start=name,
                            inputs=control,
                            native_rad_s=float(native_d.qvel[idx]),
                            warp_rad_s=float(v[36 + idx]),
                            delta_rad_s=float(v[36 + idx] - native_d.qvel[idx]),
                            warp_vs_continuation=float(
                                v[36 + idx] - tape["child_" + control][AT, 36 + idx]
                            ),
                            native_right=c_hits,
                            warp_right=w_hits,
                        )
                    )
    result = dict(
        pair=PAIR,
        pre_ms=4442,
        post_ms=4444,
        local_step=20,
        resources=resources,
        source=digest(Path(__file__)),
        parent=digest(OUT / (PAIR + ".json")),
        joint="right_ankle_pitch_joint",
        scope="Post-hoc 2 ms paired restart. Native and Warp share rounded q, v, warm start and forces. Candidate contacts use two geometry IDs and signed distance in mm, not load.",
        probes=probes,
    )
    save_once(dest, result)
    for r in probes:
        print(
            r["start"],
            r["inputs"],
            r["delta_rad_s"],
            r["warp_vs_continuation"],
            len(r["native_right"]),
            len(r["warp_right"]),
        )


if __name__ == "__main__":
    collect()
