"""Local CPU Warp integration, with native sensing, feedback, transport and drives."""

from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import socket
import struct
import subprocess
import time

import mujoco as mj
import mujoco_warp as mw
import numpy as np
import warp as wp

from tools.bridge_review import require, digest
from tools.harbor_response import records as rec


def prepare_model(path, names, reference):
    m = mj.MjModel.from_binary_path(str(path))
    require(
        m.nq == 36
        and m.nv == 35
        and m.nu == 29
        and not m.na
        and not m.nplugin
        and not m.nmocap
        and abs(m.opt.timestep - 0.002) < 1e-12,
        "Unexpected G1 dynamics",
    )
    for i, name in enumerate(names):
        j = int(reference["motor"][0, i])
        q = int(m.actuator_trnid[j, 0])
        require(
            m.joint(q).name.split("/")[-1] == name
            and m.actuator(j).name.split("/")[-1] == name
            and m.jnt_dofadr[q] == reference["dof"][0, i]
            and m.actuator_gear[j, 0] == 1
            and m.actuator_forcelimited[j]
            and abs(m.actuator_forcerange[j, 1] - reference["limit"][0, i]) < 1e-4
            and m.actuator_gainprm[j, 0] > 0
            and m.actuator_biasprm[j, 0] == 0
            and abs(m.actuator_gainprm[j, 0] + m.actuator_biasprm[j, 1]) < 1e-6,
            "Transmission drift",
        )
    gains = m.actuator_gainprm[:, 0].copy()
    # Mirror MuJoCoBackend's constructor, before instantiating either engine.
    m.actuator_gainprm[:, 0] = 1
    m.actuator_biasprm[:, 1:3] = 0
    m.actuator_ctrllimited[:] = 0
    return m, gains


def native_state(m, frame):
    d = mj.MjData(m)
    d.time = frame[7]
    d.qpos[:] = frame[8:44]
    d.qvel[:] = frame[44:79]
    d.qacc_warmstart[:] = frame[79:114]
    d.ctrl[:] = frame[114:143]
    d.qfrc_applied[:] = frame[143:178]
    return d


def native_replay(m, frames):
    d = native_state(m, frames[0])
    out = []
    for r in frames:
        d.ctrl[:] = r[114:143]
        d.qfrc_applied[:] = r[143:178]
        mj.mj_step(m, d)
        mj.mj_forward(m, d)
        out.append(np.r_[d.qpos, d.qvel, d.actuator_force])
    return np.array(out)


class Integration:
    def __init__(self, m, wm, frame):
        self.wm = wm
        self.w = mw.put_data(
            m, native_state(m, frame), nworld=1, nconmax=128, njmax=512
        )
        self.initial = np.r_[
            self.w.qpos.numpy()[0],
            self.w.qvel.numpy()[0],
            self.w.qacc_warmstart.numpy()[0],
        ]
        self.steps = []

    def advance(self, r):
        w = self.w
        ctrl = np.ascontiguousarray(r[114:143][None, :], dtype=np.float32)
        loads = np.ascontiguousarray(r[143:178][None, :], dtype=np.float32)
        w.ctrl.assign(ctrl)
        w.qfrc_applied.assign(loads)
        mw.step(self.wm, w)
        wp.synchronize()
        require(
            int(w.nacon.numpy().ravel()[0]) < 128
            and np.array_equal(w.ctrl.numpy(), ctrl)
            and np.array_equal(w.qfrc_applied.numpy(), loads),
            "Warp contact cap or changed input",
        )
        state = np.r_[w.qpos.numpy()[0], w.qvel.numpy()[0]].astype("<f8")
        require(np.isfinite(state).all(), "Nonfinite Warp state")
        self.steps.append(
            np.r_[
                state,
                ctrl[0],
                loads[0],
                w.actuator_force.numpy()[0],
                w.nacon.numpy().ravel()[0],
            ]
        )
        return state


def serve(sock, future, m, wm, start, payload):
    limit = time.monotonic() + 105
    sock.settimeout(0.5)
    for side in ("child", "normal"):
        while True:
            try:
                conn, _ = sock.accept()
                break
            except socket.timeout:
                if future.done():
                    future.result()
                    raise RuntimeError("Missing controller")
                require(time.monotonic() < limit, "No physics request")
        with conn:
            require(
                struct.unpack(
                    "3i", conn.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, 12)
                )[1]
                == os.getuid(),
                "Unexpected local user",
            )
            conn.settimeout(30)
            last = None
            for i in range(rec.STEPS):
                data = conn.recv(178 * 8, socket.MSG_WAITALL)
                require(len(data) == 178 * 8, "Missing or truncated controller input")
                r = np.frombuffer(data, "<f8")
                require(
                    r[0] == i + start
                    and r[6] == (side == "child")
                    and np.isfinite(r).all(),
                    "Unpaired request",
                )
                if not i:
                    engine = Integration(m, wm, r)
                    require(
                        np.array_equal(engine.initial, payload[side + "_init"]),
                        "Initial state drift",
                    )
                else:
                    require(
                        np.array_equal(r[8:79], last),
                        "Controller did not consume returned state",
                    )
                last = engine.advance(r)
                conn.sendall(np.r_[r[0], last].astype("<f8").tobytes())
        payload[side + "_closed"] = np.array(engine.steps)


def window(root, case, start):
    # Execute the original CLI. A deliberately truncated experiment has no route score.
    from tools.harbor_next import experiment as e
    from tools.harbor_handoff.protocol import raw

    parent = root / e.ACTOR

    def files(folder):
        return {k: folder / (case["case"] + ext) for k, ext in e.SIM.FILES.items()}

    f = files(parent)
    require(not case["timed"] and not case["dynamic"], "Wrong schedule")
    cmd = [
        root / "isolated/g1_span_sim",
        root / (case["course"] + ".mjb"),
        root / "relay_s2.onnx",
        root / "meta.txt",
        str(case["duration_s"]),
        str(case["speed_cm_s"] / 100),
        "0",
        "0",
        "0.73",
        f["csv"],
        *case["flags"],
        "--response",
        "hexpire@" + str(case["budget_ms"]),
        "--diagnostics",
        f["diag"],
        "--pose-log",
        f["pose"],
        "--servo-report",
        f["servo_file"],
        "--drive-profile",
        "nominal",
        "--drive-report",
        f["drive_file"],
    ]
    proc = subprocess.run(cmd, timeout=125, capture_output=True, text=True)
    if proc.returncode:
        raise RuntimeError(proc.stderr[-1600:])
    result = {}
    keys = "t survived stop left_support_fz right_support_fz left_wall right_wall pelvis_tilt_deg torso_tilt_deg".split()
    for label, folder in (("normal", parent), ("child", parent / "child")):
        paths = files(folder)
        rows = e.native.ac.columns(paths["csv"].read_bytes(), keys)
        ticks = start + rec.STEPS
        require(
            len(rows["t"]) == ticks
            and np.allclose(
                rows["t"], (1 + np.arange(ticks)) * 0.002, atol=1e-8, rtol=0
            )
            and paths["pose"].stat().st_size == 296 * (ticks + 1),
            "Wrong window end",
        )
        drive = raw(paths["drive_file"])
        require(
            drive["joint_ticks"] == 29 * ticks
            and drive["profile"] == "nominal"
            and not drive["invalid_inputs"]
            and drive["peak_output_ratio"] <= 1.000001,
            "Drive violation",
        )
        e.SIM.check_servo(
            raw(paths["servo_file"]), "combined", ticks, bool(rows["stop"][-1])
        )
        result[label + "_telemetry"] = np.stack(
            [rows[k][start - 6 :] for k in keys], axis=1
        )
    return result


def run(root, case, pair, names, _full_episode):
    wp.config.quiet = True
    wp.init()
    wp.set_device("cpu")
    start = rec.START[pair[:3]]
    path = rec.DRIVE / f"{pair}.npz"
    output = {}
    with np.load(path, allow_pickle=False) as f:
        m, gains = prepare_model(
            root / (case["course"] + ".mjb"), names, rec.layout(f["normal"])
        )
        wm = mw.put_model(m)
        for side in ("normal", "child"):
            frames = f[side][-rec.STEPS :]
            output[side + "_native"] = native_replay(m, frames)
            engine = Integration(m, wm, frames[0])
            for frame in frames:
                engine.advance(frame)
            output[side + "_open"] = np.array(engine.steps)
            output[side + "_init"] = engine.initial
            print(
                side,
                "native replay peak",
                abs(output[side + "_native"] - frames[:, 700:]).max(),
                flush=True,
            )
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
        addr = str(root / "local.sock")
        sock.bind(addr)
        sock.listen(1)
        os.environ["HARBOR_LOCAL_PHYSICS"] = addr
        with ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(window, root, case, start)
            serve(sock, future, m, wm, start, output)
            output.update(future.result())
    return dict(
        worker=digest(Path(__file__)),
        reference=digest(path),
        warp=mw.__version__,
        original_gain_range=[float(gains.min()), float(gains.max())],
        device="cpu",
        scope="80 ms. Two independent Warp states per branch. Native C++ sensor refresh, feedback, drives; nominal model only.",
    ), output
