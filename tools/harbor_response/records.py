"""Trace layout and frozen inputs for paired SIL and 80 ms transfer windows."""

from pathlib import Path
import numpy as np

from tools.bridge_review import ROOT, digest, require, verify_sources
from tools.harbor_handoff.protocol import raw, save_once
from tools.harbor_next import protocol as old

HERE = Path(__file__).resolve().parent
OUT = ROOT / "review/g1-harbor-response"
DRIVE = OUT / "02-drive"
LOOP = OUT / "04-loop"
START = {"262": 2112, "267": 2202}
PAIRS = ("262-noop", "262-fast", "262-half", "267-noop", "267-half")
JOINTS = (
    "target velocity_target kp kd ff reported_tau position velocity reference passive "
    "demand limit clipped previous filter write dof motor"
).split()
STEPS = 40


def layout(matrix):
    require(
        matrix.shape == (120, 800) and np.isfinite(matrix).all(),
        "Incomplete numeric tape",
    )
    joints = matrix[:, 178:700].reshape(-1, 29, 18)
    return dict(
        meta=matrix[:, :8],
        q=matrix[:, 8:44],
        v=matrix[:, 44:79],
        warm=matrix[:, 79:114],
        ctrl=matrix[:, 114:143],
        load=matrix[:, 143:178],
        after_q=matrix[:, 700:736],
        after_v=matrix[:, 736:771],
        force=matrix[:, 771:],
        **{k: joints[:, :, i] for i, k in enumerate(JOINTS)},
    )


def design():
    refs = [old.OUT / (pair + ".json") for pair in PAIRS]
    refs.extend(
        [
            old.OUT / "audit.json",
            old.OUT / "protocol.json",
            old.plan.OUT / "protocol.json",
            old.plan.OUT / "build.json",
            old.plan.OUT / "262.json",
            old.plan.OUT / "267.json",
        ]
    )
    refs.extend(
        ROOT / f
        for f in (
            "cpp_deploy/src/mujoco_backend.cpp",
            "cpp_deploy/include/servo_stress.hpp",
            "tools/cadence_rt/dynamic.hpp",
            "tools/harbor_next/experiment.py",
            "tools/harbor_next/overlay.py",
        )
    )
    return dict(
        inputs={q.relative_to(ROOT).as_posix(): digest(q) for q in refs},
        pairs=list(PAIRS),
        actor="hexpire_s2",
        drive="nominal",
        source_ticks=[920, 1000],
        fork=900,
        transfer_starts=START,
        steps=STEPS,
        dt=0.002,
        play_half_width=0.002,
        motor_tau=0.004,
        joint_fields=JOINTS,
        metadata="tick packet sent_us source_us applied_seq estop child pre_time_s".split(),
        gate="No-op first for each geometry. Require historical scores, fixed clock, diagnostics without cost and physical hashes. Identify first loss of differential at each receiver stage; distinguish changed commands from changed motion.",
        transfer="Use exact native qpos, qvel and warm start at anchor. Replay ctrl and generalized passive load. Then allow feedback through the native C++ controller and nominal actuator with CPU Warp stepping. End at 80 ms; no episode score. Preserve model limits and report initial casting.",
        criteria="Use historical 0.01 rad/s as a diagnostic flag, not a hardware limit. Keep windows separate. Require paired input before feedback. Compare support, contacts, shutdown and peak angular velocity. No controller change.",
    )


def frozen():
    path = DRIVE / "protocol.json"
    s = raw(path)
    require(s == design(), "Changed plan")
    verify_sources(s["inputs"])
    return s


if __name__ == "__main__":
    save_once(DRIVE / "protocol.json", design())
    print(digest(DRIVE / "protocol.json"))
