"""Compare Span and Arc on development and independent swing-drive fixtures."""

from __future__ import annotations
import itertools
import io
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from tools import arc_inverse as arc
from tools.arc_inverse import ROOT, check, digest

REPORT = ROOT / "review/g1-span/drive.json"
HEADER = ROOT / "tools/span_rt/drive.hpp"
PROBE = ROOT / "tools/span_drive.cpp"
SHAPES = {
    "forward": np.array([-0.023, 0.055, -0.035]),
    "rear": np.array([-0.035, 0.055, 0.028]),
}
EXTRA_SHAPES = {
    "tip": np.array([-0.028, 0.052, -0.043]),
    "heel": np.array([-0.024, 0.044, 0.033]),
    "small": np.array([-0.009, 0.017, -0.006]),
}
MODES = ("position", "inverse", "drive")
HELD_RISES = (54, 68, 90)
HELD_POSES = ((-0.50, 0.56, -0.20), (-0.85, 1.08, -0.43))
# Input units are recorded with the report. Decode the send-time schedule
# before every trial. Only the firmware fixture sees packet arrival order.
PROFILES = {
    "ideal": (0, 0, 0, 1.0, 0.0, 0.0),
    "nominal": (4, 4, 0, 1.0, 0.0, 0.0025),
    "dynamic": (4, 4, 1, 1.0, 0.0, 0.0025),
    "heavy_late": (4, 6, 1, 1.30, 0.25, 0.00375),
    "light_early": (4, 2, 1, 0.75, 0.04, 0.00125),
}
PROFILES = {
    k: (*v, 2.0 if v[0] else 0.0, 4.0 if v[0] else 0.0) for k, v in PROFILES.items()
}
EXTRA = {
    "step_up": (3, (2, 7), 1, 1.16, 0.18, 0.003, 1.5, 5.5),
    "step_down": (5, (7, 2), 1, 0.9, 0.11, 0.002, 2.5, 3.0),
    "jitter": (4, (3, 7, 5, 2, 3, 6, 4, 5, 3), 1, 1.08, 0.15, 0.00275, 2.0, 4.5),
    "high_play": (6, 5, 1, 1.35, 0.33, 0.004, 3.5, 6.0),
}
RISES = (50, 72, 94)


def schedule(label, length, rise):
    delivery = (PROFILES | EXTRA)[label][1]
    if label.startswith("step_"):
        return np.where(np.arange(length) * 2 < rise + 12, *delivery)
    return np.resize(np.asarray(delivery), length)


def received(delay):
    arrivals = np.arange(len(delay)) + delay
    # Independent exhaustive reconstruction of the last available send.
    return np.array(
        [
            np.max(np.flatnonzero(arrivals <= tick), initial=0)
            for tick in range(len(delay))
        ]
    )


def held_geometry():
    import mujoco as mj

    check(
        digest(arc.SCENE) == arc.SCENE_SHA and digest(arc.META) == arc.META_SHA,
        "G1 source changed",
    )
    m = mj.MjModel.from_binary_path(str(arc.SCENE))
    d = mj.MjData(m)
    meta = dict(s.split("=") for s in arc.META.read_text().splitlines())
    names = ["robot/" + name for name in meta["joint_names"].split(",")]
    for name, angle in zip(names, meta["default_joint_pos"].split(","), strict=True):
        d.joint(name).qpos[0] = float(angle)
    axes = [names[a + 6] for a in arc.AXES]
    idx = [int(m.joint(name).dofadr[0]) for name in axes]
    results = []
    for pose in HELD_POSES:
        for name, angle in zip(axes, pose, strict=True):
            d.joint(name).qpos[0] = angle
        mj.mj_forward(m, d)
        mass = np.empty((m.nv, m.nv))
        mj.mj_fullM(m, d, mass)
        jac = np.empty((3, m.nv))
        mj.mj_jacBody(m, d, jac, None, int(m.joint(names[5]).bodyid[0]))
        inertia = arc.reduce_mass(mass, jac, idx)
        gravity = np.empty((3, 3))
        for j, name in enumerate(axes):
            samples = []
            for shift in (1.0e-5, -1.0e-5):
                d.joint(name).qpos[0] = pose[j] + shift
                mj.mj_forward(m, d)
                samples.append(d.qfrc_bias[idx].copy())
            d.joint(name).qpos[0] = pose[j]
            gravity[:, j] = (samples[0] - samples[1]) / 2.0e-5
        results.append([inertia.tolist(), gravity.tolist()])
    return results


def trajectory(rise_ms, shape):
    check(50 <= rise_ms <= 94 and rise_ms % 2 == 0, "Invalid rise")
    ms = np.arange(0, rise_ms + 350, 2)
    out = np.zeros((len(ms), 3))
    for start, duration, sign in ((0, rise_ms, 1), (rise_ms + 24, 124, -1)):
        w = np.clip((ms - start) / duration, 0, 1)
        out[:, 0] += sign * w**3 * (10 - 15 * w + 6 * w * w)
        out[:, 1] += sign * 30 * w * w * (1 - w) ** 2 * (1000 / duration)
        out[:, 2] += sign * 60 * w * (1 - w) * (1 - 2 * w) * (1000 / duration) ** 2
    return out[:, None, :] * (SHAPES | EXTRA_SHAPES)[shape][None, :, None]


def evaluate(data, target, rise, kd):
    check(
        len(target) == len(data) and np.isfinite(data).all(), "Missing or invalid trial"
    )
    q, tau, motor = data[:, 0:9:3], data[:, 1:9:3], data[:, 2:9:3]
    err = (q - target[:, :, 0]) * 1000
    end = (rise + 148) // 2
    peak = (rise + 12) // 2
    slack = np.where(np.any(target[1:] != 0, axis=(1, 2)))[0]
    max_step = np.abs(np.diff(tau, axis=0)[slack]).max()
    check(
        max_step <= 0.600001
        and np.all(np.max(np.abs(tau), axis=0) <= [4.0, 4.0, 3.0])
        and np.all(tau[end:] == 0),
        "Slew, cap or reset failure",
    )
    cap = np.array([4.0, 4.0, 3.0])
    speed = np.asarray(kd, np.float32) * target[:, :, 1].astype(np.float32)
    velocity_cap = cap * (1 - 0.09 * (1 - 1 / (1 + (speed / cap) ** 2)))
    return dict(
        at_speed_cap_joint_ticks=int((np.abs(tau) >= velocity_cap - 1.0e-5).sum()),
        reset_step_nm=float(np.max(np.abs(tau[end] - tau[end - 1]))),
        return_rmse_mrad=float(np.sqrt(np.mean(err[(rise + 24) // 2 : end] ** 2))),
        knee_abs_lag_ms=abs(int(2 * (int(np.argmax(q[:, 1])) - peak))),
        high_joint_ticks=int((np.abs(tau) >= 0.95 * np.array([4.0, 4.0, 3.0])).sum()),
        effort_rms_nm=float(np.sqrt(np.mean(tau[:end] ** 2))),
        tracking_rmse_mrad=float(np.sqrt(np.mean(err[:end] ** 2))),
        rms_by_axis_mrad=np.sqrt(np.mean(err[:end] ** 2, axis=0)).tolist(),
        after_rmse_mrad=float(np.sqrt(np.mean(err[end:] ** 2))),
        peak_error_mrad=float(np.max(np.abs(err))),
        knee_lag_ms=int(2 * (int(np.argmax(q[:, 1])) - peak)),
        knee_at_apex_mrad=float(1000 * q[peak, 1]),
        max_step_nm=float(max_step),
        feedforward_peak_nm=np.max(np.abs(tau), axis=0).tolist(),
        motor_peak_nm=np.max(np.abs(motor), axis=0).tolist(),
        cap_joint_ticks=int((np.abs(tau) > np.array([4.0, 4.0, 3.0]) - 1e-5).sum()),
        pd_clipped=int(data[:, 9].sum()),
        motor_clipped=int(data[-1, 10]),
    )


def native(model):
    payload = io.StringIO()
    for vals in zip(model["kp"], model["kd"], model["limits_nm"], strict=True):
        print(*vals, file=payload)
    jobs = []
    for split, geometry, shapes, profiles, rises in [
        ("development", model["withheld"], SHAPES, PROFILES, RISES),
        ("holdout", model["right_leg"], EXTRA_SHAPES, EXTRA, HELD_RISES),
    ]:
        for k, (inertia, gravity) in enumerate(np.asarray(geometry)):
            knee = (
                model["test_knees"][k] if split == "development" else HELD_POSES[k][1]
            )
            for name, (
                lag,
                _,
                dynamic,
                load,
                damping,
                friction,
                play,
                pole,
            ) in profiles.items():
                for rise, shape in itertools.product(rises, shapes):
                    ref = trajectory(rise, shape)
                    delays = schedule(name, len(ref), rise)
                    for enabled, mode in enumerate(MODES):
                        print(
                            len(ref),
                            enabled,
                            lag,
                            dynamic,
                            knee,
                            damping,
                            friction,
                            play,
                            pole,
                            file=payload,
                        )
                        np.savetxt(
                            payload, np.vstack((np.linalg.inv(inertia * load), gravity))
                        )
                        np.savetxt(
                            payload,
                            np.column_stack((delays, ref.reshape(len(ref), 9))),
                            fmt=["%d"] + ["%.18e"] * 9,
                        )
                        jobs.append((split, knee, name, rise, shape, mode, ref))
    with tempfile.TemporaryDirectory() as tmp:
        exe = Path(tmp) / "probe"
        subprocess.run(
            [
                "g++",
                "-std=c++20",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-Wpedantic",
                "-ffp-contract=off",
                "-O3",
                "-I",
                ROOT / "cpp_deploy/include",
                PROBE,
                "-o",
                exe,
            ],
            check=True,
            timeout=120,
        )
        run = subprocess.run(
            [exe],
            input=payload.getvalue().encode("ascii"),
            stdout=subprocess.PIPE,
            check=True,
            timeout=90,
        )
    samples = np.loadtxt(io.BytesIO(run.stdout))
    check(
        samples.shape == (sum(len(ref) for *_, ref in jobs), 12), "Invalid output shape"
    )
    rows = {}
    i = 0
    for split, knee, name, rise, shape, mode, ref in jobs:
        row = rows.setdefault(
            (knee, name, rise, shape),
            dict(split=split, knee_rad=knee, profile=name, rise_ms=rise, shape=shape),
        )
        piece = samples[i : i + len(ref)]
        if mode == "position":
            rx = received(schedule(name, len(ref), rise))
            row["max_held_age_ms"] = int(2 * np.max(np.arange(len(rx)) - rx))
        check(np.array_equal(piece[:, 11], rx), "Noncausal or reordered arrival")
        row[mode] = evaluate(piece, ref, rise, model["kd"])
        i += len(ref)
    return list(rows.values())


def summarize(rows):
    out = {}
    values = (
        "tracking_rmse_mrad",
        "return_rmse_mrad",
        "after_rmse_mrad",
        "knee_lag_ms",
        "knee_at_apex_mrad",
        "knee_abs_lag_ms",
        "effort_rms_nm",
        "reset_step_nm",
        "peak_error_mrad",
    )
    counts = (
        "pd_clipped",
        "motor_clipped",
        "cap_joint_ticks",
        "high_joint_ticks",
        "at_speed_cap_joint_ticks",
    )
    for group in ("development", "holdout", *PROFILES, *EXTRA, *SHAPES, *EXTRA_SHAPES):
        subset = [r for r in rows if group in (r["split"], r["profile"], r["shape"])]
        a = dict(n=len(subset))
        for name in MODES:
            a[name] = {k: float(np.mean([r[name][k] for r in subset])) for k in values}
            a[name]["max_reset_step_nm"] = max(r[name]["reset_step_nm"] for r in subset)
            for k in counts:
                a[name][k] = sum(r[name][k] for r in subset)
        for reference in MODES[:2]:
            paired = {}
            for metric in (*values, *counts):
                delta = np.array(
                    [r["drive"][metric] - r[reference][metric] for r in subset], float
                )
                paired[metric] = dict(
                    lower=int((delta < -1.0e-8).sum()),
                    higher=int((delta > 1.0e-8).sum()),
                    mean_delta=float(np.mean(delta)),
                    min_delta=float(delta.min()),
                    max_delta=float(delta.max()),
                )
            a["drive_vs_" + reference] = paired
        out[group] = a
    return out


def study():
    import mujoco as mj

    arc_report = json.loads(arc.REPORT.read_bytes())
    model = arc_report["geometry"]
    check(
        model["mujoco"] == mj.__version__
        and arc.render(model) == arc.MODEL.read_bytes()
        and arc_report["header_sha256"] == digest(arc.HEADER),
        "Wrong baseline",
    )
    model["right_leg"] = held_geometry()
    rows = native(model)
    stats = summarize(rows)
    check(
        stats["holdout"]["n"] == 72 and stats["development"]["n"] == 60,
        "Invalid coverage",
    )
    return dict(
        scope="Independent incremental 3-axis software fixture, 2 ms physics, no hardware. The 60 development conditions informed gains. "
        "After freezing Drive evaluate 72 separate cases with new postures, amplitudes, durations and links. Equal weight per condition. "
        "This is a near-rest local linearization. It omits foot collisions, walking-policy transients and high-speed coupling. "
        "No live deployment inference, geometry or future samples fed into runtime control.",
        control="Position alone, identical position plus frozen Arc inverse, or plus Span Drive. Drive reserves up to 9 percent of the "
        "unchanged 4/4/3 Nm envelope as requested velocity rises, attenuates inertia, advances incremental position and bandwidth, "
        "and recovers part of the missed impulse with bounded leaky history. The history uses proposed torque, before outer projection "
        "or packet loss. Extra release near the end of a quintic return. Zero request, headroom loss or timeout overrides slew immediately. "
        "8 ms delivery budget for all delayed profiles, zero in ideal. Measured sensor age only for pose extrapolation and headroom.",
        plant="Direct constrained mass and local gravity gradient from MuJoCo. Opposite ankle translation constrained. Left leg at defaults "
        "except knee on development. New right-leg hip/knee/ankle pitch configurations on holdout. Controller sees incremental position, "
        "velocity and nominal knee posture with local zero origins at the other axes. Mirrored controller slots use symmetric firmware gains. "
        "Local proportional and derivative servo at receipt, frozen ServoStress play and passive friction, Cadence nominal or dynamic pole. "
        "Delay arrays give ticks by send time. Steps switch at hold midpoint, jitter pattern repeats. Freshest arrived packet wins.",
        metrics="RMS over three axes and all samples of each interval. Tracking spans rise, hold and return. After spans 202 ms thereafter. "
        "Knee lag is time of first maximum relative to hold center. Effort is proposed feedforward RMS on the active interval. "
        "Cap and high counts are joint samples at the common absolute limit and >=95 percent of it. At_speed_cap counts all arms "
        "against the same lower velocity-dependent allowance to expose internal limiting. Reset step is the proposal jump on return to zero. "
        "Pair fields report numerical changes Drive minus reference, higher or lower including regressions, tolerance 1e-8.",
        profile_fields=[
            "sensor_ticks",
            "delivery_ticks",
            "dynamic",
            "mass_scale",
            "viscous_nms",
            "passive_fraction",
            "half_play_mrad",
            "pole_ms",
        ],
        profiles=PROFILES | EXTRA,
        dt_ms=2,
        hold_ms=24,
        return_ms=124,
        shapes_rad={k: v.tolist() for k, v in (SHAPES | EXTRA_SHAPES).items()},
        rises_ms=dict(development=RISES, holdout=HELD_RISES),
        right_postures_rad=HELD_POSES,
        axes=["hip_pitch", "knee", "ankle_pitch"],
        caps_nm=[4, 4, 3],
        slew_nm=0.6,
        geometry=model,
        summary=stats,
        rows=rows,
        header_sha256=digest(HEADER),
        probe_sha256=digest(PROBE),
        source_sha256=digest(Path(__file__)),
        sources={
            str(p.relative_to(ROOT).as_posix()): digest(p)
            for p in (
                arc.SCENE,
                arc.META,
                arc.HEADER,
                arc.MODEL,
                arc.REPORT,
                Path(arc.__file__),
                PROBE,
                HEADER,
                Path(__file__),
                ROOT / "tools/cadence_rt/dynamic.hpp",
                ROOT / "cpp_deploy/include/servo_stress.hpp",
                ROOT / "cpp_deploy/include/g1_realtime_controller.hpp",
            )
        },
    )


if __name__ == "__main__":
    from tools.train_step import write_json

    result = study()
    write_json(REPORT, result)
    for k in ("development", "holdout"):
        print(k, json.dumps(result["summary"][k], indent=1))
