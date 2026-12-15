"""Validate Tide feedforward on matched three-coordinate incremental fixtures."""

from __future__ import annotations
import ctypes
from contextlib import contextmanager
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np
from tools import span_drive as span
from tools import arc_inverse as arc
from tools.arc_inverse import ROOT, check, digest

REPORT = ROOT / "review/g1-tide/drive.json"
HEADER = ROOT / "tools/tide_rt/drive.hpp"
PROBE = ROOT / "tools/tide_drive.cpp"
MODES = ("position", "arc", "span", "tide")


@contextmanager
def engine(tune=False):
    with tempfile.TemporaryDirectory(prefix="tide-fit-") as folder:
        path = Path(folder)
        lib = path / "fixture.so"
        source = PROBE
        if tune:
            # Only this temporary single-threaded calibration copy can change
            # parameters. Official results use the original immutable header.
            header = (
                HEADER.read_text()
                .replace('"../arc_rt/', '"arc_rt/')
                .replace(
                    "inline constexpr std::array<double,11> gains",
                    "inline std::array<double,11> gains",
                )
            )
            (path / "fit.hpp").write_text(header)
            source = path / "fit.cpp"
            source.write_text(
                PROBE.read_text().replace('"tide_rt/drive.hpp"', '"fit.hpp"')
                + '\nextern "C" void set_gains(const double* x){std::copy_n(x,11,tide::gains.begin());}\n'
            )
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
                "-shared",
                "-fPIC",
                "-I",
                ROOT / "cpp_deploy/include",
                "-I",
                ROOT / "tools",
                source,
                "-o",
                lib,
            ],
            check=True,
            timeout=120,
        )
        dll = ctypes.CDLL(str(lib))
        pointer = np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS")
        dll.simulate.argtypes = [ctypes.c_int, ctypes.c_int, pointer, pointer]
        dll.simulate.restype = ctypes.c_int
        if tune:
            dll.set_gains.argtypes = [pointer]
            dll.set_gains.restype = None
        yield dll


def previous():
    return json.loads(span.REPORT.read_bytes())


def historical(doc):
    m = doc["geometry"]
    for r in doc["rows"]:
        cfg = doc["profiles"][r["profile"]]
        leg = r["split"] == "holdout"
        knees = [x[1] for x in doc["right_postures_rad"]] if leg else m["test_knees"]
        g = m["right_leg" if leg else "withheld"][knees.index(r["knee_rad"])]
        ref = span.trajectory(r["rise_ms"], r["shape"])
        delays = span.schedule(r["profile"], len(ref), r["rise_ms"])
        yield (
            dict(
                split="development",
                profile=r["profile"],
                rise_ms=r["rise_ms"],
                shape=r["shape"],
                knee_rad=r["knee_rad"],
                transition_ms=24,
            ),
            cfg,
            g,
            ref,
            delays,
        )


def pack(model, jobs):
    data = [np.asarray([model["kp"], model["kd"], model["limits_nm"]]).T.ravel()]
    for tag, settings, g, ref, delays in jobs:
        lag, _, dynamic, load, damping, friction, play, pole = settings
        inertia, gravity = np.asarray(g)
        n = len(ref)
        check(
            1 <= n <= 1000
            and ref.shape == (n, 3, 3)
            and delays.shape == (n,)
            and np.isfinite(ref).all()
            and np.isin(delays, np.arange(21)).all(),
            "Malformed fixture",
        )
        data.extend(
            [
                np.array(
                    [
                        n,
                        lag,
                        dynamic,
                        tag["knee_rad"],
                        damping,
                        friction,
                        play,
                        pole,
                        tag.get("preload", 0),
                    ]
                ),
                np.linalg.inv(inertia * load).ravel(),
                gravity.ravel(),
                np.column_stack((delays, ref.reshape(n, 9))).ravel(),
            ]
        )
    return (
        np.concatenate(data).astype(np.float64),
        len(jobs),
        sum(len(r[3]) for r in jobs),
    )


def simulate(dll, mode, packed):
    data, count, n = packed
    output = np.empty((n, 12))
    rc = dll.simulate((*MODES, "background").index(mode), count, data, output)
    check(rc == 0 and np.isfinite(output).all(), f"Native fixture error {rc}")
    return output


# Both shape vectors are controller increments at the two knots, in radians.
POSTURES = ((-0.22, 0.46, -0.16), (-0.68, 0.84, -0.31))
RISES = (58, 76, 86)
SHAPES = {
    "micro": ((-0.006, 0.009, -0.004), (-0.008, 0.012, -0.003)),
    "minor": ((-0.012, 0.022, 0.011), (-0.009, 0.014, 0.002)),
    "steady": ((-0.016, 0.026, -0.017), (-0.016, 0.026, -0.017)),
    "shift": ((-0.019, 0.035, 0.006), (-0.023, 0.043, -0.009)),
    "front": ((-0.029, 0.054, -0.042), (-0.027, 0.047, -0.030)),
    "back": ((-0.020, 0.038, 0.018), (-0.033, 0.053, 0.032)),
}
PROFILES = {
    "ramping": (5, (3, 8), 1, 1.21, 0.20, 0.0031, 1.8, 5.3),
    "recovery": (3, (8, 1), 1, 0.84, 0.08, 0.0015, 1.0, 3.4),
    "bursty": (4, (2, 6, 3, 8, 4, 1, 5, 7, 5, 2, 2), 1, 1.06, 0.16, 0.00265, 2.2, 4.1),
    "loaded": (6, 5, 1, 1.28, 0.30, 0.0038, 3.3, 5.8),
}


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
    for pose in POSTURES:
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


def trajectory(rise, shape):
    check(rise in RISES and shape in SHAPES, "Unknown fixture")
    a, b = np.array(SHAPES[shape])
    t = np.arange(0, rise + 48 + 124 + 202, 2)
    result = np.zeros((len(t), 3, 3))
    for start, duration, change in (
        (0, rise, a),
        (rise, 48, b - a),
        (rise + 48, 124, -b),
    ):
        z = np.clip((t - start) / duration, 0, 1)
        weight = np.column_stack(
            (
                z**3 * (10 - 15 * z + 6 * z**2),
                30 * z**2 * (1 - z) ** 2 * 1000 / duration,
                60 * z * (1 - z) * (1 - 2 * z) * (1000 / duration) ** 2,
            )
        )
        result += change[None, :, None] * weight[:, None, :]
    # Planner clears the request exactly on the terminal tick.
    result[t >= rise + 172] = 0
    check(
        np.all(np.abs(b - a) <= 0.018)
        and np.all(np.abs(result[:, :, 0]) <= np.array([0.035001, 0.055001, 0.043001]))
        and np.abs(result[:, :, 1]).max() <= 2.063
        and np.abs(result[:, :, 2]).max() <= 127.1,
        "Trajectory limits",
    )
    return result


def holdout(geometry):
    import itertools

    for (pose, g), shape, rise, (label, profile), pre in itertools.product(
        zip(POSTURES, geometry, strict=True), SHAPES, RISES, PROFILES.items(), (0, 140)
    ):
        ref = np.pad(trajectory(rise, shape), ((pre, 0), (0, 0), (0, 0)))
        time = 2 * (np.arange(len(ref)) - pre)
        if label == "ramping":
            lag = np.where(time < rise + 24, *profile[1])
        elif label == "recovery":
            lag = np.where(time < rise + 104, *profile[1])
        else:
            lag = np.resize(np.asarray(profile[1]), len(time))
        yield (
            dict(
                split="holdout",
                profile=label,
                shape=shape,
                knee_rad=pose[1],
                rise_ms=rise,
                transition_ms=48,
                background="moving" if pre else "stationary",
                preload=pre,
                scale="small" if shape in ("micro", "minor") else "regular",
            ),
            profile,
            g,
            ref,
            lag,
        )


def evaluate(data, baseline, ref, tag, rx, kd):
    pre = tag.get("preload", 0)
    ref = ref[pre:]
    data = data[pre:].copy()
    data[:, 0:9:3] -= baseline[pre:, 0:9:3]
    # span.evaluate assumes a 24ms plateau. Supply the effective rise for
    # duration only, then calculate peak metrics at the actual highest knot.
    end = (tag["rise_ms"] + tag["transition_ms"] + 124) // 2
    score = span.evaluate(data, ref, 2 * end - 148, kd)
    y = data[:, 0:9:3]
    tau = data[:, 1:9:3]
    start = tag["rise_ms"] // 2
    middle = start + tag["transition_ms"] // 2
    peak = start if ref[start, 1, 0] > ref[middle, 1, 0] else middle
    if abs(ref[start, 1, 0] - ref[middle, 1, 0]) < 1.0e-10:
        peak = (start + middle) // 2
    shift = int(2 * (np.argmax(y[:, 1]) - peak))
    # The first delivered zero can follow an older held packet. Compare its
    # torque to the last received proposal, including skips and supersession.
    rx = np.maximum(0, rx[pre:] - pre)
    first = int(np.flatnonzero(rx >= end)[0])
    delivered = tau[rx]
    score.update(
        knee_lag_ms=shift,
        knee_abs_lag_ms=abs(shift),
        knee_at_apex_mrad=float(1000 * y[peak, 1]),
        first_knot_error_mrad=float(1000 * np.linalg.norm(y[start] - ref[start, :, 0])),
        second_knot_error_mrad=float(
            1000 * np.linalg.norm(y[middle] - ref[middle, :, 0])
        ),
        delivered_reset_step_nm=float(
            np.abs(delivered[first] - delivered[first - 1]).max()
        ),
        delivered_max_step_nm=float(np.abs(np.diff(delivered, axis=0)).max()),
        late_rmse_mrad=float(1000 * np.sqrt(np.mean(y[-40:] ** 2))),
    )
    return score


def native(doc, geometry):
    jobs = list(historical(doc)) + list(holdout(geometry))
    model = doc["geometry"]
    packed = pack(model, jobs)
    with engine() as dll:
        outputs = {mode: simulate(dll, mode, packed) for mode in (*MODES, "background")}
    rows = []
    offset = 0
    for i, (tag, _, _, ref, delay) in enumerate(jobs):
        row = tag.copy()
        rx = span.received(delay)
        region = slice(offset, offset + len(ref))
        offset += len(ref)
        baseline = outputs["background"][region]
        check(
            all(np.array_equal(v[region, 11], rx) for v in outputs.values()),
            "Arrival mismatch",
        )
        for mode in MODES:
            data = outputs[mode][region]
            pre = tag.get("preload", 0)
            check(
                np.array_equal(data[: pre + 1, :9], baseline[: pre + 1, :9]),
                "Background prefix mismatch",
            )
            row[mode] = evaluate(data, baseline, ref, tag, rx, model["kd"])
            if tag["split"] == "development" and mode != "tide":
                original = doc["rows"][i][
                    dict(position="position", arc="inverse", span="drive")[mode]
                ]
                check(
                    all(
                        np.allclose(row[mode][k], v, rtol=0, atol=1.0e-9)
                        for k, v in original.items()
                    ),
                    "Prior control mismatch",
                )
        rows.append(row)
    return rows


def summarize(rows):
    out = {}
    metrics = (
        "tracking_rmse_mrad",
        "after_rmse_mrad",
        "late_rmse_mrad",
        "return_rmse_mrad",
        "peak_error_mrad",
        "knee_abs_lag_ms",
        "effort_rms_nm",
        "first_knot_error_mrad",
        "second_knot_error_mrad",
        "reset_step_nm",
        "delivered_reset_step_nm",
        "delivered_max_step_nm",
    )
    counts = (
        "cap_joint_ticks",
        "high_joint_ticks",
        "at_speed_cap_joint_ticks",
        "pd_clipped",
        "motor_clipped",
    )
    for group in (
        "development",
        "development_small",
        "holdout",
        "small",
        "regular",
        "stationary",
        "moving",
        *SHAPES,
        *PROFILES,
    ):
        if group == "development":
            sub = [r for r in rows if r["split"] == group]
        elif group == "development_small":
            sub = [
                r for r in rows if r["split"] == "development" and r["shape"] == "small"
            ]
        else:
            sub = [
                r
                for r in rows
                if r["split"] == "holdout"
                and group
                in (r["split"], r["scale"], r["shape"], r["profile"], r["background"])
            ]
        s = dict(n=len(sub))
        for arm in MODES:
            scores = {k: float(np.mean([r[arm][k] for r in sub])) for k in metrics}
            for k in counts:
                scores[k] = sum(r[arm][k] for r in sub)
            for k in (
                "reset_step_nm",
                "delivered_reset_step_nm",
                "delivered_max_step_nm",
                "max_step_nm",
            ):
                scores["worst_" + k] = max(r[arm][k] for r in sub)
            s[arm] = scores
        pairs = {}
        for k in metrics + counts:
            delta = np.array([r["tide"][k] - r["span"][k] for r in sub])
            pairs[k] = dict(
                lower=int((delta < -1.0e-8).sum()),
                higher=int((delta > 1.0e-8).sum()),
                mean_delta=float(delta.mean()),
                max_delta=float(delta.max()),
                min_delta=float(delta.min()),
            )
        s["tide_vs_span"] = pairs
        out[group] = s
    return out


def study():
    import mujoco as mj
    from tools import tide_drive_fit as calibration

    doc = previous()
    for k, h in doc["sources"].items():
        check(digest(ROOT / k) == h, "Changed historical input " + k)
    check(
        mj.__version__ == doc["geometry"]["mujoco"],
        "Historical MuJoCo version required",
    )
    geometry = held_geometry()
    rows = native(doc, geometry)
    stats = summarize(rows)
    check(
        stats["development"]["n"] == 132 and stats["holdout"]["n"] == 288,
        "Wrong cohort",
    )
    fitted = np.fromstring(
        HEADER.read_text().split("gains{", 1)[1].split("}", 1)[0], sep=","
    )
    check(len(fitted) == 11, "Wrong coefficient count")
    return dict(
        sources={
            p.relative_to(ROOT).as_posix(): digest(p)
            for p in (
                Path(__file__),
                HEADER,
                PROBE,
                span.REPORT,
                Path(span.__file__),
                Path(calibration.__file__),
                span.HEADER,
                arc.MODEL,
                arc.HEADER,
                Path(arc.__file__),
                arc.META,
                arc.SCENE,
                ROOT / "tools/cadence_rt/dynamic.hpp",
                ROOT / "cpp_deploy/include/servo_stress.hpp",
                ROOT / "cpp_deploy/include/g1_realtime_controller.hpp",
            )
        },
        source_sha256=digest(Path(__file__)),
        header_sha256=digest(HEADER),
        probe_sha256=digest(PROBE),
        mujoco=mj.__version__,
        gains=fitted.tolist(),
        summary=stats,
        rows=rows,
        geometry=geometry,
        axes=doc["axes"],
        postures_rad=POSTURES,
        shapes_rad=SHAPES,
        rises_ms=RISES,
        transition_ms=48,
        return_ms=124,
        step_ms=2,
        caps_nm=doc["caps_nm"],
        slew_nm=doc["slew_nm"],
        profiles=PROFILES,
        profile_fields=doc["profile_fields"],
        scope="Simulated incremental three-joint fixture. All 132 previous Span conditions, including its old holdout, are now development. "
        "Check prior outputs to 1e-9. Evaluate the frozen Tide controller on 288 new two-knot tasks, with no hardware or whole-body collision dynamics. "
        "Two constrained MuJoCo mass matrices at new right-leg postures, three rise times, six amplitude pairs, four transmission profiles, two backgrounds. "
        "Additional motion is assessed by subtracting a matched no-increment simulation offline. No true states from this reference enter the controller.",
        control="Tide adds a capped fitted correction to Span's incremental inverse dynamics, ahead of phase and slew filtering. "
        "Use historical impulse imbalance, local incremental play and speed-dependent friction priors. Retain the original torque envelope, "
        "headroom gates and 0.6 Nm per 2 ms slew. A cubic release based on |q/dq| attenuates the final effort. "
        "8 ms configured delivery budget for delayed links. At zero budget the fitted residual is disabled, release remains active. "
        "The incremental play estimate cannot reconstruct the full gearbox state.",
        calibration="Run python -m tools.tide_drive_fit for deterministic bounded coordinate search using only the Span archive. "
        "One thread, no live fitting. The objective combines active, return, late and peak error, knee timing, effort and high torque duty, "
        "with four times weight for the old small amplitude set. The final controller uses immutable gains. Run python -m tools.tide_drive for the report.",
        experiment="Local PD, ServoStress and Cadence Dynamic. Ramping changes delay at the transition midpoint, recovery 56 ms into return. "
        "Bursty delay repeats in send order, newer receipts supersede old packets. Both backgrounds use otherwise identical input streams. "
        "Moving means a common synthetic 1.6 Hz sinusoidal policy target with signed amplitudes [0.088,0.124,-0.060] rad, phases [0.7,-0.5,1.4] rad, "
        "and 280 ms pre-roll including a 100 ms ramp. The plant is linearized at nominal posture and omits large-angle and contact effects. "
        "Drive receives delayed q,dq and current policy targets. The probe uses the same mirrored firmware slots as Span.",
        metrics="RMS over three incremental axes per trial, then equal weight across trials. Return is the 124 ms descending segment. "
        "After covers the next 202 ms, late the final 80 ms. Knee timing refers to the higher target knot, or hold center for equal peaks. "
        "Knot errors are Euclidean norms. Reset is the largest joint proposal jump to zero. Delivered reset uses the first post-release "
        "packet to arrive and may include a skipped command. The received peak step can exceed the sender slew. No transport or current-loop guarantee. "
        "High and at_speed_cap counts follow Span, respectively 95% of hard cap and the shared velocity-dependent allowance. "
        "Tide minus Span comparison counts use 1e-8 tolerance. Counts refer to joint samples unless stated otherwise.",
    )


if __name__ == "__main__":
    result = study()
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_bytes((json.dumps(result, indent=2, allow_nan=False) + "\n").encode())
    for group in ("development", "holdout", "small", "regular", "stationary", "moving"):
        row = result["summary"][group]
        for mode in ("span", "tide"):
            print(
                group,
                mode,
                *[
                    round(row[mode][k], 4)
                    for k in (
                        "tracking_rmse_mrad",
                        "return_rmse_mrad",
                        "after_rmse_mrad",
                        "reset_step_nm",
                        "delivered_reset_step_nm",
                        "knee_abs_lag_ms",
                        "effort_rms_nm",
                        "high_joint_ticks",
                    )
                ],
            )
