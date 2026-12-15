"""Reach joint response validation on a distinct constrained G1 fixture."""

from __future__ import annotations
from contextlib import contextmanager
import ctypes
import itertools
import json
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from tools import arc_inverse as arc
from tools import tide_drive as tide
from tools.arc_inverse import ROOT, check, digest

REPORT = ROOT / "review/g1-reach/drive.json"
HEADER = ROOT / "tools/reach_rt/response.hpp"
PROBE = ROOT / "tools/reach_drive.cpp"
POSTURES = ((-0.17, 0.38, -0.18), (-0.71, 0.98, -0.32))
RISES = (50, 67, 88)
SHAPES = {
    "micro": ((-0.007, 0.011, -0.005), (-0.010, 0.017, -0.009)),
    "reverse": ((-0.013, 0.024, 0.012), (-0.005, 0.008, -0.003)),
    "steady": ((-0.020, 0.034, -0.014), (-0.020, 0.034, -0.014)),
    "front": ((-0.024, 0.051, -0.040), (-0.029, 0.044, -0.026)),
    "back": ((-0.023, 0.041, 0.016), (-0.032, 0.055, 0.030)),
}
PROFILES = {
    "ideal": (0, 0, 0, 1.0, 0.0, 0.0, 0.0, 0.0),
    "nominal": (4, 4, 0, 1.0, 0.0, 0.0025, 2.0, 4.0),
    "early": (3, 2, 1, 0.78, 0.03, 0.0014, 1.0, 3.2),
    "late": (6, 7, 1, 1.23, 0.3, 0.0036, 3.1, 6.2),
    "jitter": (5, (6, 4, 7, 8, 1, 5, 3, 2, 7), 1, 1.10, 0.17, 0.003, 2.4, 5.1),
}
TIMES = np.arange(0.0, 0.502, 0.002)
FLAGS = (
    "-O3",
    "-DNDEBUG",
    "-Wall",
    "-Wextra",
    "-Werror",
    "-Wpedantic",
    "-std=c++20",
    "-ffp-contract=off",
    "-fPIC",
    "-shared",
)
ARMS = ("identity", "delayed", "response")
MODES = ("fixed", "moving")


@contextmanager
def engine():
    with tempfile.TemporaryDirectory(prefix="reach-drive-") as folder:
        lib = Path(folder) / "response.so"
        subprocess.run(
            ["g++", *FLAGS, "-I", ROOT / "cpp_deploy/include", PROBE, "-o", lib],
            check=True,
            timeout=120,
        )
        dll = ctypes.CDLL(str(lib))
        fp = np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS")
        dll.predict.argtypes = [ctypes.c_int, fp, ctypes.c_int, fp, fp]
        dll.benchmark.argtypes = [ctypes.c_int, fp, ctypes.c_int, ctypes.c_int, fp]
        dll.benchmark.restype = ctypes.c_int
        dll.predict.restype = ctypes.c_int
        dll.dispatch.argtypes = [fp, ctypes.c_int, fp]
        dll.dispatch.restype = None
        yield dll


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
    maps = []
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
        # Evaluate a *diagnostic* vertical projection. The planner does not
        # see the held-out Jacobians or nominal test postures.
        mj.mj_forward(m, d)
        foot = int(m.joint(names[11]).bodyid[0])
        station = []
        for x in (-0.054, 0.039, 0.132):
            point = d.xpos[foot] + d.xmat[foot].reshape(3, 3) @ np.array(
                [x, 0.0, -0.025]
            )
            mj.mj_jac(m, d, jac, None, point, foot)
            station.append(jac[2, idx].tolist())
        maps.append(station)
    return dict(plant=results, vertical=maps)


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


def jobs(geometry):
    for idx, shape, rise, label, bg in itertools.product(
        range(2), SHAPES, RISES, PROFILES, MODES
    ):
        pre = 140 if bg == "moving" else 0
        cfg = PROFILES[label]
        ref = np.pad(trajectory(rise, shape), ((pre, 0), (0, 0), (0, 0)))
        delay = np.resize(np.array(cfg[1]), len(ref))
        tag = dict(
            posture=idx,
            knee_rad=POSTURES[idx][1],
            shape=shape,
            rise_ms=rise,
            budget_ms=8 if cfg[0] else 0,
            profile=label,
            background=bg,
            preload=pre,
        )
        yield tag, cfg, geometry["plant"][idx], ref, delay


def parameters(records):
    return np.array(
        [
            [
                tag["knee_rad"],
                tag["budget_ms"],
                tag["rise_ms"] * 0.001,
                *SHAPES[tag["shape"]][0],
                *SHAPES[tag["shape"]][1],
            ]
            for tag, *_ in records
        ],
        dtype=np.float64,
    )


def predict(dll, params, times=TIMES):
    check(
        params.ndim == 2 and params.shape[1] == 9 and times.ndim == 1,
        "Unexpected inputs",
    )
    out = np.empty((len(params), len(times), 3))
    rc = dll.predict(
        len(params),
        np.ascontiguousarray(params, dtype=float),
        len(times),
        np.ascontiguousarray(times, dtype=float),
        out,
    )
    check(rc == 0 and np.isfinite(out).all(), f"Native response error {rc}")
    return out


def runtime(dll, params, expanded=False):
    repeats = 20
    ns = np.empty((repeats, len(params)))
    allowed = os.sched_getaffinity(0)
    pin = max(allowed)
    try:
        os.sched_setaffinity(0, {pin})
        before = os.getloadavg()[0]
        check(
            dll.benchmark(len(params), params, repeats, int(expanded), ns) == 0,
            "Native timing error",
        )
        after = os.getloadavg()[0]
    finally:
        os.sched_setaffinity(0, allowed)
    p50, p95, p99 = np.percentile(ns, [50, 95, 99], method="nearest")
    return dict(
        cpu=pin,
        logical_cpus=len(allowed),
        load_before=before,
        load_after=after,
        unique_inputs=len(params),
        repeats=repeats,
        n=int(ns.size),
        p50_ns=int(p50),
        p95_ns=int(p95),
        p99_ns=int(p99),
        max_ns=int(ns.max()),
        over_1ms=int((ns > 1.0e6).sum()),
        query_ms=[144, 148, 152, 156, 160, 164, 168, 172, 182, 216]
        if expanded
        else list(range(40, 149, 12)),
        description="One full warm-up then 20 repetitions. Each sample constructs a new response cache and evaluates ten increasing times "
        "in query_ms with compiler barriers. Pinned WSL steady-clock wall time includes preemption. "
        "Excludes policy, planner fit, other candidate paths, transport, and logging. No device guarantee.",
    )


def metrics(tag, estimate, actual, vertical):
    diff = 1000 * (estimate - actual)
    ms = np.arange(len(actual)) * 2
    window = (ms >= 40) & (ms <= 120)
    center = tag["rise_ms"] + 24 + tag["budget_ms"]
    band = np.abs(ms - center) <= 16
    end = tag["rise_ms"] + 172

    def rms(x):
        return float(np.sqrt(np.mean(x**2)))

    err = diff[window]
    return dict(
        rmse_mrad=rms(err),
        extended_rmse_mrad=rms(diff[(ms > 120) & (ms <= 160)]),
        placement_rmse_mrad=rms(diff[(ms > 160) & (ms <= 216)]),
        by_axis_mrad=np.sqrt((err**2).mean(axis=0)).tolist(),
        projected_mm=rms(err @ np.asarray(vertical).T),
        plan_rmse_mrad=rms(diff[band]),
        full_rmse_mrad=rms(diff[ms < end]),
        after_rmse_mrad=rms(diff[ms >= end]),
        max_error_mrad=float(np.max(np.abs(err))),
        knee_abs_timing_ms=int(
            2 * abs(np.argmax(estimate[:, 1]) - np.argmax(actual[:, 1]))
        ),
    )


def fixture(model, records, dll):
    packed = tide.pack(model, records)
    prior = tide.simulate(dll, "background", packed)
    track = tide.simulate(dll, "tide", packed)
    offset = 0
    for tag, _, _, ref, delay in records:
        segment = slice(offset, offset + len(ref))
        start = tag["preload"]
        offset += len(ref)
        rx = tide.span.received(delay)
        check(
            np.array_equal(track[segment, 11], rx)
            and np.array_equal(prior[segment, 11], rx),
            "Arrival mismatch",
        )
        delta = track[segment, 0:9:3] - prior[segment, 0:9:3]
        check(not delta[: start + 1].any(), "Different background")
        yield delta[start:]


def validate(model, geometry, dll, plant):
    records = list(jobs(geometry))
    inputs = parameters(records)
    forecasts = predict(dll, inputs)
    rows = []
    for job, estimate, truth in zip(
        records, forecasts, fixture(model, records, plant), strict=True
    ):
        tag, _, _, ref, _ = job
        q = ref[tag["preload"] :, :, 0]
        naive = q[np.maximum(0, np.arange(len(q)) - tag["budget_ms"] // 2)]
        out = tag.copy()
        for arm, y in zip(ARMS, (q, naive, estimate[: len(q)]), strict=True):
            out[arm] = metrics(tag, y, truth, geometry["vertical"][tag["posture"]])
        rows.append(out)
    return rows


def sanity(model, dll, plant):
    checks = []
    for name, rise, shape in itertools.product(
        ("ideal", "nominal"), RISES, ("front", "reverse")
    ):
        cfg = PROFILES[name]
        tag = dict(
            knee_rad=0.7,
            rise_ms=rise,
            shape=shape,
            budget_ms=0 if name == "ideal" else 8,
            preload=0,
        )
        ref = trajectory(rise, shape)
        checks.append(
            (tag, cfg, model["evaluations"][1], ref, np.full(len(ref), cfg[1]))
        )
    pred = predict(dll, parameters(checks))

    def errors():
        return [
            np.abs(target - p[: len(target)])
            for target, p in zip(fixture(model, checks, plant), pred, strict=True)
        ]

    analytic = errors()
    for param, record in zip(parameters(checks), checks, strict=True):
        dll.dispatch(param, len(record[3]), record[3])
    native = errors()
    window = max(float(a[:61].max()) for a in analytic)
    active = max(float(a[:111].max()) for a in native)
    check(max(window, active) < 1.0e-6, "Nominal planning interval inconsistent")
    return dict(
        n=len(checks),
        analytic_max_0_120_rad=window,
        native_max_0_220_rad=active,
        analytic_full_max_rad=max(float(a.max()) for a in analytic),
        native_full_max_rad=max(float(a.max()) for a in native),
        note="At a sampled knot tiny floating-point velocities can switch the lowering branch. "
        "At a terminal tick the sender explicitly clears the request while the predictor evaluates the clamped polynomial. "
        "Report both full-trajectory residuals. Planning samples precede the earliest release at 222 ms.",
    )


def summarize(rows):
    out = {}
    for group in ("all", *MODES, *PROFILES, *SHAPES):
        sub = [
            r
            for r in rows
            if group in ("all", r["shape"], r["background"], r["profile"])
        ]
        s = dict(n=len(sub))
        for arm in ARMS:
            s[arm] = {
                k: np.mean([r[arm][k] for r in sub], axis=0).tolist()
                for k in sub[0][arm]
            }
        for baseline in ARMS[:2]:
            p = {}
            for metric in s[baseline]:
                if metric == "by_axis_mrad":
                    continue
                d = np.array([r["response"][metric] - r[baseline][metric] for r in sub])
                p[metric] = dict(
                    lower=int((d < -1.0e-8).sum()),
                    higher=int((d > 1.0e-8).sum()),
                    min_delta=float(d.min()),
                    max_delta=float(d.max()),
                    mean_delta=float(d.mean()),
                )
            s["vs_" + baseline] = p
        out[group] = s
    return out


def study():
    import mujoco as mj

    historical = json.loads(tide.REPORT.read_bytes())
    for path, sha in historical["sources"].items():
        check(digest(ROOT / path) == sha, "Different fixture " + path)
    model = tide.previous()["geometry"]
    check(
        mj.__version__ == historical["mujoco"]
        and arc.render(model) == arc.MODEL.read_bytes(),
        "Model version",
    )
    geometry = held_geometry()
    with engine() as dll, tide.engine() as plant:
        check_model = sanity(model, dll, plant)
        rows = validate(model, geometry, dll, plant)
        inputs = np.unique(parameters(list(jobs(geometry))), axis=0)
        timing = runtime(dll, inputs)
        timing_late = runtime(dll, inputs, True)
    summary = summarize(rows)
    check(summary["all"]["n"] == 300, "Incomplete comparison")
    return dict(
        geometry=geometry,
        mujoco=mj.__version__,
        postures_rad=POSTURES,
        shapes_rad=SHAPES,
        axes=historical["axes"],
        rises_ms=RISES,
        transition_ms=48,
        return_ms=124,
        profiles=PROFILES,
        profile_fields=historical["profile_fields"],
        summary=summary,
        timing=timing,
        timing_late=timing_late,
        sanity=check_model,
        rows=rows,
        header_sha256=digest(HEADER),
        probe_sha256=digest(PROBE),
        source_sha256=digest(Path(__file__)),
        compiler=subprocess.check_output(
            ["g++", "-dumpfullversion"], text=True
        ).strip(),
        flags=FLAGS,
        sources={
            p.relative_to(ROOT).as_posix(): digest(p)
            for p in (
                HEADER,
                PROBE,
                Path(__file__),
                tide.REPORT,
                tide.PROBE,
                tide.HEADER,
                Path(tide.__file__),
                arc.MODEL,
                arc.META,
                arc.SCENE,
                ROOT / "tools/tide_rt/sweep.hpp",
                ROOT / "tools/arc_rt/swing.hpp",
                ROOT / "tools/cadence_rt/dynamic.hpp",
                ROOT / "cpp_deploy/include/servo_stress.hpp",
                ROOT / "cpp_deploy/include/g1_realtime_controller.hpp",
            )
        },
        scope="Post-freeze simulation validation. Five new two-knot increment pairs, three rises, two new right-leg postures, five links and two backgrounds. "
        "Local constrained inertia plus direct gravity gradients extracted from a MuJoCo model. No fall or contact-force conclusions. "
        "The independent fixture shares the frozen Tide firmware but uses separate plant integration, delivery scheduling and the actual Cadence and ServoStress modules. "
        "The 12 nominal consistency checks use matching model coefficients and are excluded from the 300 challenge comparisons.",
        protocol="Controller inputs only nominal knee, budget, rise and planned knots. No measured future states, contact truth or actual network schedule. "
        "Moving uses Tide's 1.6 Hz synthetic reference with 280 ms preroll. Ground truth is the simulated increment above the matched no-increment rollout, subtracted offline. "
        "Identity uses the current commanded increment. Delayed uses that command shifted by the declared 0 or 8 ms. Response models actual joint response at that budget. "
        "All estimates reused unchanged across backgrounds, hidden loads and actual delays.",
        metrics="Each condition has equal weight. RMSE over three angles at 40..120 ms inclusive after sending. By-axis values follow the same window. "
        "Additional diagnostics use 122..160 and 162..216 ms inclusive to cover long trigger and placement queries. "
        "Plan RMSE is within 16 ms of rise+24 ms+budget. Full RMSE includes the active profile and after RMSE the remaining 202 ms sampled at 2 ms. "
        "Projected mm is diagnostic heel, midfoot and toe vertical error from a frozen local Jacobian. Not actual terrain clearance. "
        "Knee absolute timing is the error in the first maximum. Paired delta means response minus baseline with 1e-8 tie tolerance.",
    )


if __name__ == "__main__":
    result = study()
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_bytes((json.dumps(result, indent=2, allow_nan=False) + "\n").encode())
    print(result["sanity"], result["timing"])
    for key, group in result["summary"].items():
        print(
            key,
            *[round(group[arm]["rmse_mrad"], 4) for arm in ARMS],
            group["vs_delayed"]["rmse_mrad"]["lower"],
            group["n"],
        )
