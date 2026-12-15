"""Tide local active stabilization under calibrated SIL horizontal impulses."""

from __future__ import annotations
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import tempfile

import numpy as np

from tools import span_handoff as span
from tools.span_handoff import BLIND, ROOT, RECORD, patch, sha, need

HERE = Path("tools/tide_hold")
OUT = Path("review/g1-tide/hold.json")
SPAN_SHA = "8d279ff6dd8da6f48dc01439cfd1ccbd42cae955cbf690c2183cf2db85e16cba"


def local_override():
    source = (span.HERE / "local.hpp").read_text()
    for old, new in (
        (
            '#include "../arc_recovery/local.hpp"',
            '#include "stabilizer.hpp"\n#include "load.hpp"\n#include "arc_recovery/local.hpp"',
        ),
        (
            "    Balance balance_{};",
            '    Balance balance_{};\n    tide::Stabilizer feedback_{};\n    const bool enabled_=std::string(setting("TIDE_ARM"))=="tide";',
        ),
        (
            "balance_.mix(c,s,t);",
            "balance_.mix(c,s,t);\n                    if(enabled_ && balance_.holding(t)) feedback_.update(c,s,balance_.mean);",
        ),
        ("t>=5000", "t>=11000"),
        ("trip_+2250", "trip_+2525"),
        ("trip_+5500", "trip_+11500"),
        ("tilt,abs_nm", "tilt,abs_nm,pitch,roll"),
        (
            "<<effort<<",
            "<<effort<<','<<(phase[0]=='h'?feedback_.pitch:0)<<','<<(phase[0]=='h'?feedback_.roll:0)<<",
        ),
    ):
        source = patch(source, old, new)
    return source


def compile_bench(folder):
    import mujoco
    import onnxruntime as ort

    bench = folder / "fixture"
    build = folder / "native"
    bench.mkdir()
    # Keep the native control, physics and timing paths. Only branch the actuator
    # input after packet transport and extend the roll-out beyond a stop or a fall.
    main = Path("cpp_deploy/src/main_cpp_sim.cpp").read_text()
    main = patch(
        main,
        '#include "command_transport.hpp"',
        '#include "command_transport.hpp"\n#include "local.hpp"',
    )
    main = patch(
        main,
        "CommandTransport transport(opt.link, idle);",
        "CommandTransport transport(opt.link, idle);\n  span_handoff::Controller fixture(cfg);",
    )
    main = patch(
        main,
        "const auto& rx = transport.push(out, ctrl.action_source_us(), rx_now);",
        "const auto& delivered = transport.push(out, ctrl.action_source_us(), rx_now);\n    const auto& rx = fixture.apply(k, delivered, cfg, fresh);",
    )
    main = patch(
        main,
        "if (!a.survived || applied.estop_active) break;",
        "if (fixture.done(k)) break;",
    )
    main = patch(
        main,
        "span_handoff::Controller fixture(cfg);",
        "span_handoff::Controller fixture(cfg); tide::Load disturbance;",
    )
    main = patch(
        main,
        "plant.write_command(applied, servo_enabled ? &servo : nullptr);",
        "plant.write_command(applied, servo_enabled ? &servo : nullptr); disturbance.apply(plant,k);",
    )
    (bench / "local.hpp").write_text(local_override())
    (bench / "fixture_main.cpp").write_text(main)
    cmake = Path("tools/cadence_rt/CMakeLists.txt").read_text()
    cmake = patch(
        cmake,
        "${CMAKE_CURRENT_SOURCE_DIR}/../../cpp_deploy",
        str(Path("cpp_deploy").resolve()),
    )
    cmake = patch(
        cmake,
        "${CMAKE_CURRENT_SOURCE_DIR}/../pivot_rt",
        str(Path("tools/pivot_rt").resolve()),
    )
    cmake = patch(
        cmake,
        "${root}/src/main_cpp_sim.cpp",
        "${CMAKE_CURRENT_SOURCE_DIR}/fixture_main.cpp",
    )
    # Add a test-only hook to the generated backend header. It changes only
    # the external spatial force at the pelvis. The actuator path is untouched.
    cmake = patch(
        cmake,
        'overlay("${pivot}/pivot.hpp"',
        """
file(READ "${CMAKE_CURRENT_BINARY_DIR}/mujoco_backend.hpp" backend)
string(REPLACE "void step_physics() override;" "void step_physics() override;
  double horizontal_load(double fx, double fy) {
    auto* force=d_->xfrc_applied + 6 * pelvis_id_;
    force[0]=fx; force[1]=fy;
    return m_->body_subtreemass[pelvis_id_];
  }" backend "${backend}")
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/mujoco_backend.hpp" "${backend}")
overlay("${pivot}/pivot.hpp" """.rstrip(),
    )
    cmake += f'\ntarget_include_directories(g1_cadence_sim BEFORE PRIVATE "{bench.resolve()}" "{HERE.resolve()}" "{Path("tools").resolve()}" "{Path("tools/cadence_rt").resolve()}")\n'
    (bench / "CMakeLists.txt").write_text(cmake)
    subprocess.run(
        [
            "cmake",
            "-S",
            bench,
            "-B",
            build,
            "-G",
            "Ninja",
            "-DCMAKE_BUILD_TYPE=Release",
            "-DORT_LIB_DIR=" + str(Path(ort.__path__[0]) / "capi"),
            "-DMUJOCO_DIR=" + mujoco.__path__[0],
        ],
        check=True,
        timeout=60,
    )
    subprocess.run(
        ["cmake", "--build", build, "--target", "g1_cadence_sim", "-j", "3"],
        check=True,
        timeout=150,
    )
    return build / "g1_cadence_sim"


def run(exe, folder, r, mode, force, fault="normal", blackout=1600):
    need(
        mode in MODES and force in FORCES and blackout in SETS.values(),
        "Unexpected condition",
    )
    work = span.location(folder, r, mode + str(force), fault, blackout)
    work.mkdir()

    out = work / "branch.csv"
    pose = work / "branch.pose"
    args = [
        exe,
        ROOT / (r["course"] + ".mjb"),
        Path("runs/g1_relay/models") / r["actor"] / "perceptive.onnx",
        "runs/g1_relay/eval/relay_s1/meta.txt",
        "26",
        str(r["speed_cm_s"] / 100),
        "0",
        "0",
        "0.73",
        out,
        *r["flags"],
        *(["--noise"] if blackout == 1440 else []),
        "--response",
        "relay",
        "--diagnostics",
        work / "diag.csv",
        "--pose-log",
        pose,
        "--servo-report",
        work / "servo.json",
        "--drive-profile",
        "dynamic" if r["dynamic"] else "nominal",
        "--drive-report",
        work / "drive.json",
    ]
    proc = subprocess.run(
        args,
        env={
            **os.environ,
            "SPAN_MODE": "hold",
            "TIDE_ARM": mode,
            "TIDE_FORCE": str(force),
            "TIDE_LOAD": str(work / "load.csv"),
            "SPAN_BLACKOUT": str(blackout),
            "SPAN_FAULT": fault,
            "SPAN_NET": str(BLIND),
            "SPAN_AUDIT": str(work / "audit.csv"),
        },
        capture_output=True,
        text=True,
        timeout=90,
    )
    need(proc.returncode == 0, proc.stderr)
    return work


MODES = ("span", "tide")
FORCES = (0, 90, 120)
SETS = span.SETS
PULSES = ((5000, 1, 0), (9000, 0, 1), (13000, -1, 0), (17000, 0, -1))
END_MS = 22000
STOP_MS = 23000
FAULTS = span.FAULTS


def fixtures():
    need(sha(span.OUT) == SPAN_SHA, "Unexpected Span reference")
    old = json.loads(span.OUT.read_bytes())
    for k, v in old["source_sha256"].items():
        need(sha(Path(k)) == v, k)
    rows, _ = span.inputs()
    index = {(r["actor"], r["case"]): r for r in rows}
    cases = []
    for cohort, blackout in SETS.items():
        for ref in old["sets"][cohort]["episodes"]:
            if ref["hold"]["handoff_ms"] is None:
                continue
            need(ref["hold"]["handoff_ms"] == 3300, "Unexpected hold gate")
            r = index[ref["actor"], ref["case"]]
            cases.append((cohort, blackout, r, ref["hold"]))
    need(len(cases) == 24, "Missing Span transfers")
    return cases


def calibration(cases):
    return next(
        r
        for name, _, r, _ in cases
        if name == "historical" and r["actor"] == "relay_s1" and r["scene"] == "flat"
    )


def simulate(folder, cases):
    exe = compile_bench(folder)
    tasks = [
        (r, mode, n, "normal", b)
        for _, b, r, _ in cases
        for n in FORCES
        for mode in MODES
    ]
    tasks.extend((calibration(cases), "tide", 90, f, 1600) for f in FAULTS)
    with ThreadPoolExecutor(4) as pool:
        for i, work in enumerate(
            pool.map(lambda args: run(exe, folder, *args), tasks), 1
        ):
            if i % 24 == 0 or i == len(tasks):
                print(i, work.name, flush=True)


MASS_KG = 33.341142
PLANT = (
    "t",
    "x",
    "y",
    "vx_heading",
    "h_rel",
    "power_W",
    "survived",
    "stop",
    "saturated",
    "peak_ratio",
    "packet_seq",
    "left_support",
    "right_support",
    "pelvis_tilt_deg",
    "torso_tilt_deg",
)
NEGATIVE = {
    "deny": "remote_stop",
    "nan": "sensor",
    "estop": "external_estop",
    "imu": "sensor",
    "stale": "sensor",
    "bus_stop": "upstream_estop",
    "revoke": "revoked",
    "blend_stale": "sensor",
    "blend_stop": "external_estop",
}


def read_table(path, fields=None):
    with path.open() as f:
        header = next(csv.reader(f))
        columns = header if fields is None else fields
        indexes = [header.index(name) for name in columns]
        types = [
            (name, "S32" if name in ("phase", "reason") else "<f8") for name in columns
        ]
        out = np.loadtxt(f, delimiter=",", usecols=indexes, dtype=types)
    need(
        all(np.isfinite(out[k]).all() for k, kind in types if kind == "<f8"),
        "Nonfinite telemetry",
    )
    return out


def check_load(data, trip, force):
    ticks = np.arange(STOP_MS // 2)
    need(np.array_equal(data["tick"], ticks + trip), "Incorrect load clock")
    need(np.all(np.abs(data["mass"] - MASS_KG) < 1e-8), "Changed robot mass")
    x, y = np.zeros_like(ticks), np.zeros_like(ticks)
    for t, dx, dy in PULSES:
        w = slice(t // 2, t // 2 + 50)
        x[w] = dx * force
        y[w] = dy * force
    need(
        np.array_equal(data["fx"], x) and np.array_equal(data["fy"], y),
        "Incorrect load pulse",
    )


def check_control(a, post, mode, fault):
    """Independently reconstruct phases, inference ages and allowed output."""
    n = STOP_MS // 2
    need(
        len(a) == len(post) == n and np.all(post["packet_seq"] == 0),
        "Remote rearm or truncated rollout",
    )
    t = np.arange(n)
    active = int(np.count_nonzero(a["phase"] != b"damp"))
    need(active <= END_MS // 2, "Active past local budget")
    reason = a["reason"][-1].decode()
    if fault == "normal":
        need(
            reason in ("deadline", "tilt", "sensor", "upstream_estop")
            and active >= 1650,
            "Unexpected early stop",
        )
        need((reason == "deadline") == (active == END_MS // 2), "Incorrect deadline")
    else:
        target = 0 if fault == "deny" else 1550 if fault.startswith("blend_") else 2525
        need(active == target and reason == NEGATIVE[fault], "Ignored fault")
    phase = np.select(
        [t >= active, t < 1500, t < 1650], [b"damp", b"net", b"blend"], default=b"hold"
    )
    net_samples = min(active, 1650)
    need(
        np.array_equal(a["phase"], phase)
        and np.array_equal(post["stop"], t >= active)
        and np.all(a["reason"][:active] == b"none")
        and np.all(a["reason"][active:] == a["reason"][-1]),
        "Unexpected state or rearm",
    )
    need(
        np.array_equal(a["age_us"], np.where(t < net_samples, (t % 10) * 2000, 0))
        and np.array_equal(
            a["network_calls"], np.minimum(t // 10 + 1, (net_samples + 9) // 10)
        ),
        "Stale inference",
    )
    need(
        np.all((a["max_ratio"] >= 0) & (a["max_ratio"] <= 0.800001))
        and np.all(a["abs_nm"][active:] == 0)
        and np.all((a["projected"] >= 0) & (a["projected"] <= 29)),
        "Invalid torque",
    )
    for key, limit, slew in (("pitch", 11, 1), ("roll", 7, 0.8)):
        v = a[key]
        need(
            np.all(v[(phase != b"hold") | (mode == "span")] == 0),
            "Unauthorized correction",
        )
        need(
            np.max(np.abs(v)) <= limit
            and np.all(np.abs(np.diff(v[:active])) <= slew + 0.00011),
            "Unsafe slew",
        )
    return active, reason


def recovery_ms(ok):
    # The earliest complete 200 ms interval after the 100 ms pulse.
    streak = np.convolve(ok[50:].astype(int), np.ones(100, int), mode="valid")
    hits = np.flatnonzero(streak == 100)
    return int((hits[0] + 100) * 2) if len(hits) else None


def response(post, t, active, first_failure):
    start = t // 2
    if active <= start or (first_failure is not None and first_failure <= t):
        return dict(status="prior_exit")
    if active < start + 1000 or (
        first_failure is not None and first_failure <= t + 2000
    ):
        return dict(status="early_exit")
    window = post[start : start + 1000]
    base = post[start - 100 : start]
    radius = np.hypot(window["x"] - base["x"].mean(), window["y"] - base["y"].mean())
    speed = (
        np.hypot(
            window["x"] - post["x"][start - 10 : start + 990],
            window["y"] - post["y"][start - 10 : start + 990],
        )
        / 0.020
    )
    support = (window["left_support"] + window["right_support"]) > 0
    ok = (
        (radius <= 0.015)
        & (speed <= 0.05)
        & (window["pelvis_tilt_deg"] <= 12)
        & support
    )
    return dict(
        status="complete",
        peak_mm=round(1000 * float(radius.max()), 4),
        residual_mm=round(1000 * float(radius[-100:].mean()), 4),
        peak_tilt_deg=round(float(window["pelvis_tilt_deg"].max()), 4),
        unsupported_ms=2 * int(np.count_nonzero(~support)),
        settle_ms=recovery_ms(ok),
        settled_end=bool(np.all(ok[-100:])),
        abs_work_j=round(0.002 * float(window["power_W"].sum()), 5),
    )


def measure(work, mode, force, blackout, fault="normal"):
    trip = (blackout + 30) // 2
    audit = read_table(work / "audit.csv")
    rows = read_table(work / "branch.csv", PLANT)
    raw = (work / "branch.pose").read_bytes()
    check_load(read_table(work / "load.csv"), trip, force)
    need(
        len(rows) == trip + STOP_MS // 2
        and len(raw) == (len(rows) + 1) * RECORD
        and len(audit) == STOP_MS // 2 + 15,
        "Wrong horizon",
    )
    need(
        np.all(rows["survived"][:trip] == 1) and np.all(rows["stop"][:trip] == 0),
        "Failed before trip",
    )
    ticks = np.arange(blackout // 2, len(rows))
    need(
        np.array_equal(audit["tick"], ticks)
        and np.array_equal(audit["expired"], ticks >= trip)
        and np.array_equal(audit["armed"], (ticks >= trip - 10) & (fault != "deny")),
        "Changed watchdog",
    )
    post = rows[trip:]
    a = audit[15:]
    active, reason = check_control(a, post, mode, fault)
    failure = np.flatnonzero(post["survived"] == 0)
    first = int(failure[0] + 1) * 2 if len(failure) else None
    servo = json.loads((work / "servo.json").read_bytes())
    drive = json.loads((work / "drive.json").read_bytes())
    need(
        servo["bypass"] == 29 * (len(post) - active)
        and not drive["invalid_inputs"]
        and drive["peak_output_ratio"] <= 1.000001,
        "Actuator fault",
    )
    periods = {str(t): response(post, t, active, first) for t, _, _ in PULSES}
    hold = a[1650:active]
    passed = active * 2 == END_MS and (first is None or first > END_MS)
    tail = post[END_MS // 2 - 50 : END_MS // 2]
    stable = passed and np.all(
        (tail["pelvis_tilt_deg"] <= 18)
        & (tail["h_rel"] >= 0.50)
        & (np.abs(tail["vx_heading"]) <= 0.30)
        & ((tail["left_support"] + tail["right_support"]) > 0)
    )

    def prefix(ms):
        return hashlib.sha256(raw[: (trip + ms // 2 + 1) * RECORD]).hexdigest()

    return dict(
        active_ms=2 * active,
        reason=reason,
        first_failure_ms=first,
        survived_active_end=passed,
        settled_active_end=bool(stable),
        withdrawal_to_failure_ms=first - END_MS if passed and first else None,
        local_inferences=int(a["network_calls"][-1]),
        peak_ratio=float(a["max_ratio"].max()),
        max_pitch_nm=float(np.abs(a["pitch"]).max()),
        max_roll_nm=float(np.abs(a["roll"]).max()),
        active_saturated=int(post["saturated"][:active].sum()),
        full_saturated=int(post["saturated"].sum()),
        hold_projections=int(hold["projected"].sum()),
        peak_output_ratio=drive["peak_output_ratio"],
        hold_mean_abs_sum_nm=round(float(hold["abs_nm"].mean()), 4)
        if len(hold)
        else None,
        hold_abs_work_j=round(float(post["power_W"][1650:active].sum()) * 0.002, 5),
        hold_peak_tilt_deg=float(post["pelvis_tilt_deg"][1650:active].max())
        if len(hold)
        else None,
        windows=periods,
        prefix_sha256={str(t): prefix(t) for t in (3000, 3100, 3300, 5000, 5050)},
        pose_sha256=hashlib.sha256(raw).hexdigest(),
        csv_sha256=sha(work / "branch.csv"),
        audit_sha256=sha(work / "audit.csv"),
        load_sha256=sha(work / "load.csv"),
    )


def pair_stats(pairs):
    complete = [(a, b) for a, b in pairs if a["status"] == b["status"] == "complete"]
    recovered = [
        (a, b)
        for a, b in complete
        if a["settle_ms"] is not None and b["settle_ms"] is not None
    ]

    def compare(sample, key):
        if not sample:
            return None
        old = [a[key] for a, _ in sample]
        new = [b[key] for _, b in sample]
        return dict(
            span=round(statistics.median(old), 5),
            tide=round(statistics.median(new), 5),
            median_change=round(
                statistics.median(b[key] - a[key] for a, b in sample), 5
            ),
            lower=sum(b[key] < a[key] for a, b in sample),
            higher=sum(b[key] > a[key] for a, b in sample),
        )

    return dict(
        attempted=len(pairs),
        paired_complete=len(complete),
        paired_recovered=len(recovered),
        recovered=[
            sum(p[i].get("settle_ms") is not None for p in complete) for i in range(2)
        ],
        settled_end=[sum(p[i]["settled_end"] for p in complete) for i in range(2)],
        peak_mm=compare(complete, "peak_mm"),
        residual_mm=compare(complete, "residual_mm"),
        peak_tilt_deg=compare(complete, "peak_tilt_deg"),
        abs_work_j=compare(complete, "abs_work_j"),
        settle_ms=compare(recovered, "settle_ms"),
    )


def summarize(rows, force):
    pairs = [tuple(r["trials"][str(force)][m] for m in MODES) for r in rows]
    pulses = {
        str(t): [(a["windows"][str(t)], b["windows"][str(t)]) for a, b in pairs]
        for t, _, _ in PULSES
    }
    modes = {}
    for i, m in enumerate(MODES):
        trials = [p[i] for p in pairs]
        later = [
            r["withdrawal_to_failure_ms"]
            for r in trials
            if r["withdrawal_to_failure_ms"] is not None
        ]
        modes[m] = dict(
            n=len(trials),
            survived=sum(r["survived_active_end"] for r in trials),
            stable=sum(r["settled_active_end"] for r in trials),
            failed_after_withdrawal=len(later),
            withdrawal_range_ms=[min(later), max(later)] if later else None,
            active_saturated=sum(r["active_saturated"] for r in trials),
            hold_projections=sum(r["hold_projections"] for r in trials),
            max_ratio=max(r["peak_ratio"] for r in trials),
            max_pitch_nm=max(r["max_pitch_nm"] for r in trials),
            max_roll_nm=max(r["max_roll_nm"] for r in trials),
            statuses={
                k: sum(v[i]["status"] == k for w in pulses.values() for v in w)
                for k in ("prior_exit", "early_exit", "complete")
            },
        )
    return dict(
        modes=modes,
        gained=sum(
            b["survived_active_end"] and not a["survived_active_end"] for a, b in pairs
        ),
        lost=sum(
            a["survived_active_end"] and not b["survived_active_end"] for a, b in pairs
        ),
        events=pair_stats([pair for batch in pulses.values() for pair in batch]),
        by_onset={k: pair_stats(v) for k, v in pulses.items()},
    )


def aggregate(rows):
    sets = {
        "all": rows,
        "without_calibration": [r for r in rows if not r["calibration"]],
    }
    sets.update({k: [r for r in rows if r["cohort"] == k] for k in SETS})
    return {
        k: {str(n): summarize(group, n) for n in FORCES} for k, group in sets.items()
    }


def validate_pair(trials, ref):
    arms = [v for p in trials.values() for v in p.values()]
    need(
        len({u["prefix_sha256"]["3300"] for u in arms}) == 1,
        "Changed state before hold",
    )
    need(
        all(u["prefix_sha256"]["3000"] == ref["prefix_sha256"]["3000"] for u in arms),
        "Changed Span recovery",
    )
    need(
        trials["0"]["span"]["prefix_sha256"]["5000"] == ref["prefix_sha256"]["5000"],
        "Mismatch at first impulse",
    )
    for m in MODES:
        need(
            len({g[m]["prefix_sha256"]["5000"] for g in trials.values()}) == 1,
            "Load leaked before onset",
        )
    for pair in trials.values():
        need(
            pair["tide"]["load_sha256"] == pair["span"]["load_sha256"], "Unmatched load"
        )


def study(folder, *, replay=True):
    cases = fixtures()
    if replay:
        simulate(folder, cases)
    rows = []
    flat = calibration(cases)
    for cohort, b, r, ref in cases:
        trials = {}
        for f in FORCES:
            pair = {}
            for m in MODES:
                work = span.location(folder, r, m + str(f), "normal", b)
                pair[m] = measure(work, m, f, b)
            trials[str(f)] = pair
        validate_pair(trials, ref)
        rows.append(
            dict(
                actor=r["actor"],
                case=r["case"],
                cohort=cohort,
                calibration=r == flat and cohort == "historical",
                trials=trials,
            )
        )

    negative = {}
    baseline = next(x["trials"]["90"]["tide"] for x in rows if x["calibration"])
    denied = json.loads(span.OUT.read_bytes())["negative"]["deny"]
    for f in FAULTS:
        work = span.location(folder, flat, "tide90", f, 1600)
        trial = measure(work, "tide", 90, 1600, f)
        control = denied if f == "deny" else baseline
        end = "5000" if f == "deny" else str(trial["active_ms"])
        need(
            trial["prefix_sha256"][end] == control["prefix_sha256"][end],
            "Fault acted before trigger",
        )
        negative[f] = trial
    return dict(episodes=rows, negative=negative, summary=aggregate(rows))


def report(study_data):
    fields = (
        Path("tools/tide_hold.py"),
        HERE / "stabilizer.hpp",
        HERE / "load.hpp",
        Path("tools/span_handoff.py"),
        span.HERE / "local.hpp",
        Path("cpp_deploy/src/mujoco_backend.cpp"),
        Path("cpp_deploy/include/mujoco_backend.hpp"),
        Path("cpp_deploy/src/main_cpp_sim.cpp"),
        Path("tools/cadence_rt/CMakeLists.txt"),
    )
    return dict(
        source_sha256={p.as_posix(): sha(p) for p in fields},
        span_sha256=SPAN_SHA,
        controller_sha256=hashlib.sha256(local_override().encode()).hexdigest(),
        protocol=dict(
            mass_kg=MASS_KG,
            pulse_ms=100,
            force_n=list(FORCES),
            impulse_ns=[n * 0.1 for n in FORCES],
            nominal_delta_v_m_s=[round(0.1 * n / MASS_KG, 6) for n in FORCES],
            onsets=[dict(ms=t, axis_xy=[x, y]) for t, x, y in PULSES],
            blackout_start_ms=SETS,
            hold_start_ms=3300,
            active_limit_ms=END_MS,
            observation_ms=STOP_MS,
            scope="Only the 24 successful Span handoffs. Repeated disturbances on a single trajectory, never independent replicates. Causal IMU and joint feedback. Synthetic world-frame pulses at the pelvis COM, never measured hardware loads or inputs to the controller.",
            calibration="Historical flat relay_s1 only. Exploratory load and gain check before freezing. See without_calibration for the other 23 states. Earlier noisy states share scenes and seeds.",
            outcome="Survival requires no previous breach and active control through 22 s. Settling at 22 s follows the Span 100 ms posture criterion. A further second under damping explicitly observes collapse or censoring.",
            window="2 s after each scheduled onset relative to mean XY position in the preceding 200 ms. Count recovery at the end of the first continuous 200 ms after release with <=15 mm position error, <=0.05 m/s planar speed over 20 ms, <=12 degree pelvis tilt and foot support. Paired peaks require both full windows. Paired times require recovery on both arms. Work integrates absolute actuator mechanical power, not electrical consumption.",
        ),
        **study_data,
    )


def save(data, out):
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes((json.dumps(data, allow_nan=False, indent=2) + "\n").encode())
    for key, groups in data["summary"].items():
        for force, g in groups.items():
            s = g["events"]
            print(
                key,
                force,
                [m["survived"] for m in g["modes"].values()],
                g["gained"],
                g["lost"],
                s["paired_complete"],
                s["recovered"],
                s["peak_mm"],
                s["settle_ms"],
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="tide-hold-") as tmp:
        save(report(study(Path(tmp))), args.out)
