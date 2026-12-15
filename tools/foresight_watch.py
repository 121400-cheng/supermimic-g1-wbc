"""Foresight drive-side timeout. Replay clocks, inject faults, then roll out the latched stop."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import os
import statistics
import itertools
import json
from pathlib import Path
import subprocess
import tempfile

from tools import cadence_watch as old

HERE = Path("tools/foresight_watch")
OUT = Path("review/g1-foresight/watch.json")
MS = old.MS
EPOCH = 1_000 * MS
VALID = 8_000 * MS
BOUND = 250_000 + (VALID // 1_000_000) * 100
SOURCES = [
    Path(__file__),
    HERE / "drive.hpp",
    HERE / "fixture.hpp",
    HERE / "probe.cpp",
    old.HERE / "watch.hpp",
    Path("tools/cadence_watch.py"),
    Path("tools/pivot_live.py"),
]


@dataclass(frozen=True)
class Scenario:
    run: old.Run
    estimate: int = 8 * MS
    offset: int = 250_000  # residual to the assumed estimate at sync
    ppm: int = 100
    phase: int = 0
    period: int = MS
    bound: int = BOUND
    masked: bool = False  # timer starved together with the receiver

    def remote(self, elapsed):
        # Integer timestamp conversion. Only the test harness knows offset/drift.
        return (
            EPOCH
            + elapsed
            + self.estimate
            + self.offset
            + elapsed * self.ppm // 1_000_000
        )


def compile_probe(root):
    exe = root / "guard"
    subprocess.run(
        [
            "g++",
            "-std=c++20",
            "-O2",
            "-Wall",
            "-Wextra",
            "-Wpedantic",
            "-Werror",
            "-pthread",
            HERE / "probe.cpp",
            "-o",
            exe,
        ],
        check=True,
        timeout=60,
    )
    return exe


def replay(exe, plans):
    stream = []
    for s in plans:
        r = s.run
        f, t = r.masked if s.masked else (0, 0)
        stream.append(
            f"{r.end} {s.phase} {s.period} {f} {t} {s.estimate} {s.bound} {len(r.events)}\n"
        )
        for wall, _, seq, policy, source, sent in r.events:
            stream.append(
                f"{wall} {seq} {policy} {s.remote(source)} {s.remote(sent)}\n"
            )
    proc = subprocess.run(
        [exe],
        input="".join(stream),
        capture_output=True,
        text=True,
        check=True,
        timeout=90,
    )
    records = []
    for s, line in zip(plans, proc.stdout.splitlines(), strict=True):
        why, *fields = line.split()
        stop, polls, reject, *ids = map(int, fields)
        end = s.run.end if why == "none" else stop
        need(
            ids == sorted(set(ids))
            and (not ids or 0 <= ids[0] <= ids[-1] < len(s.run.events))
            and 0 <= end <= s.run.end,
            "Unexpected event order",
        )
        records.append(
            dict(
                reason=why,
                stop_ns=None if why == "none" else end,
                polls=polls,
                accepted=len(ids),
                rejected=reject,
                censored_ns=s.run.end - end,
                **old.exposure(s.run, ids, end),
            )
        )
    return records


def capture():
    raw = old.ROOT / "live.csv.gz"
    need(sha(raw) == old.INPUT, "Unknown Pivot trace")
    groups = old.live.decode(raw.read_bytes())
    logs = [old.capture(g) for g in groups]
    need(len(logs) == 12 and all(run.end < VALID for run in logs), "Bad trace scope")
    return logs


def sweep(exe, logs):
    reference = json.loads(old.OUT.read_bytes())
    base = reference["observed"]["episodes"]
    for r, v in zip(logs, base, strict=True):
        metrics = old.exposure(r, range(len(r.events)), r.end)
        need(all(v[k] == x for k, x in metrics.items()), "Prior exposure changed")
    exact = replay(
        exe, [Scenario(r, estimate=0, offset=0, ppm=0, bound=0) for r in logs]
    )
    need(
        exact == reference["profiles"]["reserved"]["episodes"],
        "Shared clock regression",
    )
    results = []
    for estimate, error, ppm in itertools.product(
        (-8 * MS, 8 * MS), (-250_000, 250_000), (-100, 100)
    ):
        records = replay(exe, [Scenario(r, estimate, error, ppm) for r in logs])
        stops = [i for i, v in enumerate(records) if v["reason"] != "none"]
        results.append(
            dict(
                estimated_offset_ns=estimate,
                sync_residual_ns=error,
                drift_ppm=ppm,
                stop_episodes=stops,
                added_stops=sum(not base[i]["original_stop"] for i in stops),
                no_prior_exposure_stops=sum(not base[i]["over_age_ns"] for i in stops),
                censored_ns=sum(r["censored_ns"] for r in records),
                episodes=records,
                **old.total(records),
            )
        )
    # Additional paired phase experiment on the one trace previously exhibiting over-age writes.
    phases = list(range(0, 2 * MS, MS // 50))
    p = replay(exe, [Scenario(logs[9], phase=phase, period=2 * MS) for phase in phases])
    return dict(
        rows=sum(len(r.events) for r in logs),
        shared_clock_matches=len(exact),
        baseline_total=old.total(base),
        corners=results,
        phase_sweep=dict(
            period_ns=2 * MS,
            step_ns=MS // 50,
            over_age_runs=sum(v["over_age_ns"] > 0 for v in p),
            stops_ns=[x["stop_ns"] for x in p],
            peak_hold_ns=max(v["peak_hold_ns"] for v in p),
        ),
    )


def faults(exe):
    runs = old.injection()
    result = {}
    for k, (r, why, rejected) in runs.items():
        receiver, drive = replay(exe, [Scenario(r, masked=True), Scenario(r)])
        # A rollback in the host's receive clock has no effect on the independent drive clock.
        need(
            drive["reason"] == ("none" if k == "receiver_clock_jump_back" else why)
            and drive["rejected"] == rejected,
            "Fault mismatch: " + k,
        )
        result[k] = dict(shared_poll=receiver, independent=drive)
    stalled = runs["receiver_stall_54ms"][0]
    # Explicit negative controls: the motor loop misses its own deadlines, or an
    # unmodelled positive skew still fits within the nominal packet path delay.
    overrun, skew, tight, expired = replay(
        exe,
        [
            Scenario(stalled, masked=True),
            Scenario(stalled, offset=5 * MS),
            Scenario(runs["nominal"][0], bound=30 * MS),
            Scenario(old.Run([], VALID)),
        ],
    )
    need(
        overrun["over_age_ns"] > 0
        and skew["over_age_ns"] > 0
        and tight["reason"] == "expired_hold"
        and expired["reason"] == "sync_expired",
        "Missing negative control",
    )
    return dict(
        cases=result,
        drive_also_stalled=overrun,
        offset_residual_plus_5ms=skew,
        excessive_uncertainty_30ms=tight,
        expired_anchor=expired,
    )


def threads(exe):
    text = subprocess.check_output([exe, "--thread"], text=True, timeout=15)
    records = []
    for line in text.splitlines():
        why, *fields = line.split()
        resume, *ticks = map(int, fields)
        threshold = 58 * MS - 16 * MS - (BOUND - 250_000)
        need(
            ticks == sorted(ticks)
            and ticks[-1] >= threshold
            and all(t < threshold for t in ticks[:-1])
            and why == ("expired_hold" if len(ticks) > 1 else "stale_packet"),
            "Thread clock trace mismatch",
        )
        records.append(
            dict(
                reason=why,
                receiver_wake_ns=resume,
                poll_ns=ticks,
                age_ns=16 * MS + ticks[-1],
                accepted=len(ticks) > 1,
                before_wake=ticks[-1] < resume,
                exposure_ns=max(0, ticks[-1] - 44 * MS) if len(ticks) > 1 else 0,
            )
        )
    need(len(records) == 8, "Incomplete concurrent trials")
    return records


ROOT = Path("runs/g1_cadence/eval")
SUMMARY = "b12347fa71602cd48f1493e72b68be6ad9089b1be2ed394a7e084876297f5aee"
MATRIX = "832c86e1567619a1417287cd27e7738f4b3d763e727c5eb0ca9981dfdcf3f991"
RECORD = 37 * 8


def need(ok, msg):
    if not ok:
        raise ValueError(msg)


def sha(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def patch(source, old, new):
    need(source.count(old) == 1, "Unexpected Cadence overlay: " + old)
    return source.replace(old, new)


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
        '#include "command_transport.hpp"\n#include "fixture.hpp"',
    )
    main = patch(
        main,
        "CommandTransport transport(opt.link, idle);",
        "CommandTransport transport(opt.link, idle);\n  foresight::watch::Fixture fixture;",
    )
    main = patch(
        main,
        "const auto& rx = transport.push(out, ctrl.action_source_us(), rx_now);",
        "const auto& delivered = transport.push(out, ctrl.action_source_us(), rx_now);\n    const auto& rx = fixture.apply(k, delivered, cfg.kd_estop);",
    )
    main = patch(
        main,
        "if (!a.survived || applied.estop_active) break;",
        "if (fixture.done(k)) break;",
    )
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
    cmake += f'\ntarget_include_directories(g1_cadence_sim BEFORE PRIVATE "{HERE.resolve()}" "{Path("tools/cadence_rt").resolve()}")\n'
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


def snapshot(rows, step):
    row = rows[step - 1]
    return dict(
        pelvis_height_m=float(row["z_pelvis"]),
        tilt_deg=float(row["pelvis_tilt_deg"]),
        torso_deg=float(row["torso_tilt_deg"]),
        x_m=float(row["x"]),
        y_m=float(row["y"]),
    )


def motion(rows, trip):
    need(len(rows) == trip + 400, "Wrong damping horizon")
    need(
        all(int(r["stop"]) == int(t >= trip) for t, r in enumerate(rows)),
        "Damping not latched",
    )
    need(
        all(abs(float(r["t"]) - (t + 1) * 0.002) < 1e-8 for t, r in enumerate(rows)),
        "MuJoCo clock",
    )
    need(all(int(r["survived"]) for r in rows[:trip]), "Unstable before stop")
    need(
        len(set(r["packet_seq"] for r in rows[799:])) == 1,
        "Command changed after blackout",
    )
    before = rows[799]
    age = int(before["applied_age_us"]) // 1000
    peak = age + 2 * (trip - 799)
    after = rows[trip:]
    fail = next((i * 2 for i, r in enumerate(after, 1) if not int(r["survived"])), None)
    return dict(
        trip_ms=trip * 2,
        peak_hold_ms=peak,
        over_age_ms=max(0, peak - 60),
        last_source_ms=1598 - age,
        first_failed_survival_ms=fail,
        max_pelvis_tilt_deg=max(float(r["pelvis_tilt_deg"]) for r in after),
        min_pelvis_height_m=min(float(r["z_pelvis"]) for r in after),
        saturated_joint_ticks=sum(int(r["saturated"]) for r in after),
        trajectory={
            str(t): snapshot(rows, trip + t // 2) for t in (0, 100, 200, 400, 800)
        },
    )


def branch(exe, folder, r, mode):
    work = folder / (r["actor"] + "_" + r["case"] + "_" + mode)
    work.mkdir()
    out = work / "branch.csv"
    pose = work / "branch.pose"
    args = [
        exe,
        ROOT / (r["course"] + ".mjb"),
        Path("runs/g1_relay/models") / r["actor"] / "perceptive.onnx",
        "runs/g1_relay/eval/relay_s1/meta.txt",
        str(r["duration_s"]),
        str(r["speed_cm_s"] / 100),
        "0",
        "0",
        "0.73",
        out,
        *r["flags"],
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
        env={**os.environ, "FORESIGHT_GUARD": mode},
        capture_output=True,
        text=True,
        timeout=90,
    )
    need(proc.returncode == 0, proc.stderr)
    with out.open() as file:
        rows = list(csv.DictReader(file))
    trip = next(i for i, r in enumerate(rows) if r["stop"] == "1")
    expected = 815 if mode == "drive" else 827
    need(trip == expected, "Trip instant")
    raw = pose.read_bytes()
    need(len(raw) == (len(rows) + 1) * RECORD, "Pose size")
    need(
        raw[: 801 * RECORD] == (ROOT / r["pose"]).read_bytes()[: 801 * RECORD],
        "Original trajectory changed",
    )
    need(
        json.loads((work / "servo.json").read_bytes())["bypass"] == 29 * 400,
        "Servo damping bypass",
    )
    return dict(
        **motion(rows, trip),
        csv_sha256=sha(out),
        pose_sha256=sha(pose),
        shared_prefix_sha256=hashlib.sha256(raw[: 816 * RECORD]).hexdigest(),
    )


def select(rows):
    return [
        r
        for r in rows
        if r["actor"] in ("relay_s1", "relay_s2")
        and r["profile"] == "combined"
        and r["group"] in ("dynamic", "primary", "nongap")
        and not r.get("stress")
    ]


def summary(rows):
    fails = [
        r["first_failed_survival_ms"]
        for r in rows
        if r["first_failed_survival_ms"] is not None
    ]
    return dict(
        n=len(rows),
        failed_within_ms={
            str(k): sum(t <= k for t in fails) for k in (100, 200, 400, 800)
        },
        median_failure_ms_among_failed=statistics.median(fails) if fails else None,
        median_max_pelvis_tilt_deg=statistics.median(
            r["max_pelvis_tilt_deg"] for r in rows
        ),
        over_age_ms=sum(r["over_age_ms"] for r in rows),
        peak_hold_ms=max(r["peak_hold_ms"] for r in rows),
    )


def rollout(folder):
    need(
        sha(ROOT / "matrix.json") == MATRIX and sha(ROOT / "summary.json") == SUMMARY,
        "Stale physics data",
    )
    matrix = json.loads((ROOT / "matrix.json").read_bytes())
    rows = select(json.loads((ROOT / "summary.json").read_bytes())["episodes"])
    need(len(rows) == 24, "Incomplete motion fixtures")
    for name, h in matrix["protocol"]["sources"].items():
        need(sha(Path(name)) == h, name)
    for course in {r["course"] for r in rows}:
        need(
            sha(ROOT / (course + ".mjb")) == matrix["scenes"][course]["sha256"], course
        )
    for r in rows:
        need(sha(ROOT / r["pose"]) == r["pose_sha256"], r["pose"])
    for actor in ("relay_s1", "relay_s2"):
        need(
            sha(Path("runs/g1_relay/models") / actor / "perceptive.onnx")
            == matrix["protocol"]["models"][actor],
            actor,
        )
    exe = compile_bench(folder)
    modes = ("receiver", "drive")

    def pair(r):
        results = {m: branch(exe, folder, r, m) for m in modes}
        need(
            len({v["shared_prefix_sha256"] for v in results.values()}) == 1,
            "Early divergence",
        )
        return dict(actor=r["actor"], case=r["case"], group=r["group"], **results)

    with ThreadPoolExecutor(3) as pool:
        records = list(pool.map(pair, rows))
    return dict(
        summary_sha256=SUMMARY,
        matrix_sha256=MATRIX,
        control_meta_sha256=sha(Path("runs/g1_relay/eval/relay_s1/meta.txt")),
        modes={m: summary([x[m] for x in records]) for m in modes},
        episodes=records,
        protocol="Separate deterministic MuJoCo branches, all combined/no-extra-noise Relay s1+s2 primary, dynamic and non-gap cases in Cadence. "
        "2 ms integration. Receiver blackout [1600,1654) ms, last packet held at the drive. Synthetic sender +8.25 ms, +100 ppm; estimated +8 ms. "
        "Both guards apply the same uncertainty bound. Receiver cannot poll during blackout. Drive polls every physics tick. "
        "Continue with original latched damping command for 800 ms after the trip even after first survival failure. "
        "Trajectories match historical poses through blackout start and each other through drive trip. "
        "Snapshot times and first failure are relative to each guard trip. Survival uses original height, tilt and drop conditions. "
        "No recovery policy. Motor lag and drive caps remain active, original ServoStress bypasses backlash and passive drag during damping.",
    )


def build(path):
    with tempfile.TemporaryDirectory(prefix="g1-foresight-watch-") as tmp:
        folder = Path(tmp)
        exe = compile_probe(folder)
        clock = sweep(exe, capture())
        cases = faults(exe)
        records = threads(exe)
        motion = rollout(folder)
        digest = sha(exe)
    report = dict(
        source_sha256={
            p.resolve().relative_to(Path.cwd()).as_posix(): sha(p) for p in SOURCES
        },
        inputs={str(v.as_posix()): sha(v) for v in (old.ROOT / "live.csv.gz", old.OUT)},
        probe_sha256=digest,
        clock=clock,
        faults=cases,
        threaded=records,
        physical=motion,
        protocol=dict(
            max_age_ns=old.LIMIT,
            reserve_ns=2 * MS,
            sync_window_ns=VALID,
            max_residual_ns=250_000,
            max_relative_ppm=100,
            uncertainty_ns=BOUND,
            replay="Rebase the 12 Pivot monotonic captures. Retain original source times for exposure. "
            "Estimate of remote minus drive offset +/-8 ms. Inject +/-250 us residual and +/-100 ppm "
            "relative drift at each corner. Interpret source and transmit stamps at their earliest "
            "possible local times using a fixed 1.05 ms uncertainty for the 8 s validity window. "
            "Local drive clock is the time reference. Poll every 1 ms, also check before every packet. "
            "No right-side extrapolation beyond stop or original end. Added stops are relative to observed stop flags. "
            "Sweep trace 9 at 2 ms poll, 100 phase origins, +8.25 ms actual offset, +100 ppm.",
            faults="Cadence synthetic injections. Unless varied, anchor estimate +8 ms, residual +250 us, drift +100 ppm. "
            "Shared poll and independent use the same drive clock and rules. Only shared polling is masked by receiver stalls. "
            "An upstream receiver clock jump does not modify original source stamps or drive time.",
            threaded="Eight real WSL steady-clock trials. Simulated transport thread sleeps 85 ms after one "
            "16 ms-old publication. Drive thread polls every nominal 1 ms. No hard bound on wakeups.",
            limits="Independent execution, sync quality and local clock stability are assumptions. "
            "No measured hardware drift, MCU implementation, network delays or proof of safe posture. "
            "Power and braking limitations after damping remain simulation hypotheses.",
        ),
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes((json.dumps(report, indent=2, allow_nan=False) + "\n").encode())
    print(
        "Clock",
        [
            (x["stop_episodes"], x["added_stops"], x["over_age_ns"])
            for x in clock["corners"]
        ],
    )
    print("Thread ages ns", [r["age_ns"] for r in records])
    print("Physical", motion["modes"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=OUT)
    build(p.parse_args().out)
