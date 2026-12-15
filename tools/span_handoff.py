"""Span: a sensor-gated transfer from local ONNX stabilization to local impedance control."""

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

from tools import arc_recovery as arc
from tools.arc_recovery import parent, BLIND, BLIND_SHA
from tools.foresight_watch import ROOT, RECORD, patch, sha, need

HERE = Path("tools/span_handoff")
OUT = Path("review/g1-span/handoff.json")
ARC_SHA = "7d45da1857359bfff155537af49b180977283a740739d360d285955cdbecc019"
MODES = ("cut", "net", "hold")
WINDOWS = (3000, 4000, 5000, 8000, 10000, 11000)
FAULTS = (
    "deny",
    "nan",
    "stale",
    "estop",
    "revoke",
    "imu",
    "bus_stop",
    "blend_stale",
    "blend_stop",
)
SETS = {"historical": 1600, "earlier_noisy": 1440}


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


def location(folder, r, mode, fault, blackout):
    return folder / (
        str(blackout) + "_" + r["actor"] + "_" + r["case"] + "_" + mode + fault
    )


def run(exe, folder, r, mode, fault="normal", blackout=1600):
    work = location(folder, r, mode, fault, blackout)
    work.mkdir()

    out = work / "branch.csv"
    pose = work / "branch.pose"
    args = [
        exe,
        ROOT / (r["course"] + ".mjb"),
        Path("runs/g1_relay/models") / r["actor"] / "perceptive.onnx",
        "runs/g1_relay/eval/relay_s1/meta.txt",
        "13",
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
            "SPAN_MODE": mode,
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


def verify_local(audit, mode):
    """Check inference cutoff and the one-way local state machine on every tick."""
    need(len(audit) == WINDOWS[-1] // 2, "Incomplete local trace")
    active = 0
    gate = None
    complete = None
    reason = None
    calls = 0
    for j, a in enumerate(audit):
        phase = a["phase"]
        if phase == "damp":
            if reason is None:
                reason = a["reason"]
            need(
                a["reason"] == reason and reason != "none" and int(a["age_us"]) == 0,
                "Unlatched damping",
            )
        else:
            need(reason is None and a["reason"] == "none", "Rearmed local controller")
            need(j < (1500 if mode == "cut" else 5000), "Overran active deadline")
            if mode == "hold" and gate is None and int(a["gate_start"]) >= 0:
                need(
                    j >= 1500
                    and j % 10 == 0
                    and float(a["gyro"]) <= 0.50
                    and float(a["speed"]) <= 0.65
                    and float(a["tilt"]) >= 0.966,
                    "Invalid handoff gate",
                )
                gate = j
            need(int(a["gate_start"]) == (-1 if gate is None else gate), "Changed gate")
            expected = (
                "net" if gate is None else ("blend" if j < gate + 150 else "hold")
            )
            need(phase == expected, "Invalid handoff order")
            if phase == "hold":
                if complete is None:
                    complete = j
                need(int(a["age_us"]) == 0, "Reused network command in hold")
            else:
                calls += int(j % 10 == 0)
                need(int(a["age_us"]) == (j % 10) * 2000, "Stale network command")
            active += 1
        need(
            int(a["network_calls"]) == calls
            and 0 <= float(a["max_ratio"]) <= 0.800001
            and 0 <= int(a["projected"]) <= 29
            and float(a["abs_nm"]) >= 0,
            "Unaccounted inference or excessive estimated torque",
        )
    need(reason is not None and active <= 5000, "Missing forced withdrawal")
    return active, gate, complete, reason


def measure(work, mode, fault="normal", blackout=1600):
    trip = (blackout + 30) // 2
    with (work / "audit.csv").open() as f:
        audit = list(csv.DictReader(f))
    with (work / "branch.csv").open() as f:
        rows = list(csv.DictReader(f))
    raw = (work / "branch.pose").read_bytes()
    need(
        len(rows) == trip + WINDOWS[-1] // 2
        and len(raw) == (len(rows) + 1) * RECORD
        and len(audit) == len(rows) - blackout // 2,
        "Wrong physical horizon",
    )
    need(
        all(
            int(a["tick"]) == i
            and int(a["expired"]) == (i >= trip)
            and int(a["armed"]) == (i >= trip - 10 and fault != "deny")
            and int(rows[i]["stop"]) == (a["phase"] == "damp")
            and (a["phase"] == "remote") == (i < trip)
            for i, a in enumerate(audit, blackout // 2)
        ),
        "Watchdog mismatch",
    )
    post = rows[trip:]
    local = audit[15:]
    need(all(int(r["survived"]) for r in rows[:trip]), "Pre-existing fall")
    need(all(int(r["packet_seq"]) == 0 for r in post), "Unexpected remote control")
    active, gate, complete, reason = verify_local(local, mode)
    if fault != "normal":
        when = 0 if fault == "deny" else (1550 if fault.startswith("blend_") else 2250)
        why = {
            "estop": "external_estop",
            "blend_stop": "external_estop",
            "revoke": "revoked",
            "deny": "remote_stop",
            "bus_stop": "upstream_estop",
        }.get(fault, "sensor")
        need(active == when and reason == why, "Injected fault ignored")
        if when:
            need(
                local[when - 1]["phase"] == ("blend" if when == 1550 else "hold"),
                "Injected in wrong phase",
            )
    servo = json.loads((work / "servo.json").read_bytes())
    drive = json.loads((work / "drive.json").read_bytes())
    need(
        servo["bypass"] == 29 * (len(post) - active)
        and not drive["invalid_inputs"]
        and drive["peak_output_ratio"] <= 1.000001,
        "Actuator accounting",
    )
    failure = next(
        (2 * i for i, r in enumerate(post, 1) if not int(r["survived"])), None
    )
    windows = {}
    for t in WINDOWS:
        end = post[t // 2 - 50 : t // 2]
        survives = failure is None or failure > t
        windows[str(t)] = dict(
            survived=survives,
            settled=survives
            and all(
                float(r["pelvis_tilt_deg"]) <= 18
                and float(r["h_rel"]) >= 0.50
                and abs(float(r["vx_heading"])) <= 0.30
                and (int(r["left_support"]) or int(r["right_support"]))
                for r in end
            ),
            tilt_deg=float(end[-1]["pelvis_tilt_deg"]),
            height_m=float(end[-1]["h_rel"]),
            vx_m_s=float(end[-1]["vx_heading"]),
        )

    def prefix(ms):
        return hashlib.sha256(raw[: (trip + ms // 2 + 1) * RECORD]).hexdigest()

    hold = local[complete:active] if complete is not None else []
    captures = [0, 3000, 5000] + ([3100, 4500] if mode == "hold" else [])
    return dict(
        active_ms=2 * active,
        reason=reason,
        first_failure_ms=failure,
        start_ms=None if gate is None else 2 * gate,
        handoff_ms=None if complete is None else 2 * complete,
        gate=None
        if gate is None
        else {key: float(local[gate][key]) for key in ("gyro", "speed", "tilt")},
        local_inferences=int(local[-1]["network_calls"]),
        hold_ms=2 * len(hold),
        hold_mean_abs_sum_nm=statistics.mean(float(a["abs_nm"]) for a in hold)
        if hold
        else None,
        max_age_us=max(int(a["age_us"]) for a in local),
        peak_local_ratio=max(float(a["max_ratio"]) for a in local),
        peak_output_ratio_full=drive["peak_output_ratio"],
        projected_joint_ticks=sum(int(a["projected"]) for a in local),
        active_saturated=sum(int(r["saturated"]) for r in post[:active]),
        hold_saturated=sum(int(r["saturated"]) for r in post[complete:active])
        if hold
        else 0,
        full_saturated=sum(int(r["saturated"]) for r in post),
        windows=windows,
        prefix_sha256={str(t): prefix(t) for t in captures},
        pose_sha256=hashlib.sha256(raw).hexdigest(),
        csv_sha256=sha(work / "branch.csv"),
        audit_sha256=sha(work / "audit.csv"),
    )


def summarize(rows):
    def alive(r, t):
        return r["first_failure_ms"] is None or r["first_failure_ms"] > t

    at_3 = [r for r in rows if alive(r, 3000)]
    at_10 = [r for r in at_3 if alive(r, 10000)]
    handed = [
        r for r in at_3 if r["handoff_ms"] is not None and alive(r, r["handoff_ms"])
    ]
    after = [
        r["first_failure_ms"] - r["active_ms"]
        for r in at_3
        if r["reason"] == "deadline"
        and alive(r, r["active_ms"])
        and r["first_failure_ms"] is not None
    ]
    return dict(
        windows={
            str(t): dict(
                survived=sum(alive(r, t) for r in rows),
                settled=sum(r["windows"][str(t)]["settled"] for r in rows),
            )
            for t in WINDOWS
        },
        n=len(rows),
        alive_3000=len(at_3),
        started=sum(r["start_ms"] is not None for r in at_3),
        transferred_alive=len(handed),
        transferred_and_alive_10000=sum(
            alive(r, 10000) and r["active_ms"] == 10000 for r in handed
        ),
        lost_3000_to_10000=len(at_3) - len(at_10),
        failed_after_deadline=len(after),
        post_deadline_range_ms=[min(after), max(after)] if after else None,
        median_calls_among_3s_survivors=statistics.median(
            r["local_inferences"] for r in at_3
        )
        if at_3
        else None,
        median_hold_abs_sum_nm=statistics.median(
            r["hold_mean_abs_sum_nm"] for r in handed
        )
        if handed
        else None,
        active_saturated=sum(r["active_saturated"] for r in rows),
        hold_saturated=sum(r["hold_saturated"] for r in rows),
        peak_local_ratio=max(r["peak_local_ratio"] for r in rows),
        max_age_us=max(r["max_age_us"] for r in rows),
        stop_reasons={
            k: sum(r["reason"] == k for r in rows)
            for k in sorted(set(r["reason"] for r in rows))
        },
    )


def inputs():
    need(sha(arc.OUT) == ARC_SHA and sha(BLIND) == BLIND_SHA, "Changed Arc inputs")
    old = json.loads(arc.OUT.read_bytes())
    for k, h in old["source_sha256"].items():
        need(sha(Path(k)) == h, k)
    need(sha(parent.OUT) == old["watch_sha256"], "Parent watchdog mismatch")
    need(
        sha(ROOT / "summary.json") == parent.SUMMARY
        and sha(ROOT / "matrix.json") == parent.MATRIX,
        "Cadence mismatch",
    )
    matrix = json.loads((ROOT / "matrix.json").read_bytes())
    for k, h in matrix["protocol"]["sources"].items():
        need(sha(Path(k)) == h, k)
    watch = json.loads(parent.OUT.read_bytes())
    need(
        sha(Path("runs/g1_relay/eval/relay_s1/meta.txt"))
        == watch["physical"]["control_meta_sha256"],
        "Metadata mismatch",
    )
    rows = parent.select(json.loads((ROOT / "summary.json").read_bytes())["episodes"])
    lookup = {(r["actor"], r["case"]): r for r in old["episodes"]}
    need(
        len(rows) == len(lookup) == 24
        and set(lookup) == {(r["actor"], r["case"]) for r in rows},
        "Incomplete conditions",
    )
    for key in {r["course"] for r in rows}:
        need(sha(ROOT / (key + ".mjb")) == matrix["scenes"][key]["sha256"], key)
    for actor in ("relay_s1", "relay_s2"):
        need(
            sha(Path("runs/g1_relay/models") / actor / "perceptive.onnx")
            == matrix["protocol"]["models"][actor],
            actor,
        )
    return rows, lookup


def check_pair(branches, ref=None):
    need(
        len({v["prefix_sha256"]["3000"] for v in branches.values()}) == 1
        and len({v["prefix_sha256"]["0"] for v in branches.values()}) == 1,
        "Divergent preconditions",
    )
    if ref is not None:
        need(
            branches["hold"]["prefix_sha256"]["3000"]
            == ref["blind3"]["first_3000_sha256"],
            "Changed Arc recovery",
        )
        for name, source in (("cut", "blind3"), ("net", "blind5")):
            need(
                branches[name]["prefix_sha256"]["5000"] == ref[source]["pose_sha256"],
                "Changed Arc baseline",
            )


def summarize_set(episodes):
    stats = {name: summarize([r[name] for r in episodes]) for name in MODES}

    def survivor(r, name):
        return r[name]["windows"]["10000"]["survived"]

    paired = {
        name: dict(
            gained=sum(survivor(r, "hold") and not survivor(r, name) for r in episodes),
            lost=sum(not survivor(r, "hold") and survivor(r, name) for r in episodes),
        )
        for name in ("cut", "net")
    }
    return dict(episodes=episodes, modes=stats, hold_vs_10000=paired)


def study(folder, *, replay=True):
    rows, lookup = inputs()
    flat = next(r for r in rows if r["actor"] == "relay_s1" and r["scene"] == "flat")
    if replay:
        exe = compile_bench(folder)
        jobs = [
            (r, m, "normal", b) for b in SETS.values() for r in rows for m in MODES
        ] + [(flat, "hold", f, 1600) for f in FAULTS]
        with ThreadPoolExecutor(4) as pool:
            list(pool.map(lambda task: run(exe, folder, *task), jobs))
    sets = {}
    for name, blackout in SETS.items():
        episodes = []
        for r in rows:
            branches = {
                mode: measure(
                    location(folder, r, mode, "normal", blackout),
                    mode,
                    "normal",
                    blackout,
                )
                for mode in MODES
            }
            check_pair(
                branches, lookup[r["actor"], r["case"]] if blackout == 1600 else None
            )
            episodes.append(dict(actor=r["actor"], case=r["case"], **branches))
        sets[name] = summarize_set(episodes)
    need(
        all(
            a["hold"]["prefix_sha256"]["0"] != b["hold"]["prefix_sha256"]["0"]
            for a, b in zip(*(v["episodes"] for v in sets.values()), strict=True)
        ),
        "Repeated validation prefix",
    )
    faults = {
        f: measure(location(folder, flat, "hold", f, 1600), "hold", f) for f in FAULTS
    }
    ref = lookup[flat["actor"], flat["case"]]
    base = next(
        r["hold"]
        for r in sets["historical"]["episodes"]
        if r["case"] == flat["case"] and r["actor"] == flat["actor"]
    )
    need(
        faults["deny"]["prefix_sha256"]["5000"] == ref["damp"]["pose_sha256"],
        "Authorization failure",
    )
    for f in FAULTS[1:]:
        t = "3100" if f.startswith("blend_") else "4500"
        need(
            faults[f]["prefix_sha256"][t] == base["prefix_sha256"][t], "Premature fault"
        )
    return dict(sets=sets, negative=faults)


def report(study_result):
    return dict(
        source_sha256={
            k.as_posix(): sha(k)
            for k in (
                HERE / "local.hpp",
                Path("tools/span_handoff.py"),
                arc.HERE / "local.hpp",
                Path("tools/arc_recovery.py"),
            )
        },
        arc_sha256=ARC_SHA,
        blind_sha256=BLIND_SHA,
        summary_sha256=parent.SUMMARY,
        matrix_sha256=parent.MATRIX,
        protocol=dict(
            blackout_start_ms=SETS,
            blackout_duration_ms=54,
            trip_after_blackout_ms=30,
            observation_ms=11000,
            deadline_ms=dict(cut=3000, net=10000, hold=10000),
            gate=dict(
                first_ms=3000,
                interval_ms=20,
                history_ms=160,
                blend_ms=300,
                min_vertical_gravity=0.966,
                max_rms_gyro_rad_s=0.50,
                max_rms_leg_waist_speed_rad_s=0.65,
            ),
            scope="SIL only. Two Relay seeds on the same 12 historical condition templates. Earlier noisy probes use an unseen trip time and additive observation noise on the same courses. Not new terrain or hardware.",
            control="After an irreversible remote age trip, the authorized local blind policy asks for zero planar speed and 0.73 m pelvis height. Cut goes to damping at 3 s, net continues and hold transfers when the state gate accepts. In hold only active PD and ankle IMU feedback remain. Inference counts are local only. No compute deadlines measured.",
            effort="Hold mean sum of absolute requested joint torques in Nm before motor dynamics. This is not power, energy, or measured output torque. Active demand is projected to 80% of per-joint ratings using measured state; the simulated drive enforces physical saturation separately.",
            outcome="First survival breach is permanent in the score. Settling additionally requires last 100 ms continuous support by at least one foot, pelvis tilt <=18 deg, relative height >=0.50 m and absolute heading speed <=0.30 m/s. Deadlines switch all active branches to latched damping. A 10 s survivor is still powered, with only one further second of observation after withdrawal.",
        ),
        **study_result,
    )


def save(data, out):
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes((json.dumps(data, indent=2, allow_nan=False) + "\n").encode())
    for name, group in data["sets"].items():
        print(name, group["hold_vs_10000"])
        for arm, stats in group["modes"].items():
            print(
                arm,
                [w["survived"] for w in stats["windows"].values()],
                stats["transferred_alive"],
                stats["post_deadline_range_ms"],
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="span-handoff-") as tmp:
        save(report(study(Path(tmp))), args.out)
