"""Reach. Support-aware deceleration and an independent recovery challenge."""

from __future__ import annotations
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile
import statistics
import numpy as np
from tools import tide_hold as tide
from tools.tide_hold import span, SETS, FAULTS, ROOT, BLIND, RECORD, patch, need, sha

HERE = Path("tools/reach_hold")
OUT = Path("review/g1-reach/hold.json")
TIDE_SHA = "d2644ae8f597ec38b58733bb698fd008a25a2f654a7d53a36f5648e9692a54c0"
MODES = ("tide", "coast", "brace")
FORCES = (0, 110)
PULSES = ((4820, 0.6, -0.8), (7140, 0.0, -1.0), (9880, -0.8, 0.6), (12080, 0.0, 1.0))


def local_override():
    source = tide.local_override()
    for old, new in (
        (
            '#include "stabilizer.hpp"',
            '#include "tide_hold/stabilizer.hpp"\n#include "support.hpp"',
        ),
        (
            'const bool enabled_=std::string(setting("TIDE_ARM"))=="tide";',
            'reach::Support stance_;\n    const std::string candidate_=setting("TIDE_ARM");\n    const int deadline_=std::stoi(setting("REACH_END"))/2;',
        ),
        (
            "explicit Controller(const Config& cfg):local_(net_,cfg){",
            "Controller(const Config& cfg,const std::array<std::string,kNumJoints>& names):local_(net_,cfg),stance_(names){",
        ),
        (
            'if(!valid(s,now)) stop("sensor");',
            'if(!valid(s,now)) stop("sensor");\n        if(!latch_) stance_.sample(s);',
        ),
        ("if(enabled_ && balance_.holding(t))", "if(balance_.holding(t))"),
        (
            "Command4D{0,0,0,.73f}",
            'Command4D{stance_.stop(t,candidate_=="coast"?.4f:0.f),0,0,.73f}',
        ),
        (
            "feedback_.update(c,s,balance_.mean);",
            '{feedback_.update(c,s,balance_.mean); if(candidate_=="brace") stance_.brace(c,s,balance_.mean,1.f);}',
        ),
        ("trip_+2525", 'trip_+(candidate_=="coast"?50:2435)'),
        ("t>=11000", "t>=deadline_"),
        ("trip_+11500", "trip_+deadline_+500"),
        ("pitch,roll", "pitch,roll,weight,side,confidence,vx,vy,request,extra"),
        (
            "?feedback_.roll:0)<<",
            "?feedback_.roll:0)<<','<<stance_.weight<<','<<stance_.side<<','<<stance_.confidence<<','<<stance_.vx<<','<<stance_.vy<<','<<(latch_?0:stance_.request)<<','<<(latch_?0:stance_.extra)<<",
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
        "span_handoff::Controller fixture(cfg,meta.joint_names); tide::Load disturbance;",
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
            "REACH_END": "14500" if force else "5000",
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


def fixtures():
    need(
        sha(tide.OUT) == TIDE_SHA and sha(span.OUT) == tide.SPAN_SHA,
        "Changed references",
    )
    previous = json.loads(tide.OUT.read_bytes())
    for k, h in previous["source_sha256"].items():
        need(sha(Path(k)) == h, k)
    old = json.loads(span.OUT.read_bytes())
    rows, _ = span.inputs()
    index = {(r["actor"], r["case"]): r for r in rows}
    controls = {
        (r["cohort"], r["actor"], r["case"]): r["trials"]["0"]["tide"]
        for r in previous["episodes"]
    }
    cases = []
    for cohort, b in SETS.items():
        for row in old["sets"][cohort]["episodes"]:
            r = index[row["actor"], row["case"]]
            ref = controls.get((cohort, r["actor"], r["case"]))
            need(
                (ref is not None) == (row["hold"]["handoff_ms"] is not None),
                "Changed success set",
            )
            cases.append((cohort, b, r, row["hold"], ref))
    need(
        len(cases) == 48 and sum(ref is not None for *_, ref in cases) == 24,
        "Incomplete matrix",
    )
    return cases


def negative_jobs(cases):
    r = next(
        r
        for name, _, r, _, _ in cases
        if name == "historical" and r["actor"] == "relay_s1" and r["scene"] == "flat"
    )
    return [(r, "coast", 0, f, 1600) for f in FAULTS if not f.startswith("blend_")] + [
        (r, "brace", 110, f, 1600) for f in FAULTS if f != "deny"
    ]


def simulate(folder, cases):
    exe = compile_bench(folder)
    tasks = [
        (r, m, 0, "normal", b) for _, b, r, _, _ in cases for m in ("tide", "coast")
    ]
    tasks.extend(
        (r, m, 110, "normal", b)
        for _, b, r, _, prev in cases
        if prev is not None
        for m in ("tide", "brace")
    )
    tasks.extend(
        (r, "brace", 0, "normal", b) for _, b, r, _, prev in cases if prev is not None
    )
    tasks.extend(negative_jobs(cases))
    with ThreadPoolExecutor(4) as pool:
        for i, work in enumerate(
            pool.map(lambda task: run(exe, folder, *task), tasks), 1
        ):
            if i % 24 == 0 or i == len(tasks):
                print(i, work.name, flush=True)


def check_control(a, post, mode, fault, end):
    n = (end + 1000) // 2
    need(
        len(a) == len(post) == n and np.all(post["packet_seq"] == 0),
        "Length or remote rearm",
    )
    ticks = np.arange(n)
    active = int(np.count_nonzero(a["phase"] != b"damp"))
    gate_ids = np.flatnonzero(a["gate_start"] >= 0)
    gate = int(gate_ids[0]) if len(gate_ids) else None
    reason = a["reason"][-1].decode()
    if gate is not None:
        need(
            gate >= 1500
            and gate % 10 == 0
            and gate < active
            and np.all(a["gate_start"][gate:] == gate)
            and a["tilt"][gate] >= 0.966
            and a["speed"][gate] <= 0.65
            and a["gyro"][gate] <= 0.50,
            "Bad gate",
        )
    hold_start = gate + 150 if gate is not None else n
    need(
        active <= end // 2
        and np.all(a["reason"][:active] == b"none")
        and np.all(a["reason"][active:] == a["reason"][-1]),
        "Unlatched control",
    )
    if fault == "normal":
        need(
            reason in ("deadline", "tilt", "sensor", "upstream_estop")
            and (reason == "deadline") == (active * 2 == end),
            "Incorrect deadline",
        )
    else:
        stop = (
            0
            if fault == "deny"
            else 1550
            if fault.startswith("blend_")
            else 50
            if mode == "coast"
            else 2435
        )
        need(active == stop and reason == tide.NEGATIVE[fault], "Fault ignored")
    target = np.select(
        [
            ticks >= active,
            ticks < (gate if gate is not None else n),
            ticks < hold_start,
        ],
        [b"damp", b"net", b"blend"],
        default=b"hold",
    )
    steps = min(active, hold_start)
    need(
        np.array_equal(a["phase"], target)
        and np.array_equal(post["stop"], ticks >= active)
        and np.array_equal(a["age_us"], np.where(ticks < steps, (ticks % 10) * 2000, 0))
        and np.array_equal(
            a["network_calls"], np.minimum(ticks // 10 + 1, (steps + 9) // 10)
        ),
        "Timing mismatch",
    )
    need(
        np.all((a["max_ratio"] >= 0) & (a["max_ratio"] <= 0.800001))
        and np.all(a["abs_nm"][active:] == 0)
        and np.all((a["projected"] >= 0) & (a["projected"] <= 29)),
        "Torque violation",
    )
    for k, cap, rate in (("pitch", 11, 1), ("roll", 7, 0.8), ("extra", 5, 0.5)):
        u = a[k]
        need(
            np.all(u[(target != b"hold") | (k == "extra" and mode != "brace")] == 0)
            and np.max(np.abs(u)) <= cap + 0.00001
            and np.all(np.abs(np.diff(u[:active])) <= rate + 0.00011),
            "Unexpected balance torque",
        )
    need(
        np.all(np.abs(a["side"]) <= 1)
        and np.all((a["weight"] >= 0) & (a["weight"] <= 1))
        and np.all((a["confidence"] >= 0) & (a["confidence"] <= 1)),
        "Invalid proxy",
    )
    speed = (
        min(0.9, max(0.0, 0.4 * a["vx"][0] * a["confidence"][0]))
        if mode == "coast"
        else 0.0
    )
    phase = np.minimum(1.0, ticks / 300.0)
    expected = np.where(ticks < active, speed * (1 - phase) ** 2 * (1 + 2 * phase), 0.0)
    need(
        np.allclose(expected, a["request"], rtol=0, atol=0.000005),
        "Unexpected forward command",
    )
    return active, hold_start, reason


def check_load(data, trip, force, end):
    n = (end + 1000) // 2
    need(
        np.array_equal(data["tick"], np.arange(trip, trip + n))
        and np.all(np.abs(data["mass"] - tide.MASS_KG) < 1e-8),
        "Wrong load clock or mass",
    )
    x, y = np.zeros(n), np.zeros(n)
    for t, dx, dy in PULSES:
        x[t // 2 : t // 2 + 50] = force * dx
        y[t // 2 : t // 2 + 50] = force * dy
    need(
        np.array_equal(data["fx"], x) and np.array_equal(data["fy"], y),
        "Wrong load schedule",
    )


def support_quality(a, pre):
    """Compare to contact labels at the same frame, never one integration later."""
    need(len(a) == len(pre), "Unaligned support")
    left = pre["left_support"] > 0
    right = pre["right_support"] > 0
    pred = a["side"]
    chosen = pred != 0
    correct = ((pred == 1) & left) | ((pred == -1) & right)
    single = left ^ right
    return dict(
        ticks=len(pre),
        single=int(single.sum()),
        declared=int(chosen.sum()),
        correct_single=int((single & correct).sum()),
        loaded=int(correct.sum()),
        declared_on_flight=int(np.count_nonzero(chosen & ~left & ~right)),
        bilateral=int((left & right).sum()),
    )


def measure(work, mode, force, b, fault="normal"):
    end = 14500 if force else 5000
    trip = (b + 30) // 2
    audit = tide.read_table(work / "audit.csv")
    rows = tide.read_table(work / "branch.csv", tide.PLANT)
    pose = (work / "branch.pose").read_bytes()
    need(
        len(rows) == trip + (end + 1000) // 2
        and len(pose) == (len(rows) + 1) * RECORD
        and len(audit) == len(rows) - b // 2,
        "Wrong horizon",
    )
    ticks = np.arange(b // 2, len(rows))
    need(
        np.array_equal(audit["tick"], ticks)
        and np.array_equal(audit["expired"], ticks >= trip)
        and np.array_equal(audit["armed"], (ticks >= trip - 10) & (fault != "deny"))
        and np.all(rows["survived"][:trip] == 1)
        and np.all(rows["stop"][:trip] == 0),
        "Unexpected watchdog",
    )
    a = audit[15:]
    post = rows[trip:]
    active, hold, reason = check_control(a, post, mode, fault, end)
    check_load(tide.read_table(work / "load.csv"), trip, force, end)
    failures = np.flatnonzero(post["survived"] == 0)
    first = 2 * int(failures[0] + 1) if len(failures) else None
    passed = active * 2 == end and (first is None or first > end)
    tail = post[end // 2 - 50 : end // 2]
    stable = passed and bool(
        np.all(
            (tail["pelvis_tilt_deg"] <= 18)
            & (tail["h_rel"] >= 0.50)
            & (np.abs(tail["vx_heading"]) <= 0.30)
            & ((tail["left_support"] + tail["right_support"]) > 0)
        )
    )
    periods = (
        {str(t): tide.response(post, t, active, first) for t, _, _ in PULSES}
        if force
        else {}
    )
    servo = json.loads((work / "servo.json").read_bytes())
    drive = json.loads((work / "drive.json").read_bytes())
    need(
        servo["bypass"] == 29 * (len(post) - active)
        and not drive["invalid_inputs"]
        and drive["peak_output_ratio"] <= 1.000001,
        "Actuator fault",
    )

    def prefix(ms):
        return hashlib.sha256(pose[: (trip + ms // 2 + 1) * RECORD]).hexdigest()

    # First 600 ms of recovery. Limit travel readouts at a failure or withdrawal.
    start = rows[trip - 1]
    n = min(300, active, first // 2 if first is not None else active)
    compared = support_quality(a[:n], rows[trip - 1 : trip - 1 + n])
    stop = min(end // 2, active, first // 2 if first else active)
    pos = np.hypot(post["x"][:stop] - start["x"], post["y"][:stop] - start["y"])
    return dict(
        active_ms=2 * active,
        reason=reason,
        first_failure_ms=first,
        survived_active_end=passed,
        settled_active_end=stable,
        hold_start_ms=hold * 2 if hold < active else None,
        withdrawal_to_failure_ms=first - end if passed and first else None,
        estimates=compared,
        stance=support_quality(
            a[hold:active], rows[trip - 1 + hold : trip - 1 + active]
        ),
        vx_sensor_m_s=float(a["vx"][0]),
        vx_reference_m_s=float(start["vx_heading"]),
        initial_request_m_s=float(a["request"][0]),
        peak_distance_m=round(float(pos.max()), 6) if stop else None,
        max_extra_nm=float(np.abs(a["extra"]).max()),
        peak_ratio=float(a["max_ratio"].max()),
        active_saturated=int(post["saturated"][:active].sum()),
        peak_output_ratio=drive["peak_output_ratio"],
        local_inferences=int(a["network_calls"][-1]),
        windows=periods,
        prefix_sha256={
            str(t): prefix(t) for t in (0, 100, 3000, 3100, 3300, 4820, 4870, 5000)
        },
        pose_sha256=hashlib.sha256(pose).hexdigest(),
        csv_sha256=sha(work / "branch.csv"),
        audit_sha256=sha(work / "audit.csv"),
        load_sha256=sha(work / "load.csv"),
    )


def metrics(trials):
    living = [t for t in trials if t["survived_active_end"]]
    after = [
        t["withdrawal_to_failure_ms"]
        for t in living
        if t["withdrawal_to_failure_ms"] is not None
    ]
    return dict(
        n=len(trials),
        survived=len(living),
        settled=sum(t["settled_active_end"] for t in trials),
        entered_hold=sum(t["hold_start_ms"] is not None for t in trials),
        max_initial_m_s=max(t["initial_request_m_s"] for t in trials),
        max_extra_nm=max(t["max_extra_nm"] for t in trials),
        active_saturated=sum(t["active_saturated"] for t in trials),
        max_active_ratio=max(t["peak_ratio"] for t in trials),
        withdrawn_then_failed=len(after),
        withdrawal_range_ms=[min(after), max(after)] if after else None,
        median_peak_m=statistics.median(t["peak_distance_m"] for t in living)
        if living
        else None,
        max_peak_m=max((t["peak_distance_m"] for t in living), default=None),
    )


def compare(rows, new):
    pairs = [(r["tide"], r[new]) for r in rows]
    complete = [p for p in pairs if all(t["survived_active_end"] for t in p)]
    return dict(
        tide=metrics([a for a, _ in pairs]),
        candidate=metrics([b for _, b in pairs]),
        gained=sum(
            not a["survived_active_end"] and b["survived_active_end"] for a, b in pairs
        ),
        lost=sum(
            a["survived_active_end"] and not b["survived_active_end"] for a, b in pairs
        ),
        survived_both=len(complete),
        median_paired_peak_m=statistics.median(
            b["peak_distance_m"] - a["peak_distance_m"] for a, b in complete
        )
        if complete
        else None,
    )


def sum_quality(samples):
    fields = {k: sum(t[k] for t in samples) for k in samples[0]}
    fields.update(
        single_recall=fields["correct_single"] / fields["single"]
        if fields["single"]
        else None,
        declared_loaded=fields["loaded"] / fields["declared"]
        if fields["declared"]
        else None,
    )
    return fields


def impulse_stats(samples):
    """Relabel the old Span/Tide comparison for this Tide/Brace pair."""
    stats = tide.pair_stats(samples)
    for item in stats.values():
        if isinstance(item, dict) and "span" in item:
            item["brace"] = item.pop("tide")
            item["tide"] = item.pop("span")
    return stats


def aggregate(initial, challenge):
    early_sets = dict(
        all=initial,
        development=[r for r in initial if r["development"]],
        remaining=[r for r in initial if not r["development"]],
        previous_failed=[r for r in initial if not r["previous_handoff"]],
        previous_success=[r for r in initial if r["previous_handoff"]],
    )
    later_sets = dict(
        all=challenge, remaining=[r for r in challenge if not r["brace_dev"]]
    )
    for name in SETS:
        early_sets[name] = [r for r in initial if r["cohort"] == name]
        later_sets[name] = [r for r in challenge if r["cohort"] == name]
    windows = {
        str(t): [
            (r["tide"]["windows"][str(t)], r["brace"]["windows"][str(t)])
            for r in challenge
        ]
        for t, _, _ in PULSES
    }
    return dict(
        early={k: compare(v, "coast") for k, v in early_sets.items()},
        challenge={k: compare(v, "brace") for k, v in later_sets.items()},
        quiet=compare(
            [dict(tide=r["tide"], brace=r["quiet"]) for r in initial if "quiet" in r],
            "brace",
        ),
        impulses=impulse_stats([p for w in windows.values() for p in w]),
        by_onset={k: impulse_stats(v) for k, v in windows.items()},
        early_support={
            m: sum_quality([r[m]["estimates"] for r in initial])
            for m in ("tide", "coast")
        },
        hold_support={
            m: sum_quality([r[m]["stance"] for r in challenge])
            for m in ("tide", "brace")
        },
        initial_vx_mae_m_s=statistics.mean(
            abs(r["coast"]["vx_sensor_m_s"] - r["coast"]["vx_reference_m_s"])
            for r in initial
        ),
    )


def study(folder, *, replay=True):
    cases = fixtures()
    if replay:
        simulate(folder, cases)
    initial = []
    challenge = []
    for cohort, b, r, old, prev in cases:
        common = dict(actor=r["actor"], case=r["case"], cohort=cohort)
        dev = cohort == "historical" and r["actor"] == "relay_s1"
        arms = {
            m: measure(span.location(folder, r, m + "0", "normal", b), m, 0, b)
            for m in ("tide", "coast")
        }
        need(
            all(
                u["prefix_sha256"]["0"] == old["prefix_sha256"]["0"]
                for u in arms.values()
            ),
            "Unmatched starting pose",
        )
        need(
            arms["tide"]["prefix_sha256"]["5000"]
            == (prev or old)["prefix_sha256"]["5000"],
            "Tide history mismatch",
        )
        if prev:
            arms["quiet"] = measure(
                span.location(folder, r, "brace0", "normal", b), "brace", 0, b
            )
            pair = {
                m: measure(span.location(folder, r, m + "110", "normal", b), m, 110, b)
                for m in ("tide", "brace")
            }
            need(
                pair["tide"]["load_sha256"] == pair["brace"]["load_sha256"],
                "Unmatched external force",
            )
            need(
                all(
                    u["prefix_sha256"]["3300"] == prev["prefix_sha256"]["3300"]
                    for u in (*pair.values(), arms["quiet"])
                ),
                "Modified earlier state",
            )
            for name, quiet in (("tide", "tide"), ("brace", "quiet")):
                need(
                    pair[name]["prefix_sha256"]["4820"]
                    == arms[quiet]["prefix_sha256"]["4820"],
                    "Early disturbance",
                )
            challenge.append(
                dict(
                    **common,
                    brace_dev=dev
                    and (
                        r["scene"] == "flat"
                        or (r["case"].startswith("gap217") and r["dynamic"])
                        or (r["case"].startswith("gap201") and not r["dynamic"])
                    ),
                    **pair,
                )
            )
        initial.append(
            dict(**common, development=dev, previous_handoff=prev is not None, **arms)
        )

    faults = {}
    for r, m, f, fault, b in negative_jobs(cases):
        normal = next(
            x[m]
            for x in (challenge if f else initial)
            if x["actor"] == r["actor"]
            and x["case"] == r["case"]
            and x["cohort"] == "historical"
        )
        path = span.location(folder, r, m + str(f), fault, b)
        outcome = measure(path, m, f, b, fault)
        if fault == "deny":
            old = json.loads(span.OUT.read_bytes())["negative"]["deny"]
            need(
                outcome["prefix_sha256"]["5000"] == old["prefix_sha256"]["5000"],
                "Unauthorized motion",
            )
        else:
            stamp = str(outcome["active_ms"])
            need(
                outcome["prefix_sha256"][stamp] == normal["prefix_sha256"][stamp],
                "Fault changed earlier action",
            )
        faults[m + "_" + fault] = outcome
    return dict(
        initial=initial,
        challenge=challenge,
        negative=faults,
        summary=aggregate(initial, challenge),
    )


def report(data):
    fields = (
        Path("tools/reach_hold.py"),
        HERE / "support.hpp",
        HERE / "load.hpp",
        Path("cpp_deploy/include/g1_odometry.hpp"),
        Path("tools/tide_hold.py"),
        tide.HERE / "stabilizer.hpp",
        span.HERE / "local.hpp",
    )
    return dict(
        source_sha256={p.as_posix(): sha(p) for p in fields},
        controller_sha256=hashlib.sha256(local_override().encode()).hexdigest(),
        tide_sha256=TIDE_SHA,
        span_sha256=tide.SPAN_SHA,
        protocol=dict(
            blackout_start_ms=SETS,
            response_arms=["tide", "brace"],
            trial_count=183,
            early_limit_ms=5000,
            challenge_limit_ms=14500,
            withdrawal_ms=1000,
            force_n=110,
            pulse_ms=100,
            mass_kg=tide.MASS_KG,
            pulses=[dict(ms=t, axis_xy=[x, y]) for t, x, y in PULSES],
            scope="Two separate offline interventions. Coast changes the local stop target on all 48 histories. Brace starts only after the original Tide handoff on 24 selected successful histories. No evidence for their combination or for hardware.",
            coast="40% of filtered, confidence-weighted positive rolling-foot velocity at remote expiry, capped at 0.9 m/s. Cubic decay to zero in 600 ms. Tuned on historical relay_s1. All 36 remaining states reuse terrain or model families.",
            brace="Bounded lateral hip and contralateral knee bias from local lateral velocity, gravity and left-right sole height. Calibrated on three historical s1 states with a different pulse train. Two oblique and two lateral world-frame 11 N s pulses after handoff. No schedule or measured force input to controller.",
            quality="Side declaration if filtered left support proxy is outside 0.2 to 0.8. Compared against the preceding post-step contact labels, aligned with current fresh sensor frame. Ticks are serially correlated. A loaded declaration includes bilateral support. Early scores end at 600 ms or earlier loss of control or survival.",
            outcomes="Survival requires continued active control and no earlier physics breach through the deadline. The following second switches to damping. 2 s pulse metrics follow Tide. Peaks require two complete windows and timing additionally requires both recoveries. All comparisons report first failures, gains and regressions.",
        ),
        **data,
    )


def save(data, out):
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes((json.dumps(data, indent=2, allow_nan=False) + "\n").encode())
    for k in ("early", "challenge"):
        for name, e in data["summary"][k].items():
            print(
                k,
                name,
                e["tide"]["survived"],
                e["candidate"]["survived"],
                e["gained"],
                e["lost"],
            )
    print(data["summary"]["impulses"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="reach-hold-") as tmp:
        save(report(study(Path(tmp))), args.out)
