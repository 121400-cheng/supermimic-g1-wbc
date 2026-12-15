"""Anchor SIL. Powered two-foot stance transfer, damping and zero-actuation controls."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import tempfile
import numpy as np
from tools import reach_hold as reach
from tools.reach_hold import BLIND, ROOT, RECORD, FAULTS, span, tide, sha, patch, need

OUT = Path("review/g1-anchor/hold.json")
HERE = Path("tools/anchor_hold")
REACH_SHA = "de4c023fdaf331340e88fea0889c4bb81f8a6ed0f1e9e73d567ac7457e91ab13"
LIMIT = 10000
AFTER = 2000


def local_override():
    source = reach.local_override()
    for old, new in (
        ('#include "load.hpp"', '#include "park.hpp"'),
        (
            "reach::Support stance_;",
            """reach::Support stance_;
    anchor::Park park_{};
    const float extension_=std::stof(setting("ANCHOR_EXTENSION"));
    const int inject_=std::stoi(setting("ANCHOR_INJECT"))/2;
    const bool release_=std::string(setting("ANCHOR_END"))=="free";""",
        ),
        ('trip_+(candidate_=="coast"?50:2435)', "trip_+inject_"),
        (
            "if(!latch_ && (projected=project(c,s,cfg))<0)",
            """if(!latch_ && balance_.holding(t)) park_.apply(c,s,stance_,t,extension_);
            if(!latch_ && (projected=project(c,s,cfg))<0)""",
        ),
        ("request,extra", "request,extra,ready,first,progress,shift"),
        (
            "<<(latch_?0:stance_.extra)<<",
            "<<(latch_?0:stance_.extra)<<','<<park_.ready<<','<<park_.first<<','<<park_.progress<<','<<park_.shift<<",
        ),
        (
            "bool done(int k) const",
            """bool free() const {
        return release_ && latch_ && std::string(latch_)=="deadline";
    }
    bool done(int k) const""",
        ),
        ("trip_+deadline_+500", "trip_+deadline_+1000"),
    ):
        source = patch(source, old, new)
    return source


SHIFT = 0.62
FOLD = -0.4
MODES = dict(
    normal=(0, "damp"),
    rise=(SHIFT, "damp"),
    fold=(FOLD, "damp"),
    free=(0, "free"),
    rise_free=(SHIFT, "free"),
    fold_free=(FOLD, "free"),
)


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
        """span_handoff::Controller fixture(cfg,meta.joint_names);
  std::ofstream energy(std::getenv("ANCHOR_METER"));
  energy.exceptions(std::ios::badbit|std::ios::failbit);
  energy<<"tick,free,nm2,knee_nm2,positive,negative,abs_nm,peak_nm\\n"<<std::setprecision(16);""",
    )
    main = patch(
        main,
        "plant.step_physics();",
        """if(fixture.free()) plant.release_actuators();
    plant.step_physics();
    energy<<k<<','<<fixture.free();
    plant.energy(energy);""",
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
    cmake = patch(
        cmake,
        'overlay("${pivot}/pivot.hpp"',
        r"""
file(READ "${CMAKE_CURRENT_BINARY_DIR}/mujoco_backend.hpp" backend)
string(REPLACE "void step_physics() override;" "void step_physics() override;
  void release_actuators(){
    for(int j=0;j<kNumJoints;++j) d_->ctrl[ctrl_idx_[j]]=0;
  }
  void energy(std::ostream& out) const {
    double sq=0,knees=0,positive=0,negative=0,effort=0,peak=0;
    for(int j=0;j<kNumJoints;++j) {
        const double tau=d_->actuator_force[ctrl_idx_[j]];
        const double watts=tau*d_->qvel[qvel_idx_[j]];
        sq+=tau*tau;
        if(j==3 || j==9) knees+=tau*tau;
        positive+=watts>0?watts:0;
        negative+=watts<0?-watts:0;
        effort+=tau>0?tau:-tau;
        if(tau>peak) peak=tau;
        if(-tau>peak) peak=-tau;
    }
    out<<','<<sq<<','<<knees<<','<<positive<<','<<negative<<','<<effort<<','<<peak<<char(10);
  }" backend "${backend}")
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/mujoco_backend.hpp" "${backend}")
overlay("${pivot}/pivot.hpp" """.rstrip(),
    )
    cmake += f'\ntarget_include_directories(g1_cadence_sim BEFORE PRIVATE "{bench.resolve()}" "{HERE.resolve()}" "{reach.HERE.resolve()}" "{Path("tools").resolve()}" "{Path("tools/cadence_rt").resolve()}")\n'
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


def run(
    exe, folder, r, mode, blackout, extension, release, fault="normal", inject=6250
):
    work = span.location(folder, r, mode, fault, blackout)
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
            "REACH_END": str(LIMIT),
            "TIDE_ARM": "coast",
            "ANCHOR_EXTENSION": str(extension),
            "ANCHOR_INJECT": str(inject),
            "ANCHOR_END": release,
            "ANCHOR_METER": str(work / "meter.csv"),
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
    need(sha(reach.OUT) == REACH_SHA, "Reach results changed")
    prior = json.loads(reach.OUT.read_bytes())
    for path, h in prior["source_sha256"].items():
        need(sha(Path(path)) == h, path)
    cases = []
    refs = {(d["actor"], d["case"], d["cohort"]): d for d in prior["initial"]}
    for name, b, r, _, _ in reach.fixtures():
        cases.append((name, b, r, refs.pop((r["actor"], r["case"], name))))
    need(
        not refs and sum(d["coast"]["settled_active_end"] for *_, d in cases) == 28,
        "Bad cohort",
    )
    return cases


def negatives(cases):
    r = next(
        r
        for name, b, r, d in cases
        if name == "historical" and r["actor"] == "relay_s1" and r["scene"] == "flat"
    )
    return [
        (r, "fault" + str(stamp), 1600, SHIFT, "free", f, stamp)
        for stamp in (6250, 9250)
        for f in FAULTS
        if stamp == 6250 or (f != "deny" and not f.startswith("blend"))
    ]


def simulate(folder, cases):
    exe = compile_bench(folder)
    jobs = [
        (r, m, b, *MODES[m])
        for _, b, r, d in cases
        for m in MODES
        if m == "normal" or d["coast"]["settled_active_end"]
    ]
    jobs += negatives(cases)
    print("Planned", len(jobs), flush=True)
    with ThreadPoolExecutor(4) as pool:
        for i, w in enumerate(pool.map(lambda a: run(exe, folder, *a), jobs), 1):
            if i % 15 == 0 or i == len(jobs):
                print(i, w.name, flush=True)


def movement(a, pre, extension, active):
    """Check every motion increment against causal proxy and local authority."""
    delta = np.diff(a["progress"], prepend=0)
    advancing = delta > 0
    idx = np.flatnonzero(advancing)
    t = np.arange(len(a))
    need(
        np.all((delta == 0) | (delta == 1))
        and a["progress"][-1] <= 1250
        and np.all((a["ready"] >= 0) & (a["ready"] <= 50))
        and np.all(
            (t[idx] >= 2500)
            & (t[idx] < active)
            & (a["ready"][idx] == 50)
            & (a["phase"][idx] == b"hold")
        ),
        "Unqualified movement",
    )
    need(
        np.all(np.abs(a["shift"]) <= abs(extension) + 1e-6)
        and np.all(np.abs(np.diff(a["shift"])) <= 0.000932)
        and np.all(
            a["first"] == np.where(t >= idx[0], idx[0], -1)
            if len(idx)
            else a["first"] == -1
        ),
        "Invalid stance trajectory",
    )
    u = a["progress"] / 1250
    q = u**3 * (10 + u * (-15 + 6 * u))
    goal = a["shift"][-1] / q[-1] if q[-1] else 0
    need(
        np.allclose(a["shift"], q * goal, atol=3e-6, rtol=0)
        and (not len(idx) or (extension != 0 and 0 < goal / extension <= 1.00001)),
        "Unexpected movement profile",
    )
    contact = (pre["left_support"] > 0) & (pre["right_support"] > 0)
    return dict(
        start_ms=int(idx[0]) * 2 if len(idx) else None,
        progress_ticks=len(idx),
        finish_ms=int(idx[-1] + 1) * 2 if len(idx) == 1250 else None,
        shift_rad=float(a["shift"][-1]),
        bilateral_ticks=int(contact[idx].sum()),
    )


def check_trace(a, p, e, extension, release, fault, inject):
    n = (LIMIT + AFTER) // 2
    t = np.arange(n)
    need(
        len(a) == len(p) == len(e) == n and np.all(p["packet_seq"] == 0),
        "Length or remote rearm",
    )
    if fault == "normal":
        active, _, reason = reach.check_control(
            a[:-500], p[:-500], "coast", fault, LIMIT
        )
    else:
        active = (
            0 if fault == "deny" else 1550 if fault.startswith("blend") else inject // 2
        )
        reason = tide.NEGATIVE[fault]
    need(
        np.array_equal(a["phase"] == b"damp", t >= active)
        and np.array_equal(p["stop"], t >= active)
        and np.all(a["reason"][:active] == b"none")
        and np.all(a["reason"][active:] == reason.encode())
        and np.all(a["network_calls"][active:] == a["network_calls"][-1])
        and np.all(a["abs_nm"][active:] == 0)
        and np.all(a["age_us"][active:] == 0)
        and np.all((a["max_ratio"] >= 0) & (a["max_ratio"] <= 0.800001)),
        "Authority or limit violation",
    )
    off = (release == "free") & (reason == "deadline") & (t >= LIMIT // 2)
    need(
        np.array_equal(e["free"], off)
        and np.all(e["nm2"][off] == 0)
        and np.all(e["positive"][off] + e["negative"][off] == 0),
        "Actuator release mismatch",
    )
    return active, reason


def power(meter):
    """Post-step shaft power. Integrated values use a 2 ms rectangular rule."""

    def integrate(k):
        return float(meter[k].sum()) * 0.002

    pos = integrate("positive")
    neg = integrate("negative")
    return dict(
        positive_j=round(pos, 6),
        negative_abs_j=round(neg, 6),
        work_abs_j=round(pos + neg, 6),
        mean_abs_w=round((pos + neg) / (0.002 * len(meter)), 6),
        mean_nm2=round(float(meter["nm2"].mean()), 5),
        integral_nm2_s=round(integrate("nm2"), 5),
        knee_mean_nm2=round(float(meter["knee_nm2"].mean()), 5),
        peak_nm=round(float(meter["peak_nm"].max()), 5),
    )


def first_ms(mask):
    i = np.flatnonzero(mask)
    return 2 * int(i[0] + 1) if len(i) else None


def measure(work, b, extension, release, fault="normal", inject=6250):
    trip = (b + 30) // 2
    audit = tide.read_table(work / "audit.csv")
    rows = tide.read_table(
        work / "branch.csv", tide.PLANT + ("fail_height", "fail_tilt", "fail_drop")
    )
    meter = tide.read_table(work / "meter.csv")
    pose = (work / "branch.pose").read_bytes()
    ticks = np.arange(b // 2, len(rows))
    need(
        len(pose) == (len(rows) + 1) * RECORD
        and np.array_equal(audit["tick"], ticks)
        and np.array_equal(audit["expired"], ticks >= trip)
        and np.array_equal(audit["armed"], (ticks >= trip - 10) & (fault != "deny"))
        and np.all(rows["survived"][:trip] == 1)
        and np.all(rows["stop"][:trip] == 0),
        "Watchdog trace",
    )
    need(
        np.array_equal(meter["tick"], np.arange(len(rows)))
        and np.all(meter["nm2"] >= meter["knee_nm2"] - 1e-6)
        and np.allclose(
            meter["positive"] + meter["negative"],
            rows["power_W"],
            rtol=1e-9,
            atol=1e-10,
        ),
        "Actuator work disagrees with independent backend telemetry",
    )
    a = audit[15:]
    p = rows[trip:]
    e = meter[trip:]
    active, reason = check_trace(a, p, e, extension, release, fault, inject)
    motion = movement(a, rows[trip - 1 : -1], extension, active)
    end = LIMIT // 2
    violation = (p["fail_height"] + p["fail_tilt"] + p["fail_drop"]) > 0
    need(np.array_equal(violation, p["survived"] == 0), "Unclassified failure")
    first = first_ms(violation)
    causes = [
        k
        for k in ("fail_height", "fail_tilt", "fail_drop")
        if first and p[k][first // 2 - 1]
    ]
    passed = active == end and (first is None or first > LIMIT)
    supported = (p["left_support"] > 0) & (p["right_support"] > 0)
    stable = (
        supported
        & (p["pelvis_tilt_deg"] <= 18)
        & (p["h_rel"] >= 0.50)
        & (np.abs(p["vx_heading"]) <= 0.30)
    )
    settled = passed and bool(np.all(stable[end - 50 : end]))
    servo = json.loads((work / "servo.json").read_bytes())
    drive = json.loads((work / "drive.json").read_bytes())
    need(
        servo["bypass"] == 29 * (len(p) - active)
        and not drive["invalid_inputs"]
        and drive["peak_output_ratio"] <= 1.000001,
        "Incorrect actuator response",
    )

    def prefix(ms):
        return hashlib.sha256(pose[: (trip + ms // 2 + 1) * RECORD]).hexdigest()

    endpoint = None
    if passed:
        plateau = slice(4000, 5000)
        transition = slice(2500, 4000)
        pos = np.frombuffer(pose, dtype="<f8").reshape(-1, 37)[trip + 1 :]
        knee = pos[plateau][:, [11, 17]]
        low = np.min(pos[2500:end][:, [12, 18]])
        endpoint = dict(
            transfer=power(e[transition]),
            steady=power(e[plateau]),
            powered=power(e[2500:end]),
            first_200ms=power(e[end : end + 100]),
            height_m=round(float(p["h_rel"][plateau].mean()), 6),
            knee_rad=round(float(knee.mean()), 6),
            min_ankle_rad=round(float(low), 6),
            peak_tilt_deg=round(float(p["pelvis_tilt_deg"][2500:end].max()), 6),
            peak_torso_deg=round(float(p["torso_tilt_deg"][2500:end].max()), 6),
            both_foot_ticks=int(supported[plateau].sum()),
            loss_of_stance_ms=first_ms(~stable[end:]),
            after_200ms_height_m=round(float(p["h_rel"][end + 99]), 5),
            after_200ms_knee_rad=round(float(pos[end + 99, [11, 17]].mean()), 6),
            knee_plus_20deg_ms=first_ms(
                pos[end:][:, [11, 17]].mean(axis=1) - knee.mean() >= np.deg2rad(20)
            ),
            after_200ms_tilt_deg=round(float(p["pelvis_tilt_deg"][end + 99]), 5),
        )
    return dict(
        active_ms=2 * active,
        reason=reason,
        first_failure_ms=first,
        first_causes=causes,
        survived=passed,
        settled=settled,
        withdrawal_to_failure_ms=first - LIMIT if passed and first else None,
        observed_at_12s=passed and first is None,
        motion=motion,
        endpoint=endpoint,
        post_zero_ticks=int(e["free"].sum()),
        active_saturated=int(p["saturated"][:active].sum()),
        peak_ratio=float(a["max_ratio"].max()),
        drive_peak_ratio=drive["peak_output_ratio"],
        local_inferences=int(a["network_calls"][-1]),
        prefix_sha256={str(t): prefix(t) for t in (0, 3100, 5000, 6250, 9250, LIMIT)},
        pose_sha256=hashlib.sha256(pose).hexdigest(),
        csv_sha256=sha(work / "branch.csv"),
        audit_sha256=sha(work / "audit.csv"),
        meter_sha256=sha(work / "meter.csv"),
    )


def distribution(values):
    vals = [x for x in values if x is not None]
    if not vals:
        return None
    return dict(
        n=len(vals),
        median=round(statistics.median(vals), 6),
        min=min(vals),
        max=max(vals),
    )


def stats(trials):
    live = [t for t in trials if t["survived"]]
    ends = [t["endpoint"] for t in live]
    return dict(
        n=len(trials),
        survived=len(live),
        settled=sum(t["settled"] for t in live),
        completed=sum(t["motion"]["finish_ms"] is not None for t in live),
        moving_ticks=sum(t["motion"]["progress_ticks"] for t in trials),
        both_feet_when_moving=sum(t["motion"]["bilateral_ticks"] for t in trials),
        early_failures=sum(
            t["first_failure_ms"] is not None and t["first_failure_ms"] <= 5000
            for t in trials
        ),
        active_saturated=sum(t["active_saturated"] for t in trials),
        peak_ratio=max((t["peak_ratio"] for t in trials), default=None),
        held_at_12s=sum(t["observed_at_12s"] for t in live),
        withdrawn_then_failed=sum(
            t["withdrawal_to_failure_ms"] is not None for t in live
        ),
        withdrawal_ms=distribution(t["withdrawal_to_failure_ms"] for t in live),
        loss_of_stance_ms=distribution(e["loss_of_stance_ms"] for e in ends),
        steady_nm2=distribution(e["steady"]["mean_nm2"] for e in ends),
        steady_knee_nm2=distribution(e["steady"]["knee_mean_nm2"] for e in ends),
        steady_abs_w=distribution(e["steady"]["mean_abs_w"] for e in ends),
        work_abs_j=distribution(e["powered"]["work_abs_j"] for e in ends),
        powered_nm2_s=distribution(e["powered"]["integral_nm2_s"] for e in ends),
        post_200ms_abs_j=distribution(e["first_200ms"]["work_abs_j"] for e in ends),
        post_200ms_knee_rad=distribution(e["after_200ms_knee_rad"] for e in ends),
        post_200ms_tilt_deg=distribution(e["after_200ms_tilt_deg"] for e in ends),
        knee_plus_20deg_ms=distribution(e["knee_plus_20deg_ms"] for e in ends),
        first_causes={
            k: sum(k in t["first_causes"] for t in live)
            for k in ("fail_height", "fail_tilt", "fail_drop")
        },
        post_200ms_h_m=distribution(e["after_200ms_height_m"] for e in ends),
        height_m=distribution(e["height_m"] for e in ends),
        knee_rad=distribution(e["knee_rad"] for e in ends),
        peak_tilt_deg=distribution(e["peak_tilt_deg"] for e in ends),
        peak_torso_deg=distribution(e["peak_torso_deg"] for e in ends),
        bilateral_ticks=sum(e["both_foot_ticks"] for e in ends),
    )


def paired(cases, ref, candidate):
    pairs = [(q["trials"][ref], q["trials"][candidate]) for q in cases]
    live = [(u, v) for u, v in pairs if u["survived"] and v["survived"]]
    fallen = [
        (u, v)
        for u, v in live
        if u["withdrawal_to_failure_ms"] is not None
        and v["withdrawal_to_failure_ms"] is not None
    ]

    def diff(rows, func):
        x = [func(a) for a, _ in rows]
        y = [func(b) for _, b in rows]
        delta = [round(j - i, 6) for i, j in zip(x, y, strict=True)]
        return dict(
            reference=distribution(x),
            candidate=distribution(y),
            change=distribution(delta),
            lower=sum(v < 0 for v in delta),
            higher=sum(v > 0 for v in delta),
        )

    return dict(
        n=len(pairs),
        both_active=len(live),
        gained=sum(not u["survived"] and v["survived"] for u, v in pairs),
        lost=sum(u["survived"] and not v["survived"] for u, v in pairs),
        both_failed_after=len(fallen),
        steady_nm2=diff(live, lambda t: t["endpoint"]["steady"]["mean_nm2"]),
        powered_nm2_s=diff(live, lambda t: t["endpoint"]["powered"]["integral_nm2_s"]),
        steady_abs_w=diff(live, lambda t: t["endpoint"]["steady"]["mean_abs_w"]),
        powered_work_abs_j=diff(live, lambda t: t["endpoint"]["powered"]["work_abs_j"]),
        withdrawal_ms=diff(fallen, lambda t: t["withdrawal_to_failure_ms"]),
        steady_nm2_reduction_pct=distribution(
            round(
                100
                * (
                    1
                    - v["endpoint"]["steady"]["mean_nm2"]
                    / u["endpoint"]["steady"]["mean_nm2"]
                ),
                5,
            )
            for u, v in live
        ),
    )


def aggregate(cases):
    chosen = [r for r in cases if r["selected"]]
    groups = dict(all=chosen, remaining=[r for r in chosen if not r["development"]])
    for k in ("historical", "earlier_noisy"):
        groups[k] = [r for r in chosen if r["cohort"] == k]
    for k in ("relay_s1", "relay_s2"):
        groups[k] = [r for r in chosen if r["actor"] == k]
    return dict(
        initial=stats([r["trials"]["normal"] for r in cases]),
        previous_failed=sum(not r["prior_tide_handoff"] for r in cases),
        prior_failed_now_selected=sum(
            not r["prior_tide_handoff"] and r["selected"] for r in cases
        ),
        by_mode={m: stats([r["trials"][m] for r in chosen]) for m in MODES},
        rise={k: paired(g, "normal", "rise") for k, g in groups.items()},
        fold=paired(chosen, "normal", "fold"),
        rise_free=paired(chosen, "free", "rise_free"),
        damping_vs_free={
            m: paired(chosen, m, f)
            for m, f in (
                ("normal", "free"),
                ("rise", "rise_free"),
                ("fold", "fold_free"),
            )
        },
    )


def study(folder, *, replay=True):
    cases = fixtures()
    if replay:
        simulate(folder, cases)
    out = []
    for name, b, r, d in cases:
        trial = {}
        keep = d["coast"]["settled_active_end"]
        for mode, (ext, release) in MODES.items():
            if mode != "normal" and not keep:
                continue
            w = span.location(folder, r, mode, "normal", b)
            t = measure(w, b, ext, release)
            need(
                t["prefix_sha256"]["5000"] == d["coast"]["prefix_sha256"]["5000"],
                "Coast 5s prefix changed",
            )
            trial[mode] = t
        if keep:
            for m, f in (
                ("normal", "free"),
                ("rise", "rise_free"),
                ("fold", "fold_free"),
            ):
                a, c = trial[m], trial[f]
                need(
                    a["prefix_sha256"]["10000"] == c["prefix_sha256"]["10000"]
                    and a["motion"] == c["motion"]
                    and a["audit_sha256"] == c["audit_sha256"],
                    "Release contaminated the pre-release controller",
                )
                if a["survived"]:
                    need(
                        a["endpoint"]["powered"] == c["endpoint"]["powered"],
                        "Pre-release work changed",
                    )
        dev = (
            name == "historical"
            and r["actor"] == "relay_s1"
            and (
                r["scene"] == "flat"
                or r["case"].startswith("gap217")
                or (r["case"].startswith("gap242") and not r["dynamic"])
            )
        )
        out.append(
            dict(
                cohort=name,
                actor=r["actor"],
                case=r["case"],
                development=dev,
                selected=keep,
                prior_tide_handoff=d["previous_handoff"],
                trials=trial,
            )
        )
    negative = {}
    for r, m, b, ext, release, fault, stamp in negatives(cases):
        w = span.location(folder, r, m, fault, b)
        t = measure(w, b, ext, release, fault, stamp)
        trial = next(
            u["trials"]["rise"]
            for u in out
            if u["actor"] == r["actor"]
            and u["cohort"] == "historical"
            and u["case"] == r["case"]
        )
        if fault == "deny":
            prior = json.loads(span.OUT.read_bytes())["negative"]["deny"]
            need(
                t["prefix_sha256"]["5000"] == prior["prefix_sha256"]["5000"],
                "Authorization bypass",
            )
        else:
            when = str(t["active_ms"])
            need(
                t["prefix_sha256"][when] == trial["prefix_sha256"][when],
                "Pre-fault change",
            )
        negative[m + "_" + fault] = t
    need(
        sum(len(x["trials"]) for x in out) + len(negative) == 203,
        "Branch count mismatch",
    )
    return dict(episodes=out, negative=negative, summary=aggregate(out))


def report(data):
    sources = [
        Path("tools/anchor_hold.py"),
        HERE / "park.hpp",
        Path("tools/reach_hold.py"),
        Path("tools/tide_hold.py"),
        Path("tools/span_handoff.py"),
        Path("tools/cadence_rt/CMakeLists.txt"),
        Path("tools/cadence_rt/dynamic.hpp"),
        Path("cpp_deploy/src/main_cpp_sim.cpp"),
        Path("cpp_deploy/include/mujoco_backend.hpp"),
        Path("cpp_deploy/src/mujoco_backend.cpp"),
        Path("tools/arc_recovery/local.hpp"),
    ]
    return dict(
        source_sha256={p.as_posix(): sha(p) for p in sources},
        controller_sha256=hashlib.sha256(local_override().encode()).hexdigest(),
        reach_sha256=REACH_SHA,
        protocol=dict(
            branches=203,
            blackout_start_ms=reach.SETS,
            post_expiry_ms=LIMIT,
            observation_after_withdrawal_ms=AFTER,
            transfer_start_ms=5000,
            ramp_min_ms=2500,
            steady_ms=[8000, 10000],
            profiles={
                k: dict(extension_rad=e, withdrawal=r) for k, (e, r) in MODES.items()
            },
            selection="All 48 Coast prefixes. Additional branches only on the 28 previously settled at 5 s. Four historical s1 prefixes used for development. Remaining cases share models or terrains.",
            power="Measured post-step shaft work over all 29 simulated motors. Sum of squares of output torques approximates static effort. Neither electrical energy nor a thermal model. Steady uses 8-10 s and powered includes the transfer from 5-10 s.",
            termination="Damping uses the original servo stop path. Free first latches the same stop and additionally zeros all motor controls before each integration only at the normal deadline. Actual force verified zero for every post-step motor. Real loss of power not modeled.",
            outcomes="Survival requires active authority through 10 s and no physical breach. Settled additionally requires 100 ms of double support with relative height >=0.50 m, pelvis tilt <=18 degrees and absolute heading speed <=0.3 m/s. Loss of stance after withdrawal uses the first violation of this instantaneous predicate. Failure means original physical threshold breach. Survival at 12 s is censored.",
        ),
        **data,
    )


def save(data, out):
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes((json.dumps(data, indent=2, allow_nan=False) + "\n").encode())
    print(sha(out))
    for k, v in data["summary"]["by_mode"].items():
        print(
            k,
            v["survived"],
            v["settled"],
            v["completed"],
            v["steady_nm2"],
            v["withdrawal_ms"],
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="anchor-hold-") as tmp:
        save(report(study(Path(tmp))), args.out)
