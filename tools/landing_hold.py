"""Landing: powered low-stiffness stance takeover and withdrawal in SIL."""

from __future__ import annotations
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile
import numpy as np
from tools import anchor_hold as anchor
from tools.anchor_hold import ROOT, BLIND, span, tide, reach, RECORD, patch, need, sha

HERE = Path("tools/landing_hold")
OUT = Path("review/g1-landing/hold.json")
PRIOR = "2373112339635e6d9b3470c30220ccb14b45f575e2f038de597b8b7f9bbc332a"
LIMIT = 15000
FORCE = 60
SCALE = 0.55


def local_override():
    source = anchor.local_override()
    for old, new in (
        ('#include "park.hpp"', '#include "anchor_hold/park.hpp"\n#include "seat.hpp"'),
        ("anchor::Park park_{};", "anchor::Park park_{};\n    landing::Seat seat_{};"),
        ("balance_.mix(c,s,t);", "if(seat_.old(t)) balance_.mix(c,s,t);"),
        (
            "if(balance_.holding(t)) {feedback_",
            "if(balance_.holding(t) && seat_.old(t)) {feedback_",
        ),
        (
            "if(!latch_ && balance_.holding(t)) park_.apply(c,s,stance_,t,extension_);",
            """if(!latch_ && balance_.holding(t) && seat_.old(t)) park_.apply(c,s,stance_,t,extension_);
            if(!latch_ && !seat_.apply(c,s,cfg,t)) stop("unqualified");""",
        ),
        (
            "if(balance_.start<0) balance_.observe(s,c);",
            "if(balance_.start<0) balance_.observe(s,c);\n                if(balance_.holding(t)) seat_.collect(s,c,stance_,t);",
        ),
        (
            "progress,shift",
            "progress,shift,captured,qualified,mix,ankle_p,ankle_r,clipped,knee_kp,knee_kd",
        ),
        (
            "<<park_.shift<<",
            """<<park_.shift<<','<<seat_.captured<<','<<seat_.qualified<<','<<seat_.gain
          <<','<<(latch_?0:seat_.pitch)<<','<<(latch_?0:seat_.roll)<<','<<(latch_?0:seat_.clips)
          <<','<<output_.cmd.kp[3]<<','<<output_.cmd.kd[3]<<""",
        ),
        ("trip_+deadline_+1000", "trip_+deadline_+500"),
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
        """span_handoff::Controller fixture(cfg,meta.joint_names);
  std::ofstream energy(std::getenv("ANCHOR_METER"));
  energy.exceptions(std::ios::badbit|std::ios::failbit);
  const int zero=(std::stoi(std::getenv("SPAN_BLACKOUT"))+30)/2;
  const double force=std::stod(std::getenv("LANDING_FORCE"));
  energy<<"tick,free,nm2,knee_nm2,positive,negative,abs_nm,peak_nm,fx,fy\\n"<<std::setprecision(16);""",
    )
    main = patch(
        main,
        "plant.step_physics();",
        """const double load=(k-zero>=6000 && k-zero<6050)?force:0;
    plant.impulse(.6*load,-.8*load);
    if(fixture.free()) plant.release_actuators();
    plant.step_physics();
    energy<<k<<','<<fixture.free();
    plant.energy(energy);
    energy<<','<<.6*load<<','<<-.8*load<<char(10);""",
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
  void impulse(double fx,double fy) {
    double *p=d_->xfrc_applied+6*pelvis_id_;
    p[0]=fx; p[1]=fy;
  }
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
    out<<','<<sq<<','<<knees<<','<<positive<<','<<negative<<','<<effort<<','<<peak;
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
    exe, folder, r, mode, blackout, force, fault="normal", inject=10500, scale=SCALE
):
    work = span.location(folder, r, mode + str(force) + str(inject), fault, blackout)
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
            "ANCHOR_EXTENSION": "0.62",
            "LANDING_ARM": mode,
            "LANDING_FORCE": str(force),
            "LANDING_SCALE": str(scale),
            "ANCHOR_INJECT": str(inject),
            "ANCHOR_END": "damp",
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


MODES = ("anchor", "joint", "guard")
NEGATIVE = ("imu", "nan", "stale", "revoke", "bus_stop", "estop")


def fixtures():
    need(sha(anchor.OUT) == PRIOR, "Unfrozen reference")
    doc = json.loads(anchor.OUT.read_bytes())
    for p, h in doc["source_sha256"].items():
        need(sha(Path(p)) == h, p)
    refs = {
        (r["cohort"], r["actor"], r["case"]): r
        for r in doc["episodes"]
        if r["selected"]
    }
    cases = []
    for name, b, r, d in anchor.fixtures():
        if d["coast"]["settled_active_end"]:
            record = refs.pop((name, r["actor"], r["case"]))
            cases.append((name, b, r, record))
    need(len(cases) == 28 and not refs, "Settled sample changed")
    return cases


def pilot(r, b):
    return (
        b == 1600
        and r["actor"] == "relay_s1"
        and (r["scene"] == "flat" or r["case"].startswith("gap217") and r["dynamic"])
    )


def tasks(cases):
    r = next(r for _, b, r, _ in cases if r["scene"] == "flat" and pilot(r, b))
    clean = [(r, m, b, f) for _, b, r, _ in cases for f in (0, FORCE) for m in MODES]
    faults = [(r, "guard", 1600, FORCE, c, t) for t in (10500, 12050) for c in NEGATIVE]
    return clean + faults


def simulate(folder, cases):
    exe = compile_bench(folder)
    jobs = tasks(cases)
    with ThreadPoolExecutor(4) as pool:
        for i, p in enumerate(pool.map(lambda a: run(exe, folder, *a), jobs), 1):
            if i % 12 == 0 or i == len(jobs):
                print(i, p.name, flush=True)


def authority(a, p, mode, fault, inject):
    active = int((a["phase"] != b"damp").sum())
    why = a["reason"][-1].decode()
    t = np.arange(len(a))
    need(
        5000 <= active <= 7500
        and np.array_equal(a["phase"] == b"damp", t >= active)
        and np.all(a["phase"][5000:active] == b"hold")
        and np.array_equal(p["stop"], t >= active)
        and np.all(p["packet_seq"] == 0)
        and np.all(a["reason"][:active] == b"none")
        and np.all(a["reason"][active:] == why.encode())
        and np.all(a["abs_nm"][active:] == 0)
        and np.all(a["age_us"][5000:] == 0)
        and np.all(a["network_calls"][5000:] == 165)
        and np.all((a["max_ratio"] >= 0) & (a["max_ratio"] <= 0.800001)),
        "Authority violation",
    )
    if fault == "normal":
        need(
            why in ("deadline", "tilt", "sensor", "upstream_estop", "unqualified")
            and (why == "deadline") == (active == 7500),
            "Unexpected exit",
        )
    else:
        need(why == tide.NEGATIVE[fault] and active * 2 == inject, "Fault missed")
    need(np.array_equal(a["captured"], np.clip(t - 4899, 0, 100)), "Bad capture window")
    if mode != "anchor":
        need(
            bool(a["qualified"][4999]) == (active > 5000)
            and np.all(a["max_ratio"][5000:active] <= 0.300002),
            "Incomplete qualification or torque violation",
        )
    u = np.clip((t[:active] - 5000) / 500, 0, 1)
    w = u * u * (3 - 2 * u) if mode != "anchor" else np.zeros_like(u)
    need(np.allclose(a["mix"][:active], w, rtol=0, atol=1.1e-6), "Incorrect ramp")
    for key, base, scale in (("knee_kp", 360, SCALE), ("knee_kd", 16, np.sqrt(SCALE))):
        need(
            np.allclose(
                a[key][5000:active],
                base * (1 + (scale - 1) * w[5000:]),
                atol=0.001,
                rtol=0,
            )
            and (key != "knee_kp" or np.all(a[key][active:] == 0)),
            "Wrong impedance",
        )
    for label, cap in (("ankle_p", 12), ("ankle_r", 8)):
        x = a[label]
        need(
            np.all(x[(t < 5000) | (t >= active) | (mode != "guard")] == 0)
            and np.all(np.abs(x) <= cap + 0.00001)
            and np.all(np.abs(np.diff(x[:active])) <= 0.8002),
            "Unexpected ankle action",
        )
    return active, why


def validate_pulse(e, force):
    t = np.arange(len(e))
    f = force * ((t >= 6000) & (t < 6050))
    need(
        np.array_equal(e["fx"], 0.6 * f) and np.array_equal(e["fy"], -0.8 * f),
        "Mismatched force",
    )


def measure(folder, r, mode, b, force, fault="normal", inject=10500):
    name = mode + str(force) + str(inject)
    work = span.location(folder, r, name, fault, b)
    trip = (b + 30) // 2
    data = tide.read_table(work / "audit.csv")
    rows = tide.read_table(
        work / "branch.csv", tide.PLANT + ("fail_height", "fail_tilt", "fail_drop")
    )
    meter = tide.read_table(work / "meter.csv")
    pose = (work / "branch.pose").read_bytes()
    n = (LIMIT + 1000) // 2
    need(
        len(rows) == len(meter) == trip + n
        and len(data) == n + 15
        and len(pose) == RECORD * (len(rows) + 1)
        and np.array_equal(data["tick"], np.arange(b // 2, len(rows)))
        and np.array_equal(meter["tick"], np.arange(len(rows)))
        and np.all(meter["free"] == 0)
        and np.all(rows["survived"][: trip + 5000] == 1)
        and np.array_equal(data["armed"], data["tick"] >= trip - 10)
        and np.array_equal(data["expired"], data["tick"] >= trip),
        "Bad prefix or clock",
    )
    need(
        np.allclose(
            rows["power_W"],
            meter["positive"] + meter["negative"],
            rtol=1e-9,
            atol=1e-10,
        ),
        "Post-step mechanical work mismatch",
    )
    a = data[15:]
    e = meter[trip:]
    p = rows[trip:]
    validate_pulse(e, force)
    active, why = authority(a, p, mode, fault, inject)
    first = anchor.first_ms(p["survived"] == 0)
    live = active == 7500 and (first is None or first > LIMIT)
    stable = (
        (p["left_support"] > 0)
        & (p["right_support"] > 0)
        & (p["h_rel"] >= 0.5)
        & (p["pelvis_tilt_deg"] <= 18)
        & (np.abs(p["vx_heading"]) <= 0.3)
    )
    settled = live and bool(np.all(stable[7450:7500]))
    active_slice = slice(5000, active)
    stop = min(first // 2 if first else active, active)
    servo = json.loads((work / "servo.json").read_bytes())
    drive = json.loads((work / "drive.json").read_bytes())
    need(
        servo["bypass"] == 29 * (n - active)
        and not drive["invalid_inputs"]
        and drive["peak_output_ratio"] <= 1.000001,
        "Unexpected drive behavior",
    )

    def prefix(ms):
        return hashlib.sha256(pose[: (trip + ms // 2 + 1) * RECORD]).hexdigest()

    def maximum(x):
        return float(np.max(np.abs(x), initial=0))

    return dict(
        active_ms=2 * active,
        reason=why,
        captured=int(a["captured"][-1]),
        qualified=bool(a["qualified"][4999]),
        complete_transfer=active > 5500 and mode != "anchor",
        first_failure_ms=first,
        first_causes=[
            k
            for k in ("fail_height", "fail_tilt", "fail_drop")
            if first and p[k][first // 2 - 1]
        ],
        survived=live,
        settled=settled,
        withdrawal_ms=first - LIMIT if live and first else None,
        post_stance_ms=anchor.first_ms(~stable[7500:]) if live else None,
        post_censored=live and first is None,
        response=tide.response(p, 12000, active, first) if force else None,
        fade=anchor.power(e[5000:5500]) if stop >= 5500 else None,
        pre_impulse=anchor.power(e[5500:6000]) if stop >= 6000 else None,
        active_cost=anchor.power(e[5000:7500]) if live else None,
        steady=anchor.power(e[7000:7500]) if live else None,
        peak_tilt_before_exit=maximum(p["pelvis_tilt_deg"][5000:stop]),
        max_request_ratio=maximum(a["max_ratio"][active_slice]),
        max_applied_nm=maximum(e["peak_nm"][active_slice]),
        measured_over_20_ticks=int((e["peak_nm"][active_slice] > 20.00001).sum()),
        clipped_joints=int(a["clipped"][active_slice].sum()),
        active_saturated=int(p["saturated"][active_slice].sum()),
        pitch_cap_nm=maximum(a["ankle_p"][active_slice]),
        roll_cap_nm=maximum(a["ankle_r"][active_slice]),
        knee_kp_after=float(a["knee_kp"][5500]) if active > 5500 else None,
        knee_kd_after=float(a["knee_kd"][5500]) if active > 5500 else None,
        local_inferences=int(a["network_calls"][-1]),
        prefix_sha256={
            str(t): prefix(t) for t in (10000, 10500, 11000, 12000, 12050, LIMIT)
        },
        pose_sha256=hashlib.sha256(pose).hexdigest(),
        csv_sha256=sha(work / "branch.csv"),
        audit_sha256=sha(work / "audit.csv"),
        meter_sha256=sha(work / "meter.csv"),
    )


def stats(rows):
    live = [r for r in rows if r["survived"]]
    judged = [
        r["response"]
        for r in rows
        if r["response"] and r["response"]["status"] == "complete"
    ]
    d = anchor.distribution
    return dict(
        n=len(rows),
        qualified=sum(r["qualified"] for r in rows),
        completed=sum(r["complete_transfer"] for r in rows),
        survived=len(live),
        settled=sum(r["settled"] for r in rows),
        live_to_pulse=sum(r["pre_impulse"] is not None for r in rows),
        pre_pulse_nm2=d(r["pre_impulse"]["mean_nm2"] for r in rows if r["pre_impulse"]),
        pre_pulse_peak_nm=d(
            r["pre_impulse"]["peak_nm"] for r in rows if r["pre_impulse"]
        ),
        challenge_windows=len(judged),
        recovered=sum(r["settle_ms"] is not None for r in judged),
        recovered_end=sum(r["settled_end"] for r in judged),
        settle_ms=d(r["settle_ms"] for r in judged),
        peak_mm=d(r["peak_mm"] for r in judged),
        peak_tilt_deg=d(r["peak_tilt_before_exit"] for r in live),
        active_work_j=d(r["active_cost"]["work_abs_j"] for r in live),
        steady_nm2=d(r["steady"]["mean_nm2"] for r in live),
        steady_abs_w=d(r["steady"]["mean_abs_w"] for r in live),
        active_saturated=sum(r["active_saturated"] for r in rows),
        maximum_request_ratio=max(r["max_request_ratio"] for r in rows),
        maximum_applied_nm=max(r["max_applied_nm"] for r in rows),
        measured_over_20_ticks=sum(r["measured_over_20_ticks"] for r in rows),
        clipped_joints=sum(r["clipped_joints"] for r in rows),
        clipped_trials=sum(r["clipped_joints"] > 0 for r in rows),
        after_damp_censored=sum(r["post_censored"] for r in live),
        after_damp_failed=sum(r["withdrawal_ms"] is not None for r in live),
        after_damp_ms=d(r["withdrawal_ms"] for r in live),
        after_damp_stance_ms=d(r["post_stance_ms"] for r in live),
        causes={
            k: sum(k in r["first_causes"] for r in rows)
            for k in ("fail_height", "fail_tilt", "fail_drop")
        },
    )


def compare(group, baseline):
    pairs = [(row[baseline], row["guard"]) for row in group]
    live = [(u, v) for u, v in pairs if u["survived"] and v["survived"]]
    both = [
        (u["response"], v["response"])
        for u, v in pairs
        if all(t["response"] and t["response"]["status"] == "complete" for t in (u, v))
    ]
    recovered = [
        (u, v)
        for u, v in both
        if u["settle_ms"] is not None and v["settle_ms"] is not None
    ]

    def paired(points, fn):
        a = [fn(u) for u, _ in points]
        b = [fn(v) for _, v in points]
        diff = [round(j - i, 6) for i, j in zip(a, b, strict=True)]
        return dict(
            n=len(points),
            reference=anchor.distribution(a),
            guard=anchor.distribution(b),
            change=anchor.distribution(diff),
            lower=sum(v < 0 for v in diff),
            higher=sum(v > 0 for v in diff),
        )

    return dict(
        n=len(group),
        both_survived=len(live),
        gained=sum(not u["survived"] and v["survived"] for u, v in pairs),
        lost=sum(u["survived"] and not v["survived"] for u, v in pairs),
        steady_nm2=paired(live, lambda t: t["steady"]["mean_nm2"]),
        steady_abs_w=paired(live, lambda t: t["steady"]["mean_abs_w"]),
        active_work_j=paired(live, lambda t: t["active_cost"]["work_abs_j"]),
        peak_mm=paired(both, lambda t: t["peak_mm"]),
        settle_ms=paired(recovered, lambda t: t["settle_ms"]),
    )


def aggregate(cases):
    groups = dict(all=cases, remaining=[r for r in cases if not r["development"]])
    for flag in ("relay_s1", "relay_s2"):
        groups[flag] = [r for r in cases if r["actor"] == flag]
    for cohort in reach.SETS:
        groups[cohort] = [r for r in cases if r["cohort"] == cohort]

    def summarize(rows):
        return dict(
            arms={m: stats([d[m] for d in rows]) for m in MODES},
            guard_vs_joint=compare(rows, "joint"),
            guard_vs_anchor=compare(rows, "anchor"),
        )

    return dict(
        direct={
            m: anchor.distribution(r["direct"][m] for r in cases)
            for m in ("damp", "free")
        },
        quiet={
            k: summarize([r["quiet"] for r in group]) for k, group in groups.items()
        },
        pulse={
            k: summarize([r["pulse"] for r in group]) for k, group in groups.items()
        },
    )


def study(folder, *, replay=True):
    cases = fixtures()
    if replay:
        simulate(folder, cases)
    samples = []
    for name, b, r, old in cases:
        direct = old["trials"]
        prev = direct["rise"]["prefix_sha256"]["10000"]
        need(
            prev == direct["rise_free"]["prefix_sha256"]["10000"],
            "Direct release mismatch",
        )
        obj = dict(
            actor=r["actor"],
            case=r["case"],
            cohort=name,
            development=pilot(r, b),
            direct=dict(
                damp=direct["rise"]["withdrawal_to_failure_ms"],
                free=direct["rise_free"]["withdrawal_to_failure_ms"],
            ),
        )
        for load, f in (("quiet", 0), ("pulse", FORCE)):
            obj[load] = {m: measure(folder, r, m, b, f) for m in MODES}
            need(
                all(x["prefix_sha256"]["10000"] == prev for x in obj[load].values()),
                "Changed 10-second prefix",
            )
        for m in MODES:
            need(
                obj["quiet"][m]["prefix_sha256"]["12000"]
                == obj["pulse"][m]["prefix_sha256"]["12000"],
                "Pulse changed earlier motion",
            )
        samples.append(obj)
    negative = {}
    for task in tasks(cases):
        if len(task) == 4:
            continue
        r, mode, b, f, fault, stamp = task
        old = next(
            x["pulse"]["guard"]
            for x in samples
            if x["actor"] == r["actor"]
            and x["case"] == r["case"]
            and x["cohort"] == "historical"
        )
        t = measure(folder, *task)
        need(
            t["prefix_sha256"][str(stamp)] == old["prefix_sha256"][str(stamp)],
            "Pre-injection divergence",
        )
        negative[str(stamp) + "_" + fault] = t
    need(len(negative) + len(samples) * 6 == 180, "Branch total")
    return dict(episodes=samples, negative=negative, summary=aggregate(samples))


def report(data):
    paths = (
        Path("tools/landing_hold.py"),
        HERE / "seat.hpp",
        Path("tools/anchor_hold.py"),
        anchor.HERE / "park.hpp",
        Path("tools/tide_hold.py"),
        Path("tools/reach_hold.py"),
        Path("tools/arc_recovery/local.hpp"),
        Path("cpp_deploy/src/mujoco_backend.cpp"),
        Path("cpp_deploy/src/main_cpp_sim.cpp"),
        Path("tools/cadence_rt/CMakeLists.txt"),
    )
    return dict(
        source_sha256={p.as_posix(): sha(p) for p in paths},
        anchor_sha256=PRIOR,
        controller_sha256=hashlib.sha256(local_override().encode()).hexdigest(),
        protocol=dict(
            branches=180,
            settled_states=28,
            force_n=FORCE,
            axis_xy=[0.6, -0.8],
            impulse_ms=[12000, 12100],
            fade_ms=[10000, 11000],
            gain_fraction=SCALE,
            damping_fraction=SCALE**0.5,
            control_end_ms=LIMIT,
            damping_observation_ms=1000,
            arms=dict(
                anchor="Continue prior powered Anchor stance.",
                joint="Capture and blend into a weaker biased PD hold without ankle feedback.",
                guard="Matched weaker PD plus bounded tilt, joint and filtered rate feedback at the ankles.",
            ),
            scope="SIL only. All three arms retain power until a fault or the 15 s deadline. The existing Anchor report supplies direct damping and simulated zero actuator controls at 10 s. A zero command does not model a power loss. No physical robot, thermal or battery measurements.",
            selection="28 prior Coast successes, selected before this study. Two historical s1 states used in pilot testing. The other 26 still share model and terrain families. The 20 earlier failures cannot be helped by this late transfer.",
            criteria="First physical violation and retained authority through 15 s determine survival. Settled is 100 ms of double support, pelvis height >=0.50 m, tilt <=18 degrees and absolute heading speed <=0.30 m/s. The impulse response window spans 12-14 s and follows Tide. Recovery times only among confirmed recoveries. Timed withdrawal after 15 s is assessed only among active survivors.",
            load="3 identical prefixes per 10 s context, matched pulse and no-pulse through 12 s. Work integrates absolute simulated shaft power over 10-15 s. Squared motor torque and absolute power use 14-15 s among survivors. Torque request and applied values are separate. Counted clips are joint-ticks. No electrical savings inferred.",
        ),
        **data,
    )


def save(doc, out):
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes((json.dumps(doc, indent=2, allow_nan=False) + "\n").encode())
    print(sha(out))
    for key in ("quiet", "pulse"):
        for m, v in doc["summary"][key]["all"]["arms"].items():
            print(
                key,
                m,
                v["survived"],
                v["settled"],
                v["after_damp_ms"],
                v["steady_nm2"],
                v["recovered"],
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="landing-hold-") as tmp:
        save(report(study(Path(tmp))), args.out)
