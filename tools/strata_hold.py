"""SIL-only, paid support beyond a recovered Tempo trajectory with explicit authority."""

from __future__ import annotations
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
import subprocess
from pathlib import Path
import tempfile
import numpy as np
from tools import tempo_hold as prior
from tools.tempo_hold import old, anchor, tide, span, patch, need, sha, RECORD

HERE = Path("tools/strata_hold")
OUT = Path("review/g1-strata/hold.json")
PRIOR = "e685fcfa3783a366b9f744072e3a8834c786f202cfaf25fea6661b7034fc5f2e"
LIMIT = 21000


def local_override():
    source = prior.local_override()
    for a, b in (
        ('#include "catch.hpp"', '#include "rest.hpp"'),
        ("tempo::Catch seat_{};", "strata::Rest seat_{};"),
        ("seat_.adapt(c,s,cfg,t,stance_)", "seat_.rest(c,s,cfg,t,stance_)"),
        (
            "hip_bias,predicted",
            "hip_bias,predicted,ready2,progress2,extension,min_knee",
        ),
        (
            "<<(latch_?0:seat_.peak)<<",
            """<<(latch_?0:seat_.peak)<<','<<seat_.ready<<','<<seat_.progress<<','<<seat_.extension<<','<<std::min(s.q[3],s.q[9])<<""",
        ),
    ):
        source = patch(source, a, b)
    return patch(
        source, "trip_+deadline_+500", "trip_+deadline_+(deadline_==7500?500:1000)"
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
  const int zero=(std::stoi(std::getenv("SPAN_BLACKOUT"))+30)/2;
  const double second=std::stod(std::getenv("STRATA_SECOND"));
  const double force=std::stod(std::getenv("LANDING_FORCE"));
  energy<<"tick,free,nm2,knee_nm2,positive,negative,abs_nm,peak_nm,shaft_ratio,peak_j,ratio_j,fx,fy\\n"<<std::setprecision(16);""",
    )
    main = patch(
        main,
        "plant.step_physics();",
        """const double load=(k-zero>=6000 && k-zero<6050)?force:0;
    const double amp=std::abs(force);
    const bool xonly=amp==55 || amp==85;
    const bool yonly=amp==65 || amp==95 || force==75;
    const double f2=(k-zero>=9000 && k-zero<9050)?second:0;
    const double fx=(yonly?0:xonly?load:.6*load) + .6*f2;
    const double fy=(yonly?load:xonly?0:-.8*load) + .8*f2;
    plant.impulse(fx,fy);
    if(fixture.free()) plant.release_actuators();
    plant.step_physics();
    energy<<k<<','<<fixture.free();
    plant.energy(energy);
    energy<<','<<fx<<','<<fy<<char(10);""",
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
    int jpeak=0,jratio=0;
    double sq=0,knees=0,positive=0,negative=0,effort=0,peak=0,mx=0;
    for(int j=0;j<kNumJoints;++j) {
        const double tau=d_->actuator_force[ctrl_idx_[j]];
        const double watts=tau*d_->qvel[qvel_idx_[j]];
        sq+=tau*tau;
        double r=(tau>0?tau:-tau)/limits_[j];
        if(r>mx){mx=r; jratio=j;}
        if(j==3 || j==9) knees+=tau*tau;
        positive+=watts>0?watts:0;
        negative+=watts<0?-watts:0;
        effort+=tau>0?tau:-tau;
        if(std::abs(tau)>peak){peak=std::abs(tau); jpeak=j;}
    }
    out<<','<<sq<<','<<knees<<','<<positive<<','<<negative<<','<<effort<<','<<peak<<','<<mx<<','<<jpeak<<','<<jratio;
  }" backend "${backend}")
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/mujoco_backend.hpp" "${backend}")
overlay("${pivot}/pivot.hpp" """.rstrip(),
    )
    cmake += f'\ntarget_include_directories(g1_cadence_sim BEFORE PRIVATE "{bench.resolve()}" "{HERE.resolve()}" "{old.reach.HERE.resolve()}" "{Path("tools").resolve()}" "{Path("tools/cadence_rt").resolve()}")\n'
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


def path(folder, r, arm, blackout, force, second=0, fault="normal", inject=16500):
    return span.location(folder, r, f"{arm}_{force}_{second}_{inject}", fault, blackout)


def run(exe, folder, r, arm, blackout, force, second=0, fault="normal", inject=16500):
    work = path(folder, r, arm, blackout, force, second, fault, inject)
    work.mkdir()

    out = work / "branch.csv"
    pose = work / "branch.pose"
    args = [
        exe,
        old.ROOT / (r["course"] + ".mjb"),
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
            "REACH_END": str(15000 if arm == "damp" else LIMIT),
            "TIDE_ARM": "coast",
            "ANCHOR_EXTENSION": "0.62",
            "LANDING_ARM": "tempo",
            "STRATA_ARM": arm,
            "STRATA_SECOND": str(second),
            "LANDING_FORCE": str(force),
            "LANDING_SCALE": str(prior.GAIN),
            "ANCHOR_INJECT": str(inject),
            "ANCHOR_END": "damp",
            "ANCHOR_METER": str(work / "meter.csv"),
            "SPAN_BLACKOUT": str(blackout),
            "SPAN_FAULT": fault,
            "SPAN_NET": str(old.BLIND),
            "SPAN_AUDIT": str(work / "audit.csv"),
        },
        capture_output=True,
        text=True,
        timeout=90,
    )
    need(proc.returncode == 0, proc.stderr)
    return work


LOADS = {"forward": 0, "down": -75, "up": 75}
ARMS = ("tempo", "strata")
DEV = (
    ("historical", "relay_s1", "h6_x102_w32_v58_combined"),
    ("historical", "relay_s1", "flat_cadence_v72_combined"),
    ("historical", "relay_s2", "gap274_offset126_v83_combined"),
    ("earlier_noisy", "relay_s2", "flat_cadence_v72_combined"),
)


def fixtures():
    need(sha(prior.OUT) == PRIOR, "Changed Tempo")
    ref = json.loads(prior.OUT.read_bytes())
    for name, digest in ref["source_sha256"].items():
        need(sha(Path(name)) == digest, name)
    index = {prior.key(x): x for x in ref["episodes"]}
    out = []
    for name, b, r, _, extra in prior.fixtures():
        z = index.pop((name, r["actor"], r["case"]))
        need(("lateral" in z) == bool(extra), "Different stress selection")
        out.append((name, b, r, z))
    need(not index and len(out) == 28, "Changed sample")
    return out


def jobs(rows):
    tasks = []
    for _, b, r, ref in rows:
        tasks.extend((r, m, b, 60, 0) for m in ARMS)
        if "lateral" in ref:
            tasks.append((r, "damp", b, 60, 0))
            tasks.extend((r, m, b, 60, f) for f in (-75, 75) for m in ARMS)
    r = next(
        r
        for _, b, r, _ in rows
        if b == 1600 and r["actor"] == "relay_s1" and r["scene"] == "flat"
    )
    tasks.extend(
        (r, "strata", 1600, 60, -75, f, t) for f in old.NEGATIVE for t in (16000, 18050)
    )
    tasks.append((r, "strata", 1600, 60, -75))
    need(len(tasks) == 109, "Unexpected trial count")
    return tasks


def simulate(folder):
    exe = compile_bench(folder)
    tasks = jobs(fixtures())
    with ThreadPoolExecutor(4) as pool:
        for i, p in enumerate(pool.map(lambda args: run(exe, folder, *args), tasks), 1):
            if i % 8 == 0 or i == len(tasks):
                print(i, p.name, flush=True)


def validate(a, p, e, arm, force, second, fault, inject):
    n = 8000 if arm == "damp" else 11500
    end = 7500 if arm == "damp" else 10500
    t = np.arange(n)
    active = int((a["phase"] != b"damp").sum())
    why = a["reason"][-1].decode()
    f1 = force * ((t >= 6000) & (t < 6050))
    f2 = second * ((t >= 9000) & (t < 9050))
    need(
        force == 60
        and second in LOADS.values()
        and np.array_equal(e["fx"], 0.6 * f1 + 0.6 * f2)
        and np.array_equal(e["fy"], -0.8 * f1 + 0.8 * f2),
        "Wrong impulse",
    )
    need(
        7500 <= active <= end
        and np.array_equal(a["phase"] == b"damp", t >= active)
        and np.all(a["phase"][5000:active] == b"hold")
        and np.all(p["packet_seq"] == 0)
        and np.array_equal(p["stop"], t >= active)
        and np.all(a["reason"][:active] == b"none")
        and np.all(a["reason"][active:] == why.encode())
        and np.all(a["abs_nm"][active:] == 0)
        and np.all(a["age_us"][5000:] == 0)
        and np.all(a["network_calls"][5000:] == 165)
        and np.all(a["knee_kp"][active:] == 0)
        and np.all(a["max_ratio"][5000:active] <= 0.285002)
        and np.all(a["max_ratio"] <= 0.800001),
        "Authority or request limit",
    )
    if fault == "normal":
        need(
            why in ("deadline", "tilt", "sensor", "upstream_estop")
            and (why == "deadline") == (active == end),
            "Unexpected stop",
        )
    else:
        need(why == tide.NEGATIVE[fault] and active * 2 == inject, "Missed stop")
    prior.check_adaptation(a, "tempo", active)
    progress = a["progress2"]
    delta = np.diff(progress, prepend=0)
    need(
        np.all((delta == 0) | (delta == 1))
        and progress[-1] <= 1000
        and np.all((a["ready2"] >= 0) & (a["ready2"] <= 100))
        and np.all(delta[(t < 7500) | (t >= active)] == 0)
        and np.all(a["ready2"][delta > 0] == 100)
        and np.all(np.roll(a["boost"], 1)[delta > 0] <= 1e-5)
        and (arm == "strata" or progress[-1] == 0),
        "Unqualified motion",
    )
    u = progress / 1000
    w = u**3 * (10 + u * (-15 + 6 * u))
    extension = a["extension"]
    need(
        np.all((extension >= 0) & (extension <= 0.100001))
        and np.allclose(extension * w[-1], w * extension[-1], rtol=0, atol=2e-6),
        "Unexpected posture path",
    )
    return active, why


def load_meter(e, start, end):
    if start == end:
        return None
    window = e[start:end]
    j = int(np.argmax(window["peak_nm"]))
    k = int(np.argmax(window["shaft_ratio"]))
    over_nm = window["peak_nm"] > 20.00001
    over_ratio = window["shaft_ratio"] > 0.300001
    return dict(
        ticks=len(window),
        peak_nm=float(window["peak_nm"][j]),
        peak_joint=int(window["peak_j"][j]),
        peak_ms=2 * (start + j + 1),
        peak_ratio=float(window["shaft_ratio"][k]),
        ratio_joint=int(window["ratio_j"][k]),
        ratio_ms=2 * (start + k + 1),
        over_nm_ticks=int(over_nm.sum()),
        over_ratio_ticks=int(over_ratio.sum()),
        over_ticks=int((over_ratio | over_nm).sum()),
        over_peak_joint_ticks={
            str(i): int((over_nm & (window["peak_j"] == i)).sum())
            for i in np.unique(window["peak_j"][over_nm]).astype(int)
        },
        over_ratio_joint_ticks={
            str(i): int((over_ratio & (window["ratio_j"] == i)).sum())
            for i in np.unique(window["ratio_j"][over_ratio]).astype(int)
        },
    )


def measure(folder, r, arm, b, force, second=0, fault="normal", inject=16500):
    work = path(folder, r, arm, b, force, second, fault, inject)
    trip = (b + 30) // 2
    n = 8000 if arm == "damp" else 11500
    end = 7500 if arm == "damp" else 10500
    data = tide.read_table(work / "audit.csv")
    rows = tide.read_table(
        work / "branch.csv", tide.PLANT + ("fail_height", "fail_tilt", "fail_drop")
    )
    meter = tide.read_table(work / "meter.csv")
    pose = (work / "branch.pose").read_bytes()
    need(
        len(rows) == len(meter) == trip + n
        and len(data) == n + 15
        and len(pose) == RECORD * (len(rows) + 1)
        and np.array_equal(data["tick"], np.arange(b // 2, len(rows)))
        and np.array_equal(meter["tick"], np.arange(len(rows)))
        and np.all(meter["free"] == 0)
        and np.all(rows["survived"][: trip + 7500] == 1)
        and np.array_equal(data["armed"], data["tick"] >= trip - 10)
        and np.array_equal(data["expired"], data["tick"] >= trip),
        "Length, arming or deadline mismatch",
    )
    need(
        np.allclose(
            rows["power_W"],
            meter["positive"] + meter["negative"],
            rtol=1e-9,
            atol=1e-10,
        ),
        "Mechanical work mismatch",
    )
    a = data[15:]
    p = rows[trip:]
    e = meter[trip:]
    active, why = validate(a, p, e, arm, force, second, fault, inject)
    servo = json.loads((work / "servo.json").read_bytes())
    drive = json.loads((work / "drive.json").read_bytes())
    need(
        servo["bypass"] == 29 * (n - active)
        and not drive["invalid_inputs"]
        and drive["peak_output_ratio"] <= 1.000001,
        "Invalid axis model",
    )
    first = anchor.first_ms(p["survived"] == 0)
    live = active == end and (first is None or first > 2 * end)
    stable = (
        (p["left_support"] > 0)
        & (p["right_support"] > 0)
        & (p["h_rel"] >= 0.50)
        & (p["pelvis_tilt_deg"] <= 18)
        & (np.abs(p["vx_heading"]) <= 0.30)
    )

    def prefix(ms):
        return hashlib.sha256(pose[: (trip + ms // 2 + 1) * RECORD]).hexdigest()

    starts = np.flatnonzero(a["progress2"] > 0)
    ends = np.flatnonzero(a["progress2"] == 1000)
    paid = live and arm != "damp"
    return dict(
        active_ms=active * 2,
        reason=why,
        first_failure_ms=first,
        first_causes=[
            k
            for k in ("fail_height", "fail_tilt", "fail_drop")
            if first and p[k][first // 2 - 1]
        ],
        live_to_deadline=live,
        settled=live and bool(np.all(stable[end - 50 : end])),
        stable_last_s=live and bool(np.all(stable[end - 500 : end])),
        loss_after_stop_ms=first - active * 2 if first and first > active * 2 else None,
        stop_censored=first is None,
        observation_ms=2 * (n - active),
        motion_start_ms=2 * int(starts[0]) if len(starts) else None,
        motion_end_ms=2 * int(ends[0] + 1) if len(ends) else None,
        progress=int(a["progress2"][-1]),
        extension_rad=float(a["extension"][-1]),
        minimum_knee_rad=float(np.min(a["min_knee"][7500:active]))
        if active > 7500
        else None,
        pre_meter=load_meter(e, 5000, 7500),
        meter=load_meter(e, 7500, active),
        damping_meter=load_meter(e, active, n),
        max_request_ratio=float(np.max(a["max_ratio"][7500:active], initial=0)),
        max_request_nm=float(np.max(a["predicted"][7500:active], initial=0)),
        clipped_joints=int(a["clipped"][7500:active].sum()),
        powered=anchor.power(e[7500:end]) if paid else None,
        shift=anchor.power(e[7500:8500]) if paid else None,
        pre_second=anchor.power(e[8500:9000]) if paid else None,
        steady=anchor.power(e[10000:end]) if paid else None,
        peak_tilt_deg=float(np.max(p["pelvis_tilt_deg"][7500:active], initial=0)),
        settled_low_gain=live
        and bool(np.all(a["boost"][end - 50 : end] <= 1e-5))
        and bool(np.all(stable[end - 50 : end])),
        response=tide.response(p, 18000, active, first) if second else None,
        prefix_sha256={
            str(t): prefix(t) for t in (15000, 16000, 18000, 18050, 21000) if t <= 2 * n
        },
        pose_sha256=hashlib.sha256(pose).hexdigest(),
        audit_sha256=sha(work / "audit.csv"),
        csv_sha256=sha(work / "branch.csv"),
        meter_sha256=sha(work / "meter.csv"),
    )


def verify_prefix(t, ref):
    m = t["pre_meter"]
    need(
        t["prefix_sha256"]["15000"] == ref["prefix_sha256"]["15000"]
        and m["peak_ratio"] == ref["max_shaft_ratio"]
        and m["peak_nm"] == ref["max_applied_nm"]
        and m["over_ticks"] == ref["over_any_ticks"],
        "Different Tempo prefix",
    )


def summarize(records):
    live = [t for t in records if t["live_to_deadline"]]
    paid = [t for t in live if t["powered"]]
    meters = [t["meter"] for t in records if t["meter"]]
    dist = anchor.distribution
    return dict(
        n=len(records),
        survived=len(live),
        settled=sum(t["settled"] for t in live),
        settled_one_s=sum(t["stable_last_s"] for t in live),
        settled_low_gain=sum(t["settled_low_gain"] for t in live),
        finished_motion=sum(t["progress"] == 1000 for t in records),
        finish_ms=dist(t["motion_end_ms"] for t in records),
        knee_min_rad=min(
            (
                t["minimum_knee_rad"]
                for t in records
                if t["minimum_knee_rad"] is not None
            ),
            default=None,
        ),
        recovered=sum(
            t["response"] is not None and t["response"].get("settle_ms") is not None
            for t in live
        ),
        peak_mm=dist(t["response"].get("peak_mm") for t in live if t["response"]),
        settle_ms=dist(t["response"].get("settle_ms") for t in live if t["response"]),
        censored=sum(t["stop_censored"] for t in live),
        lost_by_1s=sum(
            t["loss_after_stop_ms"] is not None and t["loss_after_stop_ms"] <= 1000
            for t in live
        ),
        loss_after_stop_ms=dist(t["loss_after_stop_ms"] for t in live),
        peak_tilt_deg=max(t["peak_tilt_deg"] for t in records) if meters else None,
        ticks=sum(m["ticks"] for m in meters),
        peak_ratio=max((m["peak_ratio"] for m in meters), default=None),
        peak_nm=max((m["peak_nm"] for m in meters), default=None),
        over_ratio_ticks=sum(m["over_ratio_ticks"] for m in meters),
        over_nm_ticks=sum(m["over_nm_ticks"] for m in meters),
        over_trials=sum(m["over_ticks"] > 0 for m in meters),
        steady_nm2=dist(t["steady"]["mean_nm2"] for t in paid),
        steady_knee_nm2=dist(t["steady"]["knee_mean_nm2"] for t in paid),
        steady_w=dist(t["steady"]["mean_abs_w"] for t in paid),
        work_j=dist(t["powered"]["work_abs_j"] for t in paid),
        effort_nm2_s=dist(t["powered"]["integral_nm2_s"] for t in paid),
    )


def paired(rows):
    def delta(section, key):
        x = [(r["tempo"][section], r["strata"][section]) for r in rows]
        x = [
            (a[key], b[key])
            for a, b in x
            if a and b and a.get(key) is not None and b.get(key) is not None
        ]
        return dict(
            n=len(x),
            tempo=anchor.distribution(a for a, _ in x),
            strata=anchor.distribution(b for _, b in x),
            lower=sum(b < a for a, b in x),
            equal=sum(a == b for a, b in x),
            delta=anchor.distribution(round(b - a, 6) for a, b in x),
            percent=anchor.distribution(round((b / a - 1) * 100, 4) for a, b in x if a),
        )

    return {
        name: delta(section, key)
        for name, section, key in (
            ("steady_nm2", "steady", "mean_nm2"),
            ("steady_knee_nm2", "steady", "knee_mean_nm2"),
            ("steady_w", "steady", "mean_abs_w"),
            ("effort_nm2_s", "powered", "integral_nm2_s"),
            ("work_j", "powered", "work_abs_j"),
            ("shift_j", "shift", "work_abs_j"),
            ("peak_mm", "response", "peak_mm"),
            ("settle_ms", "response", "settle_ms"),
        )
    }


def aggregate(rows):
    need(
        len({prior.key(r) for r in rows}) == len(rows) == 28
        and sum("damp" in r for r in rows) == 8
        and sum(r["development"] for r in rows) == 4,
        "Incomplete set",
    )

    def group(items):
        return dict(
            tempo=summarize([r["tempo"] for r in items]),
            strata=summarize([r["strata"] for r in items]),
            paired=paired(items),
        )

    summary = {"damp": summarize([r["damp"] for r in rows if "damp" in r])}
    for key in LOADS:
        samples = [r for r in rows if key in r]
        need(len(samples) == (28 if key == "forward" else 8), "Unpaired condition")
        summary[key] = dict(
            all=group([r[key] for r in samples]),
            remaining=group([r[key] for r in samples if not r["development"]]),
        )
    return summary


def study(folder, replay=True):
    if replay:
        simulate(folder)
    cases = fixtures()
    episodes = []
    for cohort, b, r, source in cases:
        trial = dict(
            cohort=cohort,
            actor=r["actor"],
            case=r["case"],
            development=prior.key(source) in DEV,
        )
        ref = source["forward"]["tempo"]
        for key, second in LOADS.items():
            if second and "lateral" not in source:
                continue
            trial[key] = {}
            for mode in ARMS:
                t = measure(folder, r, mode, b, 60, second)
                verify_prefix(t, ref)
                trial[key][mode] = t
                if second:
                    matched = trial["forward"][mode]
                    need(
                        t["prefix_sha256"]["18000"] == matched["prefix_sha256"]["18000"]
                        and t["pre_second"] == matched["pre_second"],
                        "Pulse changed prior path",
                    )
        if "lateral" in source:
            d = measure(folder, r, "damp", b, 60)
            verify_prefix(d, ref)
            need(
                d["csv_sha256"] == ref["csv_sha256"]
                and d["pose_sha256"] == ref["pose_sha256"]
                and d["loss_after_stop_ms"] == ref["withdrawal_ms"],
                "Changed original withdrawal",
            )
            trial["damp"] = d
        episodes.append(trial)
    negative = {}
    tasks = jobs(cases)
    control = measure(folder, *tasks[-1])
    for args in tasks:
        if len(args) == 5:
            continue
        r, _, _, _, _, fault, stamp = args
        t = measure(folder, *args)
        ref = next(
            row
            for row in episodes
            if row["cohort"] == "historical"
            and r["actor"] == row["actor"]
            and r["case"] == row["case"]
        )
        need(
            control["prefix_sha256"]["18000"]
            == ref["forward"]["strata"]["prefix_sha256"]["18000"]
            and t["prefix_sha256"][str(stamp)] == control["prefix_sha256"][str(stamp)],
            "Fault prefix changed",
        )
        negative[f"{fault}_{stamp}"] = t
    need(len(negative) == 12, "Missing fault")
    return dict(
        episodes=episodes,
        negative=negative,
        fault_control=control,
        summary=aggregate(episodes),
    )


def report(data):
    files = json.loads(prior.OUT.read_bytes())["source_sha256"].copy()
    for p in (
        HERE / "rest.hpp",
        Path("tools/strata_hold.py"),
        Path("tools/reach_hold.py"),
        Path("tools/span_handoff.py"),
        Path("tools/anchor_hold/park.hpp"),
        Path("tools/foresight_watch/drive.hpp"),
    ):
        files[p.as_posix()] = sha(p)
    return dict(
        tempo_sha256=PRIOR,
        source_sha256=files,
        controller_sha256=hashlib.sha256(local_override().encode()).hexdigest(),
        protocol=dict(
            new_branches=109,
            states=28,
            development=4,
            second_pulse_states=8,
            negative=12,
            nominal_fault_controls=1,
            original_stop_replays=8,
            clock="2 ms tick from the age trip. Command times refer to the beginning of the step. Shaft maxima and first physical failure use post-step time.",
            authorization="Independent SIL runs with fixed preauthorized 15 s or 21 s local budgets. The latter is identical for the two powered arms. No extension of a running deadline or permission to resume after stop.",
            exposure="28 previously stable Tempo / Landing states out of 48. Four states probed during engineering are flagged development. Same two policy seeds, model, surfaces and blackout families. This is a conditional study.",
            wrench_n=dict(first=[36, -48], down=[-45, -60], up=[45, 60]),
            first_pulse_ms=[12000, 12100],
            second_pulse_ms=[18000, 18100],
            groups="Forward has no second pulse. Down and up reuse the frozen eight-state Tempo subset. All pulses act on the pelvis. The direction and timing are invisible to the powered controller.",
            posture="100 qualifying ticks at low boost and small previous error, balanced support proxy, adequate confidence and upright pelvis. Advance a 1000-tick quintic ramp while eligible. Extend both legs up to 0.10 rad and redistribute 40% of the captured paired hip/ankle bias difference. Tempo feedback stays active.",
            active_interval_ms=[15000, 21000],
            steady_interval_ms=[20000, 21000],
            monitor="All 29 MuJoCo motor forces after integration. Actual peak Nm and peak fraction use their own joint indices. Count ticks with any motor over 20 Nm or 30% using numerical tolerances 1e-5 and 1e-6. Tie attributed to first maximizing joint. pre_meter covers [10,15) s, meter covers [15,stop), damping_meter follows stop.",
            units="Paired differences Strata minus Tempo, percentages relative to Tempo per pair. Sum of squared joint torques and absolute mechanical work are separate proxies. Neither is battery power. The shift metric always covers 15-17 s, including any pauses.",
            stop="Scheduled damping at 15 s (1 s follow-up) or 21 s (2 s follow-up). Censoring means no failure observed in the available interval. Damping is distinct from passive or unpowered standing. Faults retain the original simulation horizon.",
            faults_ms=[16000, 18050],
        ),
        **data,
    )


def save(doc, out):
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes((json.dumps(doc, indent=2, allow_nan=False) + "\n").encode())
    print(sha(out))
    for name in LOADS:
        for m in ARMS:
            x = doc["summary"][name]["all"][m]
            print(
                name,
                m,
                x["survived"],
                x["settled"],
                x["steady_nm2"],
                x["over_ratio_ticks"],
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="strata-hold-") as tmp:
        save(report(study(Path(tmp))), args.out)
