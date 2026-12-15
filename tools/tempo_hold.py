"""Tempo SIL. Bounded variable-impedance transfer and reserve allocation."""

from __future__ import annotations
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import subprocess
from pathlib import Path
import tempfile
import numpy as np
from tools import landing_hold as old, landing_recover as scan
from tools.landing_hold import anchor, span, tide, patch, need, sha, LIMIT, RECORD

HERE = Path("tools/tempo_hold")
OUT = Path("review/g1-tempo/hold.json")
PRIOR = "fb10447aee8839ff0fe9fb200e15e9fa894132692ff0092182e35ed4562de605"
SCAN = "42d1c1aa08e5dfd1a835e1da98e08529b8e5279bbaf76a9e7aaef9d28fe3f9dc"


def local_override():
    source = old.local_override()
    for token, update in (
        ('#include "seat.hpp"', '#include "catch.hpp"'),
        ("landing::Seat seat_{};", "tempo::Catch seat_{};"),
        ("!seat_.apply(c,s,cfg,t)", "!seat_.adapt(c,s,cfg,t,stance_)"),
        ("knee_kp,knee_kd", "knee_kp,knee_kd,boost,trigger,cross,hip_bias,predicted"),
        (
            "<<output_.cmd.kd[3]<<",
            """<<output_.cmd.kd[3]<<','<<seat_.boost<<','<<seat_.detector
        <<','<<(latch_?0:seat_.shared)<<','<<(latch_?0:seat_.bias_roll)<<','<<(latch_?0:seat_.peak)<<""",
        ),
    ):
        source = patch(source, token, update)
    return source


GAIN = 2.0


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
  energy<<"tick,free,nm2,knee_nm2,positive,negative,abs_nm,peak_nm,shaft_ratio,fx,fy\\n"<<std::setprecision(16);""",
    )
    main = patch(
        main,
        "plant.step_physics();",
        """const double load=(k-zero>=6000 && k-zero<6050)?force:0;
    const double amp=std::abs(force);
    const bool xonly=amp==55 || amp==85;
    const bool yonly=amp==65 || amp==95 || force==75;
    const double fx=yonly?0:xonly?load:.6*load;
    const double fy=yonly?load:xonly?0:-.8*load;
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
    double sq=0,knees=0,positive=0,negative=0,effort=0,peak=0,mx=0;
    for(int j=0;j<kNumJoints;++j) {
        const double tau=d_->actuator_force[ctrl_idx_[j]];
        const double watts=tau*d_->qvel[qvel_idx_[j]];
        sq+=tau*tau;
        double r=(tau>0?tau:-tau)/limits_[j];
        if(r>mx)mx=r;
        if(j==3 || j==9) knees+=tau*tau;
        positive+=watts>0?watts:0;
        negative+=watts<0?-watts:0;
        effort+=tau>0?tau:-tau;
        if(tau>peak) peak=tau;
        if(-tau>peak) peak=-tau;
    }
    out<<','<<sq<<','<<knees<<','<<positive<<','<<negative<<','<<effort<<','<<peak<<','<<mx;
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


def key(d):
    return d["cohort"], d["actor"], d["case"]


def fixtures():
    need(sha(old.OUT) == PRIOR and sha(scan.OUT) == SCAN, "Landing reference changed")
    d = json.loads(old.OUT.read_bytes())
    for p, h in d["source_sha256"].items():
        need(sha(Path(p)) == h, p)
    baseline = {key(x): x for x in d["episodes"]}
    stress = {key(x): x for x in json.loads(scan.OUT.read_bytes())["episodes"]}
    rows = []
    for name, b, r, _ in old.fixtures():
        k = (name, r["actor"], r["case"])
        rows.append((name, b, r, baseline.pop(k), stress.pop(k, None)))
    need(
        not baseline
        and not stress
        and len(rows) == 28
        and sum(z is not None for *_, z in rows) == 8,
        "Cohort mismatch",
    )
    return rows


def tasks(rows):
    jobs = []
    for _, b, r, record, extra in rows:
        jobs.extend((r, "tempo", b, f) for f in (0, 60))
        if extra:
            jobs.extend(
                (r, m, b, f)
                for m, f in (
                    ("guard", 60),
                    ("tempo", -90),
                    ("guard", 75),
                    ("tempo", 75),
                    ("local", 60),
                    ("silent", 60),
                )
            )
    r = next(
        r
        for _, b, r, *_ in rows
        if b == 1600 and r["actor"] == "relay_s1" and r["scene"] == "flat"
    )
    jobs.extend(
        (r, "tempo", 1600, 60, k, t) for k in old.NEGATIVE for t in (10500, 12050)
    )
    return jobs


# Signed force labels are distinct from the original diagonal pulse tests.
STAIR_X = (55, -55, 85, -85)
STAIR_Y = (65, -65, 95, -95)


# Post-hoc margin diagnosis. The first three cells were selected for a
# measured >30% transient, the last two revisit the staircase at fixed gains.
RESERVE = (
    ("earlier_noisy", "relay_s1", "gap201_offset78_v82_combined", 60),
    ("earlier_noisy", "relay_s1", "gap217_offset-117_v79_combined_dynamic", 75),
    ("earlier_noisy", "relay_s2", "flat_cadence_v72_combined", 60),
    ("historical", "relay_s1", "h6_x102_w32_v58_combined", 60),
    ("historical", "relay_s1", "h6_x102_w32_v58_combined", -90),
)


def reserve_jobs(rows):
    index = {(cohort, r["actor"], r["case"]): (b, r) for cohort, b, r, *_ in rows}
    jobs = []
    for n, actor, case, f in RESERVE:
        b, r = index[n, actor, case]
        jobs.append((r, "tight", b, f))
    return jobs


def reserve_results(folder, episodes):
    index = {key(r): r for r in episodes}
    out = []
    for n, actor, case, f in RESERVE:
        b = old.reach.SETS[n]
        ref = index[n, actor, case][{60: "forward", -90: "reverse", 75: "lateral"}[f]][
            "tempo"
        ]
        t = measure(folder, dict(actor=actor, case=case), "tight", b, f)
        need(
            t["prefix_sha256"]["10000"] == ref["prefix_sha256"]["10000"]
            and t["max_request_ratio"] <= 0.270002,
            "Incorrect tighter-cap branch",
        )
        out.append(dict(cohort=n, actor=actor, case=case, force=f, tempo=ref, tight=t))
    return out


def sweep_jobs(rows):
    b, r = next(
        (b, r)
        for _, b, r, *_ in rows
        if b == 1600 and r["actor"] == "relay_s1" and r["case"].startswith("h6_")
    )
    return [(r, m, b, force) for force in STAIR_X + STAIR_Y for m in ("guard", "tempo")]


def sweep_stats(points):
    return dict(
        guard=summarize([p["guard"] for p in points]),
        tempo=summarize([p["tempo"] for p in points]),
        paired=paired(points, "guard"),
    )


def add_sweep(data, folder, rows):
    stair = next(r for r in data["episodes"] if r["development"])
    jobs = sweep_jobs(rows)
    points = []
    for (r, _, b, f), (_, _, _, f2) in zip(jobs[::2], jobs[1::2], strict=True):
        need(f == f2, "Unmatched stair impulse")
        point = dict(x_n=f if f in STAIR_X else 0, y_n=f if f in STAIR_Y else 0)
        for mode in ("guard", "tempo"):
            t = measure(folder, r, mode, b, f)
            ref = stair["quiet"][mode]
            need(
                t["prefix_sha256"]["12000"] == ref["prefix_sha256"]["12000"]
                and t["pre_impulse"] == ref["pre_impulse"]
                and t["fade"] == ref["fade"],
                "Changed stair prefix",
            )
            point[mode] = t
        points.append(point)
    data["reserve_probe"] = reserve_results(folder, data["episodes"])
    data["stair_sweep"] = points
    data["summary"]["stair_sweep"] = sweep_stats(points)
    return data


def simulate(folder, *, only_sweep=False):
    exe = compile_bench(folder)
    rows = fixtures()
    jobs = ([] if only_sweep else tasks(rows)) + sweep_jobs(rows) + reserve_jobs(rows)
    with ThreadPoolExecutor(4) as pool:
        for i, p in enumerate(
            pool.map(
                lambda x: old.run(
                    exe, folder, *x, scale=0.55 if x[1] == "guard" else GAIN
                ),
                jobs,
            ),
            1,
        ):
            if i % 12 == 0 or i == len(jobs):
                print(i, p.name, flush=True)


def check_adaptation(a, mode, active):
    if mode == "guard":
        need(
            np.all(a["boost"] == 0)
            and np.all(a["hip_bias"] == 0)
            and np.all(a["cross"] == 0),
            "Reference changed",
        )
        return
    t = np.arange(len(a))
    live = (t >= 5000) & (t < active)
    delta = np.diff(a["boost"], prepend=0)
    need(
        np.all((a["boost"] >= 0) & (a["boost"] <= 1))
        and np.all((delta >= -0.00401) & (delta <= 0.05001))
        and np.all(delta[~live] == 0)
        and np.all(a["predicted"][~live] == 0)
        and np.all((a["predicted"] >= 0) & (a["predicted"] <= 19.0001))
        and np.all(a["max_ratio"][live] <= 0.285002),
        "Unsafe reserve or ramp",
    )
    need(
        np.all(a["trigger"] >= 0)
        and np.all(np.abs(a["hip_bias"]) <= 8.00001)
        and np.all(np.abs(np.diff(a["hip_bias"][:active])) <= 0.8001)
        and np.all((a["cross"] >= 0) & (a["cross"] <= 7.00001))
        and np.all(a["hip_bias"][~live] == 0)
        and np.all(a["cross"][~live] == 0)
        and (mode != "silent" or np.all(a["hip_bias"] == 0))
        and (mode != "local" or np.all(a["cross"] == 0)),
        "Support control bounds",
    )
    # Replay detector decisions. Values exactly on a threshold are rounded by
    # the text trace, so only check unambiguous high/low samples.
    high = live & (a["trigger"] > 1.00001)
    need(
        np.allclose(
            a["boost"][high],
            np.minimum(1, np.roll(a["boost"], 1)[high] + 0.05),
            atol=1e-5,
            rtol=0,
        ),
        "Missed boost",
    )


def timing(a, active):
    window = a[6000:active]
    ids = np.flatnonzero(window["boost"] > 1e-5)
    count = len(ids)
    return dict(
        pre_boost_ms=2 * int((a["boost"][5000 : min(6000, active)] > 1e-5).sum()),
        active_boost_ms=2 * count,
        first_boost_ms=2 * int(ids[0]) if count else None,
        return_ms=2 * int(ids[-1] + 1) if count and ids[-1] + 1 < len(window) else None,
        low_gain_at_end=active == 7500 and bool(np.all(window["boost"][-50:] <= 1e-5)),
        peak_boost=float(np.max(a["boost"][:active], initial=0)),
        peak_shift_nm=float(np.max(a["cross"][:active], initial=0)),
        peak_hip_nm=float(np.max(np.abs(a["hip_bias"][:active]), initial=0)),
        peak_command_nm=float(np.max(a["predicted"][5000:active], initial=0)),
    )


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
    check_adaptation(a, mode, active)
    blend = 0.55 + 0.45 * a["boost"][5000:active]
    for key, base, scale in (("knee_kp", 360, blend), ("knee_kd", 16, np.sqrt(blend))):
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
            np.all(x[(t < 5000) | (t >= active)] == 0)
            and np.all(np.abs(x) <= cap + 0.00001)
            and np.all(np.abs(np.diff(x[:active])) <= 0.8002),
            "Unexpected ankle action",
        )
    return active, why


def validate_pulse(e, force):
    t = np.arange(len(e))
    f = force * ((t >= 6000) & (t < 6050))
    need(force in (0, 60, -90, 75) + STAIR_X + STAIR_Y, "Unknown pulse")
    horizontal = force in STAIR_X
    lateral = force in STAIR_Y or force == 75
    need(
        np.array_equal(
            e["fx"], np.zeros_like(f) if lateral else f if horizontal else 0.6 * f
        )
        and np.array_equal(
            e["fy"], f if lateral else np.zeros_like(f) if horizontal else -0.8 * f
        ),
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
        adaptation=timing(a, active),
        max_shaft_ratio=maximum(e["shaft_ratio"][active_slice]),
        over_30pct_ticks=int((e["shaft_ratio"][active_slice] > 0.300001).sum()),
        over_any_ticks=int(
            (
                (e["shaft_ratio"][active_slice] > 0.300001)
                | (e["peak_nm"][active_slice] > 20.00001)
            ).sum()
        ),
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


def summarize(samples):
    out = old.stats(samples)
    known = [t for t in samples if "adaptation" in t]
    out["shaft_samples"] = len(known)
    if known:
        info = [t["adaptation"] for t in known]
        out.update(
            maximum_shaft_ratio=max(t["max_shaft_ratio"] for t in known),
            shaft_over_30pct_ticks=sum(t["over_30pct_ticks"] for t in known),
            shaft_over_either_ticks=sum(t["over_any_ticks"] for t in known),
            shaft_over_trials=sum(t["over_any_ticks"] > 0 for t in known),
            peak_command_nm=max(t["peak_command_nm"] for t in info),
            boost_prior=sum(t["pre_boost_ms"] > 0 for t in info),
            boost_trials=sum(t["active_boost_ms"] > 0 for t in info),
            first_boost_ms=anchor.distribution(t["first_boost_ms"] for t in info),
            active_boost_ms=anchor.distribution(t["active_boost_ms"] for t in info),
            final_return_ms=anchor.distribution(t["return_ms"] for t in info),
            settled_low_gain=sum(
                t["settled"] and t["adaptation"]["low_gain_at_end"] for t in known
            ),
            peak_shift_nm=max(t["peak_shift_nm"] for t in info),
            peak_hip_nm=max(t["peak_hip_nm"] for t in info),
        )
    return out


def paired(group, baseline):
    rows = [dict(base=r[baseline], guard=r["tempo"]) for r in group]
    d = old.compare(rows, "base")
    for v in d.values():
        if isinstance(v, dict) and "guard" in v:
            v["tempo"] = v.pop("guard")
    return d


def aggregate(episodes):
    groups = {}
    for load in ("quiet", "forward", "reverse", "lateral"):
        data = [r[load] for r in episodes if load in r]

        def profile(sample):
            return dict(
                guard=summarize([r["guard"] for r in sample]),
                tempo=summarize([r["tempo"] for r in sample]),
                paired=paired(sample, "guard"),
            )

        groups[load] = dict(
            all=profile(data),
            remaining=profile(
                [r[load] for r in episodes if load in r and not r["development"]]
            ),
        )
    stress = [r["forward"] for r in episodes if "lateral" in r]
    groups["ablation"] = {
        m: summarize([r[m] for r in stress])
        for m in ("guard", "local", "silent", "tempo")
    }
    for group in (groups["forward"], groups["reverse"], groups["lateral"]):
        # Durations use only paired physical windows or paired recoveries.
        need(
            group["all"]["paired"]["settle_ms"]["n"]
            <= group["all"]["paired"]["peak_mm"]["n"],
            "Timing population",
        )
    return groups


def study(folder, *, replay=True, sweep_folder=None):
    if replay:
        simulate(folder)
    episodes = []
    rows = fixtures()
    for name, b, r, record, extra in rows:
        sample = dict(
            cohort=name,
            actor=r["actor"],
            case=r["case"],
            development=name == "historical"
            and r["actor"] == "relay_s1"
            and r["case"].startswith("h6_"),
        )
        sample["quiet"] = dict(
            guard=record["quiet"]["guard"], tempo=measure(folder, r, "tempo", b, 0)
        )
        sample["forward"] = dict(
            guard=record["pulse"]["guard"], tempo=measure(folder, r, "tempo", b, 60)
        )
        if extra:
            replayed = measure(folder, r, "guard", b, 60)
            ref = sample["forward"]["guard"]
            need(
                all(
                    k in replayed and replayed[k] == v
                    for k, v in ref.items()
                    if k not in ("meter_sha256", "audit_sha256")
                ),
                "Changed Landing reference",
            )
            sample["forward"]["guard"] = replayed
            for m in ("local", "silent"):
                sample["forward"][m] = measure(folder, r, m, b, 60)
            sample["reverse"] = dict(
                guard=extra["reverse"]["90"]["guard"],
                tempo=measure(folder, r, "tempo", b, -90),
            )
            sample["lateral"] = {
                m: measure(folder, r, m, b, 75) for m in ("guard", "tempo")
            }
        for load in ("forward", "reverse", "lateral"):
            if load not in sample:
                continue
            for m, t in sample[load].items():
                need(
                    t["prefix_sha256"]["10000"]
                    == sample["quiet"]["guard"]["prefix_sha256"]["10000"],
                    "Different handoff prefix",
                )
                if m in ("guard", "tempo"):
                    ref = sample["quiet"][m]
                    need(
                        t["prefix_sha256"]["12000"] == ref["prefix_sha256"]["12000"]
                        and t["fade"] == ref["fade"]
                        and t["pre_impulse"] == ref["pre_impulse"],
                        "Pulse changed pre-impact motion",
                    )
        episodes.append(sample)
    faults = {}
    for args in tasks(rows):
        if len(args) == 4:
            continue
        r, m, b, f, fault, stamp = args
        t = measure(folder, *args)
        ref = next(
            e["forward"]["tempo"]
            for e in episodes
            if e["cohort"] == "historical"
            and e["actor"] == r["actor"]
            and e["case"] == r["case"]
        )
        need(
            t["prefix_sha256"][str(stamp)] == ref["prefix_sha256"][str(stamp)],
            "Fault preceded injection",
        )
        faults[str(stamp) + "_" + fault] = t
    need(len(tasks(rows)) == 116 and len(faults) == 12, "Branch total")
    return add_sweep(
        dict(episodes=episodes, negative=faults, summary=aggregate(episodes)),
        sweep_folder or folder,
        rows,
    )


def report(data):
    sources = [
        Path("tools/tempo_hold.py"),
        HERE / "catch.hpp",
        Path("tools/landing_hold.py"),
        Path("tools/landing_recover.py"),
        old.HERE / "seat.hpp",
        Path("tools/anchor_hold.py"),
        Path("tools/tide_hold.py"),
        Path("tools/arc_recovery/local.hpp"),
        Path("tools/cadence_rt/CMakeLists.txt"),
        Path("cpp_deploy/src/mujoco_backend.cpp"),
        Path("cpp_deploy/src/main_cpp_sim.cpp"),
    ]
    return dict(
        source_sha256={p.as_posix(): sha(p) for p in sources},
        landing_sha256=PRIOR,
        recovery_sha256=SCAN,
        controller_sha256=hashlib.sha256(local_override().encode()).hexdigest(),
        protocol=dict(
            new_branches=137,
            reserve_branches=5,
            reserve_scope="Post-hoc diagnostics only, 27% cap on three measured transients and both original stair loads. These are not independent validation.",
            main_branches=116,
            stair_branches=16,
            stair_probe="Eight unseen axial pulses on the same calibration state. The axis and signed magnitude change while all feedback parameters and all pre-impact poses remain fixed.",
            armed_states=28,
            stress_states=8,
            antecedent_ms=10000,
            handoff_ms=1000,
            pulse_window_ms=[12000, 12100],
            active_until_ms=15000,
            observation_until_ms=16000,
            wrench_n={
                "quiet": [0, 0],
                "forward": [36, -48],
                "reverse": [-54, 72],
                "lateral": [0, 75],
            },
            gain_range=[0.55, 1.0],
            effort_limits=dict(fraction=0.285, nm=19),
            audit_limits=dict(fraction=0.30, nm=20),
            selection="28 Landing successes at 10 s. The original s1 stairs were used to develop hip feedback. The eight-state stress cohort follows the prior reverse-scan selection. The +Y impulse is new. Other trials reuse models, terrain and loading families.",
            references="Guard reuses frozen Landing on quiet/forward 28 and reverse 8. Repeated Guard forward 8 validate all physical trajectories and add per-motor ratio. Lateral 8 have new paired Guard/Tempo runs. Local removes redistribution, silent removes hip/knee correction. All new active samples measure post-step peak torque and fraction of per-joint limit from 10 s to withdrawal.",
            feedback="Rate-limited restoration of local joint gains from filtered stance error and kinematic velocity. Same static capture gate and permission checks. A clamped opposite-ankle adjustment uses each original residual once. Live power still required.",
            outcome="Landing physical survival and 100 ms double-support test through 15 s. Landing response window 12-14 s, recovery measured from pulse release. First and final boost times measured from pulse onset. Reported steady torque squared and mechanical power use 14-15 s survivors. Final damping uses original stop without these support limits. No hardware claim.",
        ),
        **data,
    )


def save(data, out):
    out.parent.mkdir(exist_ok=True, parents=True)
    out.write_bytes((json.dumps(data, indent=2, allow_nan=False) + "\n").encode())
    print(sha(out))
    for name in ("quiet", "forward", "reverse", "lateral"):
        for mode in ("guard", "tempo"):
            r = data["summary"][name]["all"][mode]
            print(
                name,
                mode,
                r["survived"],
                r["recovered"],
                r["peak_mm"],
                r["settle_ms"],
                r.get("shaft_over_either_ticks"),
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="tempo-rise-") as tmp:
        save(report(study(Path(tmp))), args.out)
