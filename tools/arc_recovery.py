"""Arc: locally authorized stabilization after an independent remote-age timeout, in SIL."""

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

from tools import foresight_watch as parent
from tools.foresight_watch import ROOT, RECORD, patch, sha, need

HERE = Path("tools/arc_recovery")
OUT = Path("review/g1-arc/recovery.json")
BLIND = Path("runs/g1_1213/models/blind.onnx")
BLIND_SHA = "1b714e11efe9ce3bf1771bc5f59531aea7aa6708d43a49f33575c95403ad60cc"
WATCH_SHA = "53aca9923037871e685b01e4e690299f148ddd9090511c6c96a949d4d35abb9e"
MODES = ("damp", "pose", "blind", "blind3", "blind5")
WINDOWS = (400, 800, 1200, 1600, 2000, 2500, 3000, 3500, 4000, 5000)
FAULTS = ("deny", "nan", "stale", "estop", "revoke", "imu", "bus_stop")
TRIP = 815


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
        "CommandTransport transport(opt.link, idle);\n  arc_recovery::Controller fixture(cfg);",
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


def branch(exe, folder, r, mode, fault="normal"):
    work = folder / (r["actor"] + "_" + r["case"] + "_" + mode + fault)
    work.mkdir()
    out = work / "branch.csv"
    pose = work / "branch.pose"
    args = [
        exe,
        ROOT / (r["course"] + ".mjb"),
        Path("runs/g1_relay/models") / r["actor"] / "perceptive.onnx",
        "runs/g1_relay/eval/relay_s1/meta.txt",
        "7",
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
        env={
            **os.environ,
            "ARC_MODE": mode,
            "ARC_FAULT": fault,
            "ARC_NET": str(BLIND),
            "ARC_AUDIT": str(work / "audit.csv"),
        },
        capture_output=True,
        text=True,
        timeout=90,
    )
    need(proc.returncode == 0, proc.stderr)
    with out.open() as file:
        rows = list(csv.DictReader(file))
    raw = pose.read_bytes()
    with (work / "audit.csv").open() as f:
        audit = list(csv.DictReader(f))
    need(
        len(rows) == TRIP + WINDOWS[-1] // 2
        and len(raw) == (len(rows) + 1) * RECORD
        and len(audit) == len(rows) - 800,
        "Wrong horizon",
    )
    need(
        all(
            int(u["tick"]) == i
            and int(u["expired"]) == (i >= TRIP)
            and not (int(u["local"]) and int(u["damp"]))
            and int(u["damp"]) == int(rows[i]["stop"])
            for i, u in enumerate(audit, 800)
        ),
        "Guard mismatch",
    )
    local = audit[TRIP - 800 :]
    need(
        all(int(u["damp"]) + int(u["local"]) == 1 for u in local),
        "Uncontrolled command",
    )
    need(all(int(r["packet_seq"]) == 0 for r in rows[TRIP:]), "Remote rearm")
    need(all(int(r["survived"]) for r in rows[:TRIP]), "Failure before handover")
    servo = json.loads((work / "servo.json").read_bytes())
    need(
        servo["bypass"] == sum(int(x["damp"]) for x in audit) * 29,
        "Unexpected actuator bypass",
    )
    stats = measure(rows, local, mode)
    if mode == "damp" or fault == "deny":
        need(not stats["active_ms"], "Control without authorization")
    elif fault != "normal":
        need(
            stats["active_ms"] == 100
            and stats["reason"]
            == {
                "estop": "external_estop",
                "revoke": "revoked",
                "nan": "sensor",
                "stale": "sensor",
                "imu": "sensor",
                "bus_stop": "upstream_estop",
            }[fault],
            "Fault ignored",
        )
    drive = json.loads((work / "drive.json").read_bytes())
    need(
        not drive["invalid_inputs"] and drive["peak_output_ratio"] <= 1.000001,
        "Invalid drive torque",
    )
    return dict(
        **stats,
        pre_sha256=hashlib.sha256(raw[: (TRIP + 1) * RECORD]).hexdigest(),
        first_1700_sha256=hashlib.sha256(raw[: (TRIP + 851) * RECORD]).hexdigest(),
        first_3000_sha256=hashlib.sha256(raw[: (TRIP + 1501) * RECORD]).hexdigest(),
        first_800_sha256=hashlib.sha256(raw[: (TRIP + 401) * RECORD]).hexdigest(),
        pose_sha256=sha(pose),
        csv_sha256=sha(out),
        audit_sha256=sha(work / "audit.csv"),
        first_100_sha256=hashlib.sha256(raw[: (TRIP + 51) * RECORD]).hexdigest(),
        peak_output_ratio_full=drive["peak_output_ratio"],
    )


def measure(rows, local, mode):
    post = rows[TRIP:]
    count = sum(int(r["local"]) for r in local)
    need(
        all(
            int(u["local"]) == (i < count)
            and 0 <= int(u["age_us"]) < 20000
            and 0 <= float(u["max_ratio"]) <= 0.800001
            and 0 <= int(u["projected"]) <= 29
            for i, u in enumerate(local)
        ),
        "Invalid local action",
    )
    need(
        count <= {"blind3": 1500, "blind5": 2500}.get(mode, 850)
        and len(local) == len(post) == WINDOWS[-1] // 2,
        "Recovery deadline",
    )
    failure = next(
        (i * 2 for i, u in enumerate(post, 1) if not int(u["survived"])), None
    )
    windows = {}
    for t in WINDOWS:
        seg = post[: t // 2]
        peak = max(float(u["pelvis_tilt_deg"]) for u in seg)
        minimum = min(float(u["h_rel"]) for u in seg)
        stable = all(
            float(u["pelvis_tilt_deg"]) <= 18
            and float(u["h_rel"]) >= 0.50
            and abs(float(u["vx_heading"])) <= 0.30
            and (int(u["left_support"]) or int(u["right_support"]))
            for u in seg[-50:]
        )
        alive = failure is None or failure > t
        windows[str(t)] = dict(
            survived=alive,
            settled=alive and stable,
            peak_tilt_deg=peak,
            min_height_m=minimum,
            torso_tilt_deg=float(seg[-1]["torso_tilt_deg"]),
            end_pelvis_tilt_deg=float(seg[-1]["pelvis_tilt_deg"]),
            vx_m_s=float(seg[-1]["vx_heading"]),
            saturated=sum(int(v["saturated"]) for v in seg),
            peak_demand=max(float(v["peak_ratio"]) for v in seg),
            wall_ms=2 * sum(int(v["left_wall"]) or int(v["right_wall"]) for v in seg),
        )
    return dict(
        active_ms=2 * count,
        reason=local[-1]["reason"] if count < len(local) else "observation_end",
        first_failure_ms=failure,
        projected_joint_ticks=sum(int(u["projected"]) for u in local),
        peak_local_ratio=max(float(u["max_ratio"]) for u in local),
        age_us=max(int(u["age_us"]) for u in local),
        active_saturated=sum(int(v["saturated"]) for v in post[:count]),
        windows=windows,
    )


def summarize(rows):
    totals = {}
    for t in WINDOWS:
        cells = [r["windows"][str(t)] for r in rows]
        totals[str(t)] = dict(
            n=len(cells),
            failed=sum(not c["survived"] for c in cells),
            settled=sum(c["settled"] for c in cells),
            median_peak_tilt_deg=statistics.median(c["peak_tilt_deg"] for c in cells),
            median_min_height_m=statistics.median(c["min_height_m"] for c in cells),
            saturated_joint_ticks=sum(c["saturated"] for c in cells),
            peak_demand=max(c["peak_demand"] for c in cells),
        )
    return dict(
        windows=totals,
        active_saturated=sum(r["active_saturated"] for r in rows),
        peak_local_ratio=max(r["peak_local_ratio"] for r in rows),
        projection_count=sum(r["projected_joint_ticks"] for r in rows),
        peak_age_us=max(r["age_us"] for r in rows),
        stop_reasons={
            k: sum(r["reason"] == k for r in rows)
            for k in sorted(set(r["reason"] for r in rows))
        },
    )


def study(folder):
    need(
        sha(parent.OUT) == WATCH_SHA and sha(BLIND) == BLIND_SHA,
        "Unexpected archived inputs",
    )
    previous = json.loads(parent.OUT.read_bytes())
    need(
        sha(Path("runs/g1_relay/eval/relay_s1/meta.txt"))
        == previous["physical"]["control_meta_sha256"],
        "Metadata mismatch",
    )
    lookup = {
        (r["actor"], r["case"]): r["drive"] for r in previous["physical"]["episodes"]
    }
    need(
        sha(ROOT / "matrix.json") == parent.MATRIX
        and sha(ROOT / "summary.json") == parent.SUMMARY,
        "Stale physics data",
    )
    matrix = json.loads((ROOT / "matrix.json").read_bytes())
    rows = parent.select(json.loads((ROOT / "summary.json").read_bytes())["episodes"])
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

    def pair(r):
        campaigns = {m: branch(exe, folder, r, m) for m in MODES}
        ref = lookup[r["actor"], r["case"]]
        need(
            all(
                c["pre_sha256"] == ref["shared_prefix_sha256"]
                for c in campaigns.values()
            ),
            "Early handover divergence",
        )
        need(
            campaigns["damp"]["first_800_sha256"] == ref["pose_sha256"],
            "Changed baseline",
        )
        need(
            len(
                {
                    campaigns[x]["first_1700_sha256"]
                    for x in ("blind", "blind3", "blind5")
                }
            )
            == 1
            and campaigns["blind3"]["first_3000_sha256"]
            == campaigns["blind5"]["first_3000_sha256"],
            "Control changed before the two local deadlines",
        )
        return dict(actor=r["actor"], case=r["case"], group=r["group"], **campaigns)

    with ThreadPoolExecutor(4) as pool:
        trials = list(pool.map(pair, rows))
        flat = next(
            r for r in rows if r["actor"] == "relay_s1" and r["scene"] == "flat"
        )
        faults = dict(
            zip(
                FAULTS,
                pool.map(lambda x: branch(exe, folder, flat, "blind", x), FAULTS),
                strict=True,
            )
        )
    control = next(
        r for r in trials if r["case"] == flat["case"] and r["actor"] == flat["actor"]
    )
    need(
        faults["deny"]["pose_sha256"] == control["damp"]["pose_sha256"],
        "Unauthorized action",
    )
    for f in FAULTS[1:]:
        need(
            faults[f]["first_100_sha256"] == control["blind"]["first_100_sha256"],
            "Fault changed earlier samples",
        )
    return dict(
        episodes=trials,
        negative=faults,
        modes={m: summarize([r[m] for r in trials]) for m in MODES},
    )


def build(out):
    with tempfile.TemporaryDirectory(prefix="arc-recovery-") as tmp:
        s = study(Path(tmp))
    s.update(
        source_sha256={
            k.as_posix(): sha(k)
            for k in (
                Path("tools/arc_recovery.py"),
                HERE / "local.hpp",
                Path("tools/foresight_watch.py"),
                Path("tools/foresight_watch/drive.hpp"),
                Path("tools/cadence_watch/watch.hpp"),
            )
        },
        watch_sha256=WATCH_SHA,
        blind_sha256=BLIND_SHA,
        summary_sha256=parent.SUMMARY,
        matrix_sha256=parent.MATRIX,
        protocol=dict(
            blackout_ms=[1600, 1654],
            remote_trip_ms=1630,
            local_deadline_ms=dict(
                damp=0, pose=1700, blind=1700, blind3=3000, blind5=5000
            ),
            censoring="Success at the 5 s limit in blind5 is right-censored, with no post-withdrawal observation. The same applies to blind3 at the 3 s edge before switching to damping. Neither endpoint proves durable balance.",
            observation_ms=WINDOWS[-1],
            scope="Preauthorized local recovery on a remote-age trip. Explicit emergency stops, local freshness faults or authorization revocation always latch damping. Local source capture uses fresh drive-side q, dq and IMU and no remote observations or actions. Zero velocity, pelvis height 0.73 m with the frozen proprioception-only blind.onnx actor. Synchronous 50 Hz simulation, 500 Hz local state freshness checks. No hardware latency proof.",
            settled="No survival failure, last 100 ms continuously supported, pelvis tilt <=18 degrees, relative pelvis height >=0.50 m, |heading velocity|<=0.30 m/s. No move-back or full gait criterion.",
            torque="Both active modes scale PD gains to keep locally estimated torque at or below 80% per joint. The plant still enforces original limits. Nominal demand saturation counts include the damping interval and any period following the first failure.",
        ),
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes((json.dumps(s, indent=2, allow_nan=False) + "\n").encode())
    for name, m in s["modes"].items():
        print(
            name,
            [
                (
                    t,
                    row["failed"],
                    row["settled"],
                    round(row["median_peak_tilt_deg"], 2),
                    row["saturated_joint_ticks"],
                )
                for t, row in m["windows"].items()
            ],
            m["stop_reasons"],
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=OUT)
    build(p.parse_args().out)
