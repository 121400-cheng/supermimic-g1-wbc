"""Accord. Preauthorised local support after Pact, then unconditional damping."""

from __future__ import annotations
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import os
import json
from pathlib import Path
import subprocess
import tempfile
import numpy as np

from tools import pact_hold as previous
from tools.pact_hold import prior as base, anchor, tide, patch, need, sha
from tools.strata_hold import path

HERE = Path("tools/accord_hold")
OUT = Path("review/g1-accord/hold.json")
PRIOR = "cd11774b907857a6ebc04a2d6b311dfe4f78155a2a6f6f7bc41b9813b53cf164"


def local_override():
    src = previous.local_override()
    src = patch(
        src, '#include "pact_hold/balance.hpp"', '#include "accord_hold/shift.hpp"'
    )
    src = patch(src, "pact::Balance seat_{};", "accord::Shift seat_{};")
    src = patch(
        src,
        "extension,min_knee,ankle_ratio",
        "extension,min_knee,ankle_ratio,sure,ramp,x_bias,y_bias,x_load,y_load",
    )
    return patch(
        src,
        "<<ankle_max<<",
        "<<ankle_max<<','<<seat_.sure<<','<<seat_.ramp<<','<<seat_.x<<','<<seat_.y<<','<<seat_.load_x<<','<<seat_.load_y<<",
    )


def compile_bench(folder):
    exe = base.compile_bench(folder)
    header = folder / "fixture" / "local.hpp"
    need(header.read_text() == base.local_override(), "Changed fixture")
    header.write_text(local_override())
    main = folder / "fixture" / "fixture_main.cpp"
    source = patch(
        main.read_text(), "k-zero>=9000 && k-zero<9050", "k-zero>=11500 && k-zero<11550"
    )
    main.write_text(
        patch(source, "peak_j,ratio_j,fx,fy", "peak_j,ratio_j,com_x,com_y,com_z,fx,fy")
    )
    cmake = header.parent / "CMakeLists.txt"
    cmake.write_text(
        patch(
            cmake.read_text(),
            "<<jpeak<<','<<jratio;",
            """<<jpeak<<','<<jratio;
    const double *com = d_->subtree_com+3*pelvis_id_;
    out<<','<<com[0]<<','<<com[1]<<','<<com[2];""",
        )
    )
    subprocess.run(
        [
            "cmake",
            "--build",
            folder / "native",
            "--target",
            "g1_cadence_sim",
            "-j",
            "3",
        ],
        check=True,
        timeout=150,
    )
    return exe


def run(exe, folder, r, arm, blackout, force, second=0, fault="normal", inject=16500):
    work = path(folder, r, arm, blackout, force, second, fault, inject)
    work.mkdir()

    out = work / "branch.csv"
    pose = work / "branch.pose"
    args = [
        exe,
        base.old.ROOT / (r["course"] + ".mjb"),
        Path("runs/g1_relay/models") / r["actor"] / "perceptive.onnx",
        "runs/g1_relay/eval/relay_s1/meta.txt",
        "31",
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
            "REACH_END": str(21000 if arm == "damp" else 25000),
            "TIDE_ARM": "coast",
            "ANCHOR_EXTENSION": "0.62",
            "LANDING_ARM": "tempo",
            "STRATA_ARM": "pact",
            "ACCORD_ARM": arm,
            "STRATA_SECOND": str(second),
            "LANDING_FORCE": str(force),
            "LANDING_SCALE": str(base.prior.GAIN),
            "ANCHOR_INJECT": str(inject),
            "ANCHOR_END": "damp",
            "ANCHOR_METER": str(work / "meter.csv"),
            "SPAN_BLACKOUT": str(blackout),
            "SPAN_FAULT": fault,
            "SPAN_NET": str(base.old.BLIND),
            "SPAN_AUDIT": str(work / "audit.csv"),
        },
        capture_output=True,
        text=True,
        timeout=90,
    )
    need(proc.returncode == 0, proc.stderr)
    return work


MODES = ("pact", "accord")
LOADS = {"quiet": 0, "pulse": 75}


def fixtures():
    need(sha(previous.OUT) == PRIOR, "Pact changed")
    doc = json.loads(previous.OUT.read_bytes())
    for name, h in doc["source_sha256"].items():
        need(sha(Path(name)) == h, name)
    matched = {base.prior.key(x): x for x in doc["episodes"] if "up" in x}
    panel = []
    for n, b, r, x in previous.fixtures():
        key = base.prior.key(x)
        if key in matched:
            panel.append((n, b, r, matched.pop(key)))
    need(len(panel) == 8 and not matched, "Different sample")
    return panel


def jobs(rows):
    tasks = []
    for _, b, r, ref in rows:
        tasks.extend((r, m, b, 60, z) for z in LOADS.values() for m in MODES)
        if ref["development"]:
            tasks.append((r, "damp", b, 60, 0))
    b, r = next(
        (b, r)
        for _, b, r, _ in rows
        if b == 1600 and r["actor"] == "relay_s1" and r["case"].startswith("h6_")
    )
    tasks.extend(
        (r, "accord", b, 60, 75, f, t)
        for f in base.old.NEGATIVE
        for t in (21500, 23050)
    )
    need(len(tasks) == 46, "Unexpected count")
    return tasks


def simulate(folder):
    exe = compile_bench(folder)
    tasks = jobs(fixtures())
    with ThreadPoolExecutor(3) as pool:
        for i, p in enumerate(pool.map(lambda args: run(exe, folder, *args), tasks), 1):
            if i % 6 == 0 or i == len(tasks):
                print(i, p.name, flush=True)


def check_load(e, pulse):
    t = np.arange(len(e))
    f = 60 * ((t >= 6000) & (t < 6050))
    z = pulse * ((t >= 11500) & (t < 11550))
    need(
        pulse in (0, 75)
        and np.array_equal(e["fx"], 0.6 * f + 0.6 * z)
        and np.array_equal(e["fy"], -0.8 * f + 0.8 * z),
        "Pulse mismatch",
    )


def authority(a, p, mode, fault, inject):
    stop = 10500 if mode == "damp" else 12500
    t = np.arange(len(a))
    active = int(np.sum(a["phase"] != b"damp"))
    why = a["reason"][-1].decode()
    need(
        10500 <= active <= stop
        and np.array_equal(a["phase"] == b"damp", t >= active)
        and np.all(a["phase"][5000:active] == b"hold")
        and np.array_equal(p["stop"], t >= active)
        and np.all(a["reason"][:active] == b"none")
        and np.all(a["reason"][active:] == why.encode())
        and np.all(a["network_calls"][5000:] == 165)
        and np.all(a["ankle_ratio"][7500:active] <= 0.260002)
        and np.all(a["max_ratio"][5000:active] <= 0.285002)
        and np.all(a["abs_nm"][active:] == 0)
        and np.all(a["ankle_ratio"][active:] == 0)
        and np.all(a["age_us"][5000:] == 0)
        and np.all(a["knee_kp"][active:] == 0)
        and np.all(p["packet_seq"] == 0),
        "Authority or request violation",
    )
    if fault == "normal":
        need(
            why in ("deadline", "tilt", "sensor", "upstream_estop")
            and (why == "deadline") == (active == stop),
            "Unexpected exit",
        )
    else:
        need(active * 2 == inject and why == tide.NEGATIVE[fault], "Missed emergency")
    base.prior.check_adaptation(a, "tempo", active)
    delta = np.diff(a["ramp"], prepend=0)
    change = delta > 0
    need(
        np.all((delta == 0) | (delta == 1))
        and np.all(a["ramp"] <= 500)
        and np.all(delta[(t < 10500) | (t >= active)] == 0)
        and np.all(a["sure"][change] == 100)
        and np.all(np.roll(a["boost"], 1)[change] <= 1e-5)
        and np.all((a["weight"][change] >= 0.25) & (a["weight"][change] <= 0.75))
        and np.all(a["confidence"][change] >= 0.98)
        and (mode == "accord" or not change.any()),
        "Unqualified transfer",
    )
    start = int(np.argmax(change)) if change.any() else None
    u = a["ramp"] / 500
    w = u**3 * (10 + u * (-15 + 6 * u))
    for axis, gain, cap in (("x", 0.2, 0.85), ("y", 0.08, 0.25)):
        target = (
            0
            if start is None
            else np.clip(gain * a[axis + "_load"][start - 1], -cap, cap)
        )
        need(
            np.allclose(a[axis + "_bias"], w * target, rtol=0, atol=4e-6),
            "Feedback does not match prior effort",
        )
    return active, why, start


def support(a, p, start, end):
    left = p["left_support_fz"][start:end]
    right = p["right_support_fz"][start:end]
    both = (left >= 40) & (right >= 40)
    good = a["sure"][start:end] == 100
    moving = np.diff(a["ramp"], prepend=0)[start:end] > 0
    return dict(
        ticks=len(left),
        both=int(both.sum()),
        qualified=int(good.sum()),
        qualified_both=int(np.sum(good & both)),
        qualified_not_both=int(np.sum(good & ~both)),
        motion_ticks=int(moving.sum()),
        motion_not_both=int(np.sum(moving & ~both)),
    )


def footprint(p, e):
    def point(k):
        sl = slice(k - 100, k)
        left = p["left_support_fz"][sl].sum()
        right = p["right_support_fz"][sl].sum()
        return np.array([np.mean(e["com_" + x][sl]) for x in ("x", "y", "z")]), float(
            left / (left + right)
        ) if left + right > 0 else None

    ref, left = point(10500)

    def displacement(k):
        com, w = point(k)
        d = (com - ref) * 1000
        return dict(
            x_mm=round(float(d[0]), 4),
            y_mm=round(float(d[1]), 4),
            z_mm=round(float(d[2]), 4),
            horizontal_mm=round(float(np.linalg.norm(d[:2])), 4),
            left=round(w, 6) if w is not None else None,
        )

    return dict(
        left=round(left, 6) if left is not None else None,
        before_pulse=displacement(11500),
        end=displacement(12500),
    )


def measure(folder, r, mode, b, force, pulse=0, fault="normal", inject=16500):
    work = path(folder, r, mode, b, force, pulse, fault, inject)
    trip = (b + 30) // 2
    end = 10500 if mode == "damp" else 12500
    n = end + 1000
    data = tide.read_table(work / "audit.csv")
    meter = tide.read_table(work / "meter.csv")
    rows = tide.read_table(
        work / "branch.csv",
        tide.PLANT
        + (
            "left_support_fz",
            "right_support_fz",
            "fail_height",
            "fail_tilt",
            "fail_drop",
        ),
    )
    pose = (work / "branch.pose").read_bytes()
    need(
        force == 60
        and len(rows) == len(meter) == trip + n
        and len(data) == n + 15
        and len(pose) == base.RECORD * (len(rows) + 1)
        and np.array_equal(data["tick"], np.arange(b // 2, len(rows)))
        and np.array_equal(meter["tick"], np.arange(len(rows)))
        and np.all(meter["free"] == 0)
        and np.all(rows["survived"][: trip + 10500] == 1)
        and np.array_equal(data["armed"], data["tick"] >= trip - 10)
        and np.array_equal(data["expired"], data["tick"] >= trip),
        "Clock or arming",
    )
    need(
        np.allclose(
            rows["power_W"],
            meter["positive"] + meter["negative"],
            rtol=1e-9,
            atol=1e-10,
        ),
        "Work mismatch",
    )
    a = data[15:]
    p = rows[trip:]
    e = meter[trip:]
    check_load(e, pulse)
    active, why, start = authority(a, p, mode, fault, inject)
    servo = json.loads((work / "servo.json").read_bytes())
    drive = json.loads((work / "drive.json").read_bytes())
    need(
        servo["bypass"] == 29 * (n - active)
        and not drive["invalid_inputs"]
        and drive["peak_output_ratio"] <= 1.000001,
        "Drive boundary",
    )
    first = anchor.first_ms(p["survived"] == 0)
    live = active == end and (first is None or first > 2 * end)
    stable = (
        (p["left_support"] > 0)
        & (p["right_support"] > 0)
        & (p["h_rel"] >= 0.5)
        & (p["pelvis_tilt_deg"] <= 18)
        & (np.abs(p["vx_heading"]) <= 0.30)
    )
    full = live and mode != "damp"

    def prefix(t):
        return hashlib.sha256(pose[: (trip + t // 2 + 1) * base.RECORD]).hexdigest()

    return dict(
        active_ms=2 * active,
        reason=why,
        live=live,
        settled=live and bool(np.all(stable[end - 50 : end])),
        sustained=live and bool(np.all(stable[end - 500 : end])),
        first_failure_ms=first,
        first_causes=[
            k
            for k in ("fail_height", "fail_tilt", "fail_drop")
            if first and p[k][first // 2 - 1]
        ],
        loss_after_stop_ms=first - active * 2 if first and first > 2 * active else None,
        post_censored=first is None,
        observation_ms=2 * (n - active),
        withdrawal=previous.withdrawal(p, active),
        post_meter=base.load_meter(e, active, n),
        prefix_meter=base.load_meter(e, 7500, 10500),
        meter=base.load_meter(e, 10500, active),
        max_ankle_ratio=float(np.max(a["ankle_ratio"][10500:active], initial=0)),
        max_request_ratio=float(np.max(a["max_ratio"][10500:active], initial=0)),
        first_shift_ms=start * 2 if start is not None else None,
        complete_shift_ms=anchor.first_ms(a["ramp"] >= 500),
        x_nm=float(a["x_bias"][-1]),
        y_nm=float(a["y_bias"][-1]),
        support=support(a, p, 10500, active),
        motion=footprint(p, e) if full else None,
        preliminary=anchor.power(e[10500:11500]) if active >= 11500 else None,
        powered=anchor.power(e[10500:12500]) if full else None,
        steady=anchor.power(e[12000:12500]) if full else None,
        response=tide.response(p, 23000, active, first) if pulse else None,
        prefix_sha256={
            str(t): prefix(t) for t in (21000, 21500, 23000, 23050, 25000) if t <= 2 * n
        },
        pose_sha256=hashlib.sha256(pose).hexdigest(),
        audit_sha256=sha(work / "audit.csv"),
        csv_sha256=sha(work / "branch.csv"),
        meter_sha256=sha(work / "meter.csv"),
    )


def scores(rows):
    live = [t for t in rows if t["live"]]
    response = [t["response"] for t in live if t["response"]]
    dist = anchor.distribution
    support = {k: sum(t["support"][k] for t in rows) for k in rows[0]["support"]}
    return dict(
        n=len(rows),
        survived=len(live),
        stable=sum(t["settled"] for t in rows),
        sustained=sum(t["sustained"] for t in rows),
        recovered=sum(t.get("settle_ms") is not None for t in response),
        settle_ms=dist(t.get("settle_ms") for t in response),
        peak_mm=dist(t.get("peak_mm") for t in response),
        complete_shift=sum(t["complete_shift_ms"] is not None for t in rows),
        x_bias_nm=dist(t["x_nm"] for t in rows),
        y_bias_nm=dist(t["y_nm"] for t in rows),
        support=support,
        shift_mm=dist(t["motion"]["before_pulse"]["horizontal_mm"] for t in live),
        end_mm=dist(t["motion"]["end"]["horizontal_mm"] for t in live),
        work_j=dist(t["powered"]["work_abs_j"] for t in live),
        effort_nm2_s=dist(t["powered"]["integral_nm2_s"] for t in live),
        steady_nm2=dist(t["steady"]["mean_nm2"] for t in live),
        steady_w=dist(t["steady"]["mean_abs_w"] for t in live),
        ticks=sum(t["meter"]["ticks"] for t in rows),
        peak_ratio=max(t["meter"]["peak_ratio"] for t in rows),
        peak_nm=max(t["meter"]["peak_nm"] for t in rows),
        over_ticks=sum(t["meter"]["over_ticks"] for t in rows),
        post_over_trials=sum(t["post_meter"]["over_ticks"] > 0 for t in rows),
        lost_by_1s=sum(
            t["loss_after_stop_ms"] is not None and t["loss_after_stop_ms"] <= 1000
            for t in live
        ),
        censored=sum(t["post_censored"] for t in live),
        loss_ms=dist(t["loss_after_stop_ms"] for t in live),
        height50_ms=dist(t["withdrawal"]["first_height_loss_50mm"] for t in live),
        tilt20_ms=dist(t["withdrawal"]["first_tilt_20deg"] for t in live),
        first_height=sum(t["first_causes"] == ["fail_height"] for t in live),
    )


def paired(entries):
    def delta(*keys):
        def get(t):
            for key in keys:
                if not t:
                    return None
                t = t.get(key)
            return t

        x = [(get(t["pact"]), get(t["accord"])) for t in entries]
        y = [(a, b) for a, b in x if a is not None and b is not None]
        return dict(
            n=len(y),
            lower=sum(b < a for a, b in y),
            higher=sum(b > a for a, b in y),
            delta=anchor.distribution(round(b - a, 6) for a, b in y),
            percent=anchor.distribution(round(100 * (b / a - 1), 5) for a, b in y if a),
        )

    pairs = [(e["pact"]["powered"], e["accord"]["powered"]) for e in entries]
    return dict(
        both_lower=sum(
            bool(a and b)
            and b["work_abs_j"] < a["work_abs_j"]
            and b["integral_nm2_s"] < a["integral_nm2_s"]
            for a, b in pairs
        ),
        work_j=delta("powered", "work_abs_j"),
        effort_nm2_s=delta("powered", "integral_nm2_s"),
        steady_nm2=delta("steady", "mean_nm2"),
        steady_w=delta("steady", "mean_abs_w"),
        settle_ms=delta("response", "settle_ms"),
        peak_mm=delta("response", "peak_mm"),
        shift_mm=delta("motion", "before_pulse", "horizontal_mm"),
        end_mm=delta("motion", "end", "horizontal_mm"),
        loss_ms=delta("loss_after_stop_ms"),
    )


def aggregate(rows):
    need(
        len(rows) == len({base.prior.key(r) for r in rows}) == 8
        and sum(r["development"] for r in rows) == 2,
        "Missing exposure",
    )

    def profile(items):
        return dict(
            pact=scores([r["pact"] for r in items]),
            accord=scores([r["accord"] for r in items]),
            paired=paired(items),
        )

    summary = {
        k: dict(
            all=profile([r[k] for r in rows]),
            remaining=profile([r[k] for r in rows if not r["development"]]),
        )
        for k in LOADS
    }
    summary["stop_at_21s"] = dict(
        loss_ms=anchor.distribution(r["damp"]["loss_after_stop_ms"] for r in rows),
        first_height=sum(r["damp"]["first_causes"] == ["fail_height"] for r in rows),
    )
    return summary


def prefix(x, y, ms=21000):
    need(
        x["prefix_sha256"][str(ms)] == y["prefix_sha256"][str(ms)], "Mismatched prefix"
    )


def study(folder, replay=True):
    if replay:
        simulate(folder)
    panel = fixtures()
    rows = []
    for n, b, r, source in panel:
        ref = source["forward"]["pact"]
        row = dict(
            cohort=n,
            actor=r["actor"],
            case=r["case"],
            development=source["development"],
            damp=ref,
        )
        if source["development"]:
            trial = measure(folder, r, "damp", b, 60, 0)
            need(
                all(
                    trial[k] == ref[k]
                    for k in (
                        "pose_sha256",
                        "csv_sha256",
                        "loss_after_stop_ms",
                        "withdrawal",
                    )
                ),
                "Pact forced-stop drift",
            )
            row["stop_replay"] = trial
        for key, pulse in LOADS.items():
            row[key] = {}
            for m in MODES:
                x = measure(folder, r, m, b, 60, pulse)
                prefix(x, ref)
                need(
                    x["prefix_meter"] == ref["meter"],
                    "Different shaft traces before 21 s",
                )
                if pulse:
                    base_row = row["quiet"][m]
                    prefix(x, base_row, 23000)
                    need(
                        x["preliminary"] == base_row["preliminary"],
                        "Impulse changed earlier work",
                    )
                row[key][m] = x
        rows.append(row)
    faults = {}
    for args in jobs(panel):
        if len(args) != 7:
            continue
        t = measure(folder, *args)
        fault, ms = args[-2:]
        control = next(
            r["pulse"]["accord"]
            for r in rows
            if r["case"].startswith("h6_")
            and r["cohort"] == "historical"
            and r["actor"] == "relay_s1"
        )
        prefix(t, control, ms)
        faults[f"{fault}_{ms}"] = t
    need(len(faults) == 12, "Incomplete injections")
    return dict(episodes=rows, negative=faults, summary=aggregate(rows))


def report(data):
    files = json.loads(previous.OUT.read_bytes())["source_sha256"].copy()
    for p in (
        HERE / "shift.hpp",
        Path("tools/accord_hold.py"),
        Path("tools/reach_hold/support.hpp"),
        Path("cpp_deploy/include/g1_odometry.hpp"),
    ):
        files[p.as_posix()] = sha(p)
    return dict(
        source_sha256=files,
        pact_sha256=PRIOR,
        controller_sha256=hashlib.sha256(local_override().encode()).hexdigest(),
        protocol=dict(
            new_branches=46,
            states=8,
            development=2,
            earlier_stop_replays=2,
            active_trials=32,
            negative=12,
            first_pulse_ms=12000,
            first_n=[36, -48],
            second_pulse_ms=23000,
            second_n=[45, 60],
            pulse_duration_ms=100,
            budgets_ms=[21000, 25000],
            active_interval_ms=[21000, 25000],
            steady_interval_ms=[24000, 25000],
            faults_ms=[21500, 23050],
            selection="Frozen eight-state Pact stress cohort. All eight previously stood until 21 s. Two of these states informed design and are excluded from remaining. Same policies, actuator models and simulator.",
            authority="Separate fixed preauthorizations specified at process start, no online deadline extension. All faults and scheduled stops latch original damping. Two seconds of follow-up after planned stop. The 21 s comparison reuses Pact including two fresh matching replays.",
            controller="From 20.8 s filter the previous local ankle PD requests at 500 Hz with EMA coefficient 0.03. Start only after 100 qualified samples. Freeze 20% of the mean pitch and 8% of the mean roll estimates, clamped to +/-0.85 and +/-0.25 Nm respectively. Quintic ramp over 500 qualified ticks, pausing on confidence loss. Both ankles receive the same bias. Pact feedback and caps remain active.",
            support="Kinematic weight in (0.25,0.75), confidence above 0.98, upright projection below -0.98, prior boost below 1e-5 and detector below 0.65. For offline comparison only, both foot support force channels at least 40 N in the same logged step. The qualification signal is only enabled in Accord.",
            measurements="Horizontal COM drift compares the last 200 ms before each of 23 and 25 s to the last 200 ms before 21 s. Pelvis subtree COM from MuJoCo forward kinematics is sampled for audit only. This is not a support polygon margin. Work is absolute mechanical work, effort is integrated squared shaft torque. Neither measures battery energy. Pulse response uses the pelvis and a 2 s window, not COM drift.",
            limits="Peak actual torque and per-axis rated fraction sampled after each step. Over 20 Nm or 30% with tolerances 1e-5 and 1e-6. Preceding Pact and subsequent damping windows scored separately. All paired differences are Accord minus continued Pact on jointly observed outcomes.",
        ),
        **data,
    )


def save(doc, out):
    out.parent.mkdir(exist_ok=True, parents=True)
    out.write_bytes((json.dumps(doc, indent=2, allow_nan=False) + "\n").encode())
    print(sha(out))
    for k in LOADS:
        for m in MODES:
            q = doc["summary"][k]["all"][m]
            print(
                k,
                m,
                *[
                    q[j]
                    for j in (
                        "survived",
                        "sustained",
                        "recovered",
                        "over_ticks",
                        "effort_nm2_s",
                        "work_j",
                        "loss_ms",
                    )
                ],
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="accord-hold-") as tmp:
        save(report(study(Path(tmp))), args.out)
