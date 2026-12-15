"""Pulse. Budgeted support and planned powered preparation before unconditional damping."""

from __future__ import annotations
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import hashlib
import json
import subprocess
import tempfile

import numpy as np

from tools import accord_hold as h
from tools.accord_hold import base, anchor, tide, patch, need, sha, path, run

HERE = Path("tools/pulse_hold")
OUT = Path("review/g1-pulse/hold.json")
PRIOR = "83db87031146b7f5e192759d5f1e40600bbbc82dd7f368e82935902c22feee01"


def local_override():
    src = h.local_override()
    src = patch(
        src, '#include "accord_hold/shift.hpp"', '#include "pulse_hold/trim.hpp"'
    )
    src = patch(src, "accord::Shift seat_{};", "pulse::Trim seat_{};")
    src = patch(
        src,
        "x_load,y_load",
        "x_load,y_load,effort2,work_rate,offset,qualified_stop,entry_torque,entry_w,advance,power_cap",
    )
    return patch(
        src,
        "<<seat_.load_y<<",
        "<<seat_.load_y<<','<<seat_.effort<<','<<seat_.watts<<','<<seat_.offset<<','<<seat_.terminal<<','<<seat_.base_nm<<','<<seat_.base_w<<','<<seat_.advance<<','<<seat_.ceiling<<",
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


LOADS = h.LOADS
MODES = ("pulse", "prepare")


def fixtures():
    need(sha(h.OUT) == PRIOR, "Accord changed")
    doc = json.loads(h.OUT.read_bytes())
    for name, digest in doc["source_sha256"].items():
        need(sha(Path(name)) == digest, name)
    ix = {base.prior.key(x): x for x in doc["episodes"]}
    panel = []
    for n, b, r, prev in h.fixtures():
        panel.append((n, b, r, ix.pop(base.prior.key(prev))))
    need(not ix and len(panel) == 8, "Incomplete reference")
    return panel


def jobs(panel):
    tasks = []
    for _, b, r, ref in panel:
        tasks.extend((r, m, b, 60, z) for z in LOADS.values() for m in MODES)
        if ref["development"]:
            tasks.append((r, "accord", b, 60, 75))
    b, r = next(
        (b, r)
        for _, b, r, _ in panel
        if b == 1600 and r["actor"] == "relay_s1" and r["case"].startswith("h6_")
    )
    tasks.extend(
        (r, "prepare", b, 60, 75, f, t)
        for f in base.old.NEGATIVE
        for t in (21500, 23050)
    )
    need(len(tasks) == 46, "Trial count")
    return tasks


def simulate(folder):
    exe = compile_bench(folder)
    tasks = jobs(fixtures())
    with ThreadPoolExecutor(3) as pool:
        for i, p in enumerate(pool.map(lambda args: run(exe, folder, *args), tasks), 1):
            if i % 6 == 0 or i == len(tasks):
                print(i, p.name, flush=True)


def digest_logs(folder):
    results = {}
    for args in jobs(fixtures()):
        d = path(folder, *args)
        results[d.name] = {
            name: sha(d / name)
            for name in (
                "audit.csv",
                "branch.csv",
                "meter.csv",
                "branch.pose",
                "servo.json",
                "drive.json",
            )
        }
    return results


def authority(a, p, mode, fault, inject):
    stop = 12500
    if mode == "accord":
        return h.authority(a, p, mode, fault, inject)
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
    for name, t0, limit in (("ramp", 10500, 750), ("advance", 11250, 900)):
        delta = np.diff(a[name], prepend=0)
        moving = delta > 0
        need(
            np.all((delta == 0) | (delta == 1))
            and np.all(a[name] <= limit)
            and np.all(delta[(t < t0) | (t >= active)] == 0)
            and np.all(a["sure"][moving] == 100)
            and np.all(np.roll(a["boost"], 1)[moving] <= 1e-5)
            and np.all((a["weight"][moving] >= 0.25) & (a["weight"][moving] <= 0.75))
            and np.all(a["confidence"][moving] >= 0.98),
            "Unqualified movement",
        )
        if name == "advance":
            need(
                (mode == "prepare" or not moving.any())
                and np.all(a["ramp"][moving] == 750),
                "Premature knee extension",
            )

    def ease(u):
        return u**3 * (10 + u * (-15 + 6 * u))

    start = int(np.argmax(a["ramp"] > 0)) if a["ramp"][-1] > 0 else None
    if start is not None:
        power = a["work_rate"][start - 1]
        effort = a["effort2"][start - 1]
        need(
            power >= 0
            and effort >= 0
            and np.allclose(a["entry_w"][start:], power)
            and np.allclose(a["entry_torque"][start:], effort)
            and np.allclose(a["power_cap"][start:], power + 0.20, atol=0.00002),
            "Incorrect frozen budget",
        )
        cap = 0.12 + 0.28 * np.clip((effort - 110) / 60, 0, 1) / (
            1 + 0.20 * power + 0.25 * abs(a["y_load"][start - 1])
        )
        for axis, gain, limit in (("x", 0.2, cap), ("y", 0.08, 0.1)):
            v = np.clip(gain * a[axis + "_load"][start - 1], -limit, limit)
            need(
                np.allclose(
                    a[axis + "_bias"], v * ease(a["ramp"] / 750), atol=0.000015, rtol=0
                ),
                "Incorrect servo trim",
            )
    stage = ease(a["advance"] / 900)
    need(
        np.all((a["offset"] >= 0) & (a["offset"] <= 0.140001))
        and (stage[-1] > 0 or np.all(a["offset"] == 0))
        and np.allclose(
            a["offset"] * stage[-1], stage * a["offset"][-1], rtol=0, atol=2e-6
        ),
        "Extension profile",
    )
    gate = a["qualified_stop"]
    delta = np.diff(gate, prepend=0)
    armed = (gate > 0) & (t < active)
    need(
        np.all((gate >= 0) & (gate <= 100))
        and np.all(delta[(delta > 0)] == 1)
        and np.all(delta[active:] == 0)
        and np.all(a["sure"][armed] == 100)
        and np.all(a["ramp"][armed] == 750)
        and (mode != "prepare" or np.all(a["advance"][armed] == 900))
        and np.all(a["effort2"][armed] <= a["entry_torque"][armed] * 1.05 + 0.002)
        and np.all(a["work_rate"][armed] <= a["power_cap"][armed] + 0.00002)
        and np.all(a["trigger"][armed] <= 0.65001),
        "Invalid terminal criterion",
    )
    return active, why, start


def diagnostics(a, e, p, mode, active, live):
    if mode == "accord":
        return None
    z = a[active - 1]
    gate = bool(live and z["qualified_stop"] == 100)
    early = p[active : active + 250]
    h0 = p["h_rel"][active - 1]
    held = bool(
        np.all(
            (early["h_rel"] >= h0 - 0.05)
            & (early["pelvis_tilt_deg"] <= 20)
            & (early["survived"] == 1)
        )
    )
    return dict(
        entry_nm2=float(z["entry_torque"]),
        entry_w=float(z["entry_w"]),
        last_nm2=float(z["effort2"]),
        last_w=float(z["work_rate"]),
        measured_prior_w=anchor.power(e[10400:10500])["mean_abs_w"],
        commanded_w_limit=float(z["power_cap"]),
        progress=int(z["advance"]),
        offset_rad=float(z["offset"]),
        knee_minimum_rad=float(a["min_knee"][10500:active].min()),
        prepared_ms=anchor.first_ms(a["advance"] >= 900),
        met_ms=anchor.first_ms(a["qualified_stop"] >= 100),
        pass_before_stop=gate,
        stable_after_500ms=held,
        late_work_j=anchor.power(e[11250:12500])["work_abs_j"] if live else None,
    )


def measure(folder, r, mode, b, force, pulse=0, fault="normal", inject=16500):
    work = path(folder, r, mode, b, force, pulse, fault, inject)
    trip = (b + 30) // 2
    end = 12500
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
    h.check_load(e, pulse)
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
    full = live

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
        withdrawal=h.previous.withdrawal(p, active),
        post_meter=base.load_meter(e, active, n),
        prefix_meter=base.load_meter(e, 7500, 10500),
        meter=base.load_meter(e, 10500, active),
        max_ankle_ratio=float(np.max(a["ankle_ratio"][10500:active], initial=0)),
        max_request_ratio=float(np.max(a["max_ratio"][10500:active], initial=0)),
        first_shift_ms=start * 2 if start is not None else None,
        complete_shift_ms=anchor.first_ms(
            a["ramp"] >= (500 if mode == "accord" else 750)
        ),
        x_nm=float(a["x_bias"][-1]),
        y_nm=float(a["y_bias"][-1]),
        support=h.support(a, p, 10500, active),
        motion=h.footprint(p, e) if full else None,
        preliminary=anchor.power(e[10500:11500]) if active >= 11500 else None,
        powered=anchor.power(e[10500:12500]) if full else None,
        steady=anchor.power(e[12000:12500]) if full else None,
        response=tide.response(p, 23000, active, first) if pulse else None,
        budget=diagnostics(a, e, p, mode, active, live),
        prefix_sha256={
            str(t): prefix(t)
            for t in (21000, 21500, 22500, 23000, 23050, 25000)
            if t <= 2 * n
        },
        pose_sha256=hashlib.sha256(pose).hexdigest(),
        audit_sha256=sha(work / "audit.csv"),
        csv_sha256=sha(work / "branch.csv"),
        meter_sha256=sha(work / "meter.csv"),
    )


def scores(rows):
    out = h.scores(rows)
    if "budget" not in rows[0]:
        return out
    live = [r for r in rows if r["live"]]
    budget = [r["budget"] for r in live]
    passed = [r for r in budget if r["pass_before_stop"]]
    dist = anchor.distribution
    out["budget"] = dict(
        n=len(live),
        passed=len(passed),
        ever=sum(t["met_ms"] is not None for t in budget),
        complete_extension=sum(t["progress"] == 900 for t in budget),
        passes_stable_500ms=sum(t["stable_after_500ms"] for t in passed),
        all_stable_500ms=sum(t["stable_after_500ms"] for t in budget),
        knee_minimum_rad=dist(t["knee_minimum_rad"] for t in budget),
        extension_rad=dist(t["offset_rad"] for t in budget),
        entry_nm2=dist(t["entry_nm2"] for t in budget),
        entry_w=dist(t["entry_w"] for t in budget),
        last_nm2=dist(t["last_nm2"] for t in budget),
        last_w=dist(t["last_w"] for t in budget),
        height_loss_at_500ms_mm=dist(
            t["withdrawal"]["height_loss_mm"]["500"] for t in live
        ),
        height_first=sum(t["first_causes"] == ["fail_height"] for t in live),
        tilt_first=sum(t["first_causes"] == ["fail_tilt"] for t in live),
    )
    return out


def paired(rows, prior, mode):
    return h.paired([{"pact": r[prior], "accord": r[mode]} for r in rows])


def aggregate(rows):
    need(
        len(rows) == 8 == len({base.prior.key(r) for r in rows})
        and sum(r["development"] for r in rows) == 2,
        "Changed group",
    )

    def profile(data):
        results = {
            m: scores([r[m] for r in data])
            for m in ("pact", "accord", "pulse", "prepare")
        }
        results["vs_accord"] = paired(data, "accord", "pulse")
        results["vs_pact"] = paired(data, "pact", "pulse")
        results["prepare_vs_pulse"] = paired(data, "pulse", "prepare")
        return results

    return {
        key: dict(
            all=profile([r[key] for r in rows]),
            remaining=profile([r[key] for r in rows if not r["development"]]),
        )
        for key in LOADS
    }


def study(folder, replay=True):
    if replay:
        simulate(folder)
    rows = fixtures()
    episodes = []
    for n, b, r, source in rows:
        row = dict(
            cohort=n,
            case=r["case"],
            actor=r["actor"],
            development=source["development"],
        )
        for k, f in LOADS.items():
            pair = source[k].copy()
            for m in MODES:
                t = measure(folder, r, m, b, 60, f)
                h.prefix(t, pair["accord"])
                need(
                    t["prefix_meter"] == pair["accord"]["prefix_meter"],
                    "Different entry",
                )
                if f:
                    h.prefix(t, row["quiet"][m], 23000)
                    need(
                        t["preliminary"] == row["quiet"][m]["preliminary"],
                        "Impact changed prior energy",
                    )
                pair[m] = t
            h.prefix(pair["pulse"], pair["prepare"], 22500)
            row[k] = pair
        if source["development"]:
            t = measure(folder, r, "accord", b, 60, 75)
            ref = source["pulse"]["accord"]
            need(
                all(
                    ref[k] == t[k]
                    for k in ref
                    if k not in ("audit_sha256", "prefix_sha256")
                )
                and all(
                    v == t["prefix_sha256"][k] for k, v in ref["prefix_sha256"].items()
                ),
                "Accord replay changed",
            )
            row["accord_replay"] = t
        episodes.append(row)
    negative = {}
    control = next(
        r["pulse"]["prepare"] for r in episodes if r["case"].startswith("h6_")
    )
    for args in jobs(rows):
        if len(args) != 7:
            continue
        t = measure(folder, *args)
        fault, when = args[-2:]
        h.prefix(t, control, when)
        negative[f"{fault}_{when}"] = t
    need(len(negative) == 12, "Fault coverage changed")
    return dict(episodes=episodes, negative=negative, summary=aggregate(episodes))


def report(data):
    files = json.loads(h.OUT.read_bytes())["source_sha256"].copy()
    for p in (HERE / "trim.hpp", Path("tools/pulse_hold.py")):
        files[p.as_posix()] = sha(p)
    return dict(
        source_sha256=files,
        accord_sha256=PRIOR,
        controller_sha256=hashlib.sha256(local_override().encode()).hexdigest(),
        protocol=dict(
            new_branches=46,
            states=8,
            development=2,
            accord_replays=2,
            active_trials=32,
            negative=12,
            step_ms=2,
            selection="Same eight-state stress subgroup from Accord. Two development states tested alternative trim amplitudes. Remaining excludes both. Same simulation, robot model and loading family.",
            first_pulse_ms=12000,
            first_n=[36, -48],
            second_pulse_ms=23000,
            second_n=[45, 60],
            pulse_duration_ms=100,
            active_interval_ms=[21000, 25000],
            steady_interval_ms=[24000, 25000],
            faults_ms=[21500, 23050],
            controls="Frozen Accord and Pact. Two new Accord repeats check positive pulses on the development states. Other fields and original prefixes verified apart from the expanded command log. Pulse and Prepare trajectories agree through 22.5 s.",
            budget="An EMA with alpha 0.03 of local PD command effort and absolute power starts at 20.6 s. Freeze each estimate before motion. Pitch cap = 0.12 + 0.28 clip((effort - 110)/60, 0, 1)/(1 + 0.2 power + 0.25 abs(roll load)); roll cap = 0.10 Nm. Use 20% of estimated pitch and 8% of roll effort up to the caps. Move over 750 qualified ticks.",
            preparation="Prepare adds a bilateral knee extension from 22.5 s over 900 qualified ticks. Ineligible ticks hold progress. Limit is min(0.14 rad, smaller captured knee minus 0.12 rad) floored at zero. Same Pact feedback, priority and stops.",
            terminal="An observation only. Final posture reached and 100 consecutive qualified ticks with no boost and detector below 0.65, filtered commanded effort at most 105% of frozen estimate and mechanical absolute power proxy at most 0.2 W above it. Does not set or extend the deadline. Compare with actual survival, less than 50 mm height loss and no more than 20 degrees tilt over first 500 ms of damping.",
            outcome="Use unchanged Accord metrics. Realised mechanical absolute work and integrated squared motor torque sampled after MuJoCo steps. Neither equals electrical consumption. Estimator uses commands and encoders only, including noisy samples. No COM, physical actuator truth or contact labels enter control.",
            limits="Pact request caps: ankles 26%, elsewhere 28.5%, absolute 19 Nm. Measure 30% or 20 Nm overshoot independently per step. Original full damping and two seconds of follow-up after mandatory stop at 25 s. Faults interrupt immediately. No claim of unpowered standing.",
            pairing="Pulse minus Accord and Pulse minus Pact. Prepare minus Pulse. Jointly observable outcomes only. COM distances from the 200 ms before 21 s to the 200 ms before 23 or 25 s. The perturbation recovery window is the 2 s ending at 25 s.",
        ),
        **data,
    )


def save(doc, out):
    out.parent.mkdir(exist_ok=True, parents=True)
    out.write_bytes((json.dumps(doc, indent=2, allow_nan=False) + "\n").encode())
    print(sha(out), flush=True)
    for k in LOADS:
        for m in MODES:
            x = doc["summary"][k]["all"][m]
            print(
                k,
                m,
                *[
                    x[q]
                    for q in (
                        "survived",
                        "sustained",
                        "recovered",
                        "over_ticks",
                        "effort_nm2_s",
                        "work_j",
                        "loss_ms",
                    )
                ],
                flush=True,
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="pulse-hold-", dir="/tmp") as tmp:
        save(report(study(Path(tmp))), args.out)
