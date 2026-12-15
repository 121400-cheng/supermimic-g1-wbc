"""Pact. Matched, powered SIL support and scheduled withdrawal."""

from __future__ import annotations
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile
import numpy as np
from tools import strata_hold as prior
from tools.strata_hold import anchor, tide, patch, need, sha

HERE = Path("tools/pact_hold")
OUT = Path("review/g1-pact/hold.json")
PRIOR = "7fea22f19382a0314bec72028d405b8bb57d4605220fec5ee21639925e29c688"


def local_override():
    src = prior.local_override()
    src = patch(src, '#include "rest.hpp"', '#include "pact_hold/balance.hpp"')
    src = patch(src, "strata::Rest seat_{};", "pact::Balance seat_{};")
    src = patch(src, "(deadline_==7500?500:1000)", '(seat_.arm=="column"?1500:1000)')
    src = patch(src, "extension,min_knee", "extension,min_knee,ankle_ratio")
    src = patch(src, "float peak=0,effort=0;", "float peak=0,effort=0,ankle_max=0;")
    src = patch(
        src,
        "effort+=std::abs(c.tau_total[i]);",
        """effort+=std::abs(c.tau_total[i]);
                    if(i==4 || i==5 || i==10 || i==11)
                        ankle_max=std::max(ankle_max,std::abs(c.tau_total[i])/cfg.torque_limit[i]);""",
    )
    return patch(
        src,
        "<<std::min(s.q[3],s.q[9])<<",
        "<<std::min(s.q[3],s.q[9])<<','<<ankle_max<<",
    )


def compile_bench(folder):
    exe = prior.compile_bench(folder)
    header = folder / "fixture" / "local.hpp"
    need(header.read_text() == prior.local_override(), "Unexpected fixture")
    header.write_text(local_override())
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


LOADS = prior.LOADS
ARMS = ("tempo", "strata", "pact")
WORK = 4


def fixtures():
    need(sha(prior.OUT) == PRIOR, "Strata reference changed")
    doc = json.loads(prior.OUT.read_bytes())
    for name, digest in doc["source_sha256"].items():
        need(sha(Path(name)) == digest, name)
    index = {prior.prior.key(x): x for x in doc["episodes"]}
    rows = []
    for n, b, r, _ in prior.fixtures():
        ref = index.pop((n, r["actor"], r["case"]))
        rows.append((n, b, r, ref))
    need(
        not index and len(rows) == 28 and sum("down" in ref for *_, ref in rows) == 8,
        "Different sample",
    )
    return rows


def simulate(folder):
    exe = compile_bench(folder)
    tasks = jobs(fixtures())
    with ThreadPoolExecutor(WORK) as pool:
        for i, p in enumerate(
            pool.map(lambda args: prior.run(exe, folder, *args), tasks), 1
        ):
            if i % 10 == 0 or i == len(tasks):
                print(i, p.name, flush=True)


def jobs(rows):
    tasks = []
    for _, b, r, x in rows:
        tasks.append((r, "pact", b, 60, 0))
        if "down" in x:
            tasks.extend(
                (r, m, b, 60, z)
                for m, z in (
                    ("pact", -75),
                    ("pact", 75),
                    ("strata", 75),
                    ("oldcap", 75),
                    ("column", 0),
                )
            )
    r = next(
        r
        for _, b, r, _ in rows
        if b == 1600 and r["actor"] == "relay_s1" and r["scene"] == "flat"
    )
    tasks.extend(
        (r, "pact", 1600, 60, 75, f, t)
        for f in prior.old.NEGATIVE
        for t in (16000, 18050)
    )
    tasks.append((r, "pact", 1600, 60, 75))
    need(len(tasks) == 81, "Trial count")
    return tasks


def validate(a, p, arm, fault, inject):
    t = np.arange(len(a))
    active = int(np.count_nonzero(a["phase"] != b"damp"))
    why = a["reason"][-1].decode()
    need(
        7500 < active <= 10500
        and np.array_equal(a["phase"] == b"damp", t >= active)
        and np.all(a["phase"][5000:active] == b"hold")
        and np.array_equal(p["stop"], t >= active)
        and np.all(a["reason"][:active] == b"none")
        and np.all(a["reason"][active:] == why.encode())
        and np.all(a["age_us"][5000:] == 0)
        and np.all(a["network_calls"][5000:] == 165)
        and np.all(a["abs_nm"][active:] == 0)
        and np.all(a["knee_kp"][active:] == 0)
        and np.all(p["packet_seq"] == 0),
        "Authority lost or rearmed",
    )
    if fault == "normal":
        need(
            why in ("deadline", "tilt", "sensor", "upstream_estop")
            and (why == "deadline") == (active == 10500),
            "Unexplained exit",
        )
    else:
        need(why == tide.NEGATIVE[fault] and active * 2 == inject, "Missed stop")
    limit = 0.285 if arm in ("strata", "oldcap") else 0.26
    need(
        np.all(a["max_ratio"] <= 0.800001)
        and np.all(a["max_ratio"][5000:active] <= 0.285002)
        and np.all(a["ankle_ratio"][7500:active] <= limit + 0.000002)
        and np.all(a["ankle_ratio"][active:] == 0),
        "Excess command ratio",
    )
    prior.prior.check_adaptation(a, "tempo", active)
    progress = a["progress2"]
    delta = np.diff(progress, prepend=0)
    need(
        np.all((delta == 0) | (delta == 1))
        and progress[-1] <= 1000
        and np.all((a["ready2"] >= 0) & (a["ready2"] <= 100))
        and np.all(delta[(t < 7500) | (t >= active)] == 0)
        and np.all(a["ready2"][delta > 0] == 100)
        and np.all(np.roll(a["boost"], 1)[delta > 0] <= 1e-5),
        "Unqualified transfer",
    )
    u = progress / 1000
    w = u**3 * (10 + u * (-15 + 6 * u))
    extension = a["extension"]
    target = {"column": 0.19, "strata": 0.10, "pact": 0.0, "oldcap": 0.0}[arm]
    need(
        np.all(extension >= 0)
        and np.all(extension <= target + 0.000001)
        and np.allclose(extension * w[-1], w * extension[-1], rtol=0, atol=2e-6),
        "Unexpected knee reference",
    )
    return active, why


def check_load(e, force, second):
    t = np.arange(len(e))
    f1 = force * ((t >= 6000) & (t < 6050))
    f2 = second * ((t >= 9000) & (t < 9050))
    need(
        force == 60
        and second in LOADS.values()
        and np.array_equal(e["fx"], 0.6 * f1 + 0.6 * f2)
        and np.array_equal(e["fy"], -0.8 * f1 + 0.8 * f2),
        "Wrong loading",
    )


def withdrawal(p, active):
    after = p[active:]
    baseline = p[active - 1]
    height = baseline["h_rel"] - after["h_rel"]
    pitch = after["pelvis_tilt_deg"]
    moments = (100, 250, 500)
    return dict(
        first_height_loss_50mm=anchor.first_ms(height >= 0.05),
        first_tilt_20deg=anchor.first_ms(pitch >= 20),
        first_loss_both_feet=anchor.first_ms(
            (after["left_support"] + after["right_support"]) == 0
        ),
        height_before_mm=round(1000 * float(baseline["h_rel"]), 3),
        tilt_before_deg=round(float(baseline["pelvis_tilt_deg"]), 4),
        height_loss_mm={
            str(k): round(1000 * float(height[k // 2 - 1]), 3) for k in moments
        },
        tilt_deg={str(k): round(float(pitch[k // 2 - 1]), 4) for k in moments},
    )


def measure(folder, r, arm, b, force, second=0, fault="normal", inject=16500):
    work = prior.path(folder, r, arm, b, force, second, fault, inject)
    trip = (b + 30) // 2
    n = 12000 if arm == "column" else 11500
    data = tide.read_table(work / "audit.csv")
    meter = tide.read_table(work / "meter.csv")
    rows = tide.read_table(
        work / "branch.csv", tide.PLANT + ("fail_height", "fail_tilt", "fail_drop")
    )
    pose = (work / "branch.pose").read_bytes()
    need(
        len(rows) == len(meter) == trip + n
        and len(data) == n + 15
        and len(pose) == prior.RECORD * (len(rows) + 1)
        and np.array_equal(data["tick"], np.arange(b // 2, len(rows)))
        and np.array_equal(meter["tick"], np.arange(len(rows)))
        and np.all(meter["free"] == 0)
        and np.all(rows["survived"][: trip + 7500] == 1)
        and np.array_equal(data["armed"], data["tick"] >= trip - 10)
        and np.array_equal(data["expired"], data["tick"] >= trip),
        "Bad clock or arming",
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
    end = 10500
    check_load(e, force, second)
    active, why = validate(a, p, arm, fault, inject)
    servo = json.loads((work / "servo.json").read_bytes())
    drive = json.loads((work / "drive.json").read_bytes())
    need(
        servo["bypass"] == 29 * (n - active)
        and not drive["invalid_inputs"]
        and drive["peak_output_ratio"] <= 1.000001,
        "Drive check failed",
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
        return hashlib.sha256(pose[: (trip + ms // 2 + 1) * prior.RECORD]).hexdigest()

    starts = np.flatnonzero(a["progress2"] > 0)
    ends = np.flatnonzero(a["progress2"] == 1000)
    return dict(
        active_ms=active * 2,
        reason=why,
        max_ankle_request_ratio=float(a["ankle_ratio"][7500:active].max()),
        withdrawal=withdrawal(p, active),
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
        pre_meter=prior.load_meter(e, 5000, 7500),
        meter=prior.load_meter(e, 7500, active),
        damping_meter=prior.load_meter(e, active, n),
        max_request_ratio=float(np.max(a["max_ratio"][7500:active], initial=0)),
        max_request_nm=float(np.max(a["predicted"][7500:active], initial=0)),
        clipped_joints=int(a["clipped"][7500:active].sum()),
        powered=anchor.power(e[7500:end]) if live else None,
        shift=anchor.power(e[7500:8500]) if live else None,
        pre_second=anchor.power(e[8500:9000]) if live else None,
        steady=anchor.power(e[10000:end]) if live else None,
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


def paired(cases, arm, ref):
    pairs = [dict(tempo=r[ref], strata=r[arm]) for r in cases]
    result = prior.paired(pairs)
    for metric in result.values():
        baseline = metric.pop("tempo")
        proposed = metric.pop("strata")
        metric[ref] = baseline
        metric[arm] = proposed
    ready = [
        (r[ref], r[arm])
        for r in cases
        if r[ref]["live_to_deadline"] and r[arm]["live_to_deadline"]
    ]
    changes = [
        (
            b["powered"]["work_abs_j"] - a["powered"]["work_abs_j"],
            b["powered"]["integral_nm2_s"] - a["powered"]["integral_nm2_s"],
        )
        for a, b in ready
    ]
    latencies = [
        b["loss_after_stop_ms"] - a["loss_after_stop_ms"]
        for a, b in ready
        if b["loss_after_stop_ms"] is not None and a["loss_after_stop_ms"] is not None
    ]
    result["withdrawal"] = dict(
        pairs=len(latencies),
        later=sum(v > 0 for v in latencies),
        delta_ms=anchor.distribution(latencies),
    )
    result["joint"] = dict(
        pairs=len(ready),
        both_lower=sum(w < 0 and e < 0 for w, e in changes),
        both_higher=sum(w > 0 and e > 0 for w, e in changes),
        work_only_lower=sum(w < 0 and e >= 0 for w, e in changes),
        effort_only_lower=sum(e < 0 and w >= 0 for w, e in changes),
    )
    return result


def stats(items):
    out = prior.summarize(items)
    active = [x for x in items if x["live_to_deadline"]]
    out["known_request_n"] = sum("max_ankle_request_ratio" in x for x in items)
    out["max_ankle_request_ratio"] = max(
        (x["max_ankle_request_ratio"] for x in items if "max_ankle_request_ratio" in x),
        default=None,
    )
    post = [x["withdrawal"] for x in active if "withdrawal" in x]
    out["post"] = dict(
        samples=len(post),
        first_height_loss_50mm=anchor.distribution(
            x["first_height_loss_50mm"] for x in post
        ),
        first_tilt_20deg=anchor.distribution(x["first_tilt_20deg"] for x in post),
        height_loss_at_500ms_mm=anchor.distribution(
            x["height_loss_mm"]["500"] for x in post
        ),
        tilt_at_500ms_deg=anchor.distribution(x["tilt_deg"]["500"] for x in post),
        first_causes={
            k: sum(k in x["first_causes"] for x in active)
            for k in ("fail_height", "fail_tilt", "fail_drop")
        },
    )
    return out


def aggregate(rows):
    need(
        len({prior.prior.key(r) for r in rows}) == len(rows) == 28
        and sum(r["development"] for r in rows) == 4,
        "Incomplete sample",
    )
    groups = {}

    def report(data):
        return dict(
            tempo=stats([r["tempo"] for r in data]),
            strata=stats([r["strata"] for r in data]),
            pact=stats([r["pact"] for r in data]),
            vs_tempo=paired(data, "pact", "tempo"),
            vs_strata=paired(data, "pact", "strata"),
        )

    for key in LOADS:
        samples = [r for r in rows if key in r]
        need(len(samples) == (28 if key == "forward" else 8), "Unpaired")
        groups[key] = dict(
            all=report([r[key] for r in samples]),
            remaining=report([r[key] for r in samples if not r["development"]]),
        )
    stress = [r for r in rows if "down" in r]
    controls = [r["up"] for r in stress]
    column = [r["forward"] for r in stress]
    groups["reserve"] = dict(
        oldcap=stats([r["oldcap"] for r in controls]),
        pact=stats([r["pact"] for r in controls]),
        vs_oldcap=paired(controls, "pact", "oldcap"),
    )
    groups["exit_probe"] = {k: stats([r[k] for r in column]) for k in (*ARMS, "column")}
    groups["exit_probe"]["vs_strata"] = paired(column, "column", "strata")
    return groups


def verify_prefix(trial, ref, stamp=15000):
    need(
        trial["prefix_sha256"][str(stamp)] == ref["prefix_sha256"][str(stamp)]
        and trial["pre_meter"] == ref["pre_meter"],
        "Unmatched powered prefix",
    )


def study(folder, replay=True):
    if replay:
        simulate(folder)
    rows = fixtures()
    episodes = []
    for cohort, b, r, source in rows:
        out = dict(
            cohort=cohort,
            actor=r["actor"],
            case=r["case"],
            development=source["development"],
        )
        for key, f in LOADS.items():
            if key not in source:
                continue
            arms = source[key].copy()
            t = measure(folder, r, "pact", b, 60, f)
            verify_prefix(t, arms["strata"])
            if f:
                base = out["forward"]["pact"]
                verify_prefix(t, base, 18000)
                need(
                    t["shift"] == base["shift"]
                    and t["pre_second"] == base["pre_second"],
                    "Impulse changed prior cost",
                )
            arms["pact"] = t
            if key == "up":
                repeat = measure(folder, r, "strata", b, 60, f)
                orig = arms["strata"]
                need(
                    all(repeat[k] == v for k, v in orig.items() if k != "audit_sha256"),
                    "Strata replay changed",
                )
                arms["strata"] = repeat
                ctrl = measure(folder, r, "oldcap", b, 60, f)
                verify_prefix(ctrl, orig)
                arms["oldcap"] = ctrl
            if key == "forward" and "down" in source:
                probe = measure(folder, r, "column", b, 60, f)
                verify_prefix(probe, arms["strata"])
                arms["column"] = probe
            out[key] = arms
        episodes.append(out)
    tasks = jobs(rows)
    control = measure(folder, *tasks[-1])
    flat = next(
        row["forward"]["pact"]
        for row in episodes
        if row["actor"] == tasks[-1][0]["actor"]
        and row["case"] == tasks[-1][0]["case"]
        and row["cohort"] == "historical"
    )
    verify_prefix(control, flat, 18000)
    negative = {}
    for args in tasks:
        if len(args) != 7:
            continue
        fault, stamp = args[-2:]
        t = measure(folder, *args)
        verify_prefix(t, control, stamp)
        negative[f"{fault}_{stamp}"] = t
    need(len(negative) == 12, "Fault coverage")
    return dict(
        episodes=episodes,
        negative=negative,
        fault_control=control,
        summary=aggregate(episodes),
    )


def report(data):
    files = json.loads(prior.OUT.read_bytes())["source_sha256"].copy()
    for p in (HERE / "balance.hpp", Path("tools/pact_hold.py")):
        files[p.as_posix()] = sha(p)
    return dict(
        source_sha256=files,
        strata_sha256=PRIOR,
        controller_sha256=hashlib.sha256(local_override().encode()).hexdigest(),
        protocol=dict(
            new_branches=81,
            pact_branches=44,
            repeat_strata=8,
            reserve_comparison=8,
            posture_probe=8,
            negative=12,
            fault_controls=1,
            states=28,
            development=4,
            stress_states=8,
            step_ms=2,
            common_prefix_ms=15000,
            active_interval_ms=[15000, 21000],
            steady_interval_ms=[20000, 21000],
            pulse_duration_ms=100,
            first_ms=12000,
            first_n=[36, -48],
            second_ms=18000,
            second_n=dict(forward=[0, 0], down=[-45, -60], up=[45, 60]),
            preauthorization="All trials fix the original local budget at start. A mandatory damping latch trips at 21 s or earlier on fault. Monitoring lasts until 23 s (24 s on column only). No controller can restart.",
            selection="28 stable starts of the 48 in the older recovery series. Four development states were used to compare extension vs redistribution. They are excluded from remaining. The second pulses reuse the same eight-state selection and old directions. No independent hardware validation.",
            references="Tempo and Strata from the frozen Strata study. Replayed all 8 Strata positive second pulses, checking every old field except the expanded audit hash, including post-step meter, pose and CSV. Earlier phase reuses Tempo, including its prior overshoots.",
            transfer="Same 100 qualifying samples and 1000 active-tick quintic ramp as Strata. Pact leaves captured pose targets fixed. It shifts half of each original bilateral lower-limb effort difference, including the knees. The pair sum is invariant before feedback and clipping. Both legs remain powered.",
            ablations="Oldcap uses the same Pact redistribution and original ankle cap. Column separately retains Strata's five-pair 40% redistribution, extends at most 0.19 rad with 0.09 rad target margin and uses Pact's ankle reserve. It is a compound posture diagnostic.",
            effort="After 15 s, Pact and column cap each ankle request at 26% of its own rating. Oldcap and Strata use 28.5%. Elsewhere 28.5% and global 19 Nm. The unchanged motor plant is independently observed after integration. Report counts ticks with any motor over 30% or 20 Nm, tolerances 1e-6 and 1e-5. No such request limits on damping.",
            outcome="At 21 s no prior physical failure or premature latch. Sustained stance over the last second also required for the stronger endpoint. Response follows the frozen 2 s window after the second pulse. Damping loss is first physical boundary after withdrawal, censored if none. Height loss is relative to the last post-step h_rel before withdrawal.",
            pairs="First arm minus comparator on jointly completed windows. Changes are paired before aggregation. Both_lower counts 15-21 s summed absolute mechanical work and integral of squared motor torque jointly lower. Neither is battery energy.",
            faults_ms=[16000, 18050],
        ),
        **data,
    )


def save(doc, out):
    out.parent.mkdir(exist_ok=True, parents=True)
    out.write_bytes((json.dumps(doc, indent=2, allow_nan=False) + "\n").encode())
    print(sha(out))
    for key in LOADS:
        for mode in ARMS:
            x = doc["summary"][key]["all"][mode]
            print(
                key,
                mode,
                x["survived"],
                x["over_ratio_ticks"],
                x["work_j"],
                x["effort_nm2_s"],
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="pact-hold-") as tmp:
        save(report(study(Path(tmp))), args.out)
