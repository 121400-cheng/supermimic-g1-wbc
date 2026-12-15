"""Bridge SIL. Hand over during the powered interval, never extend its deadline."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
import hashlib
import json
import subprocess

import numpy as np

from tools import pulse_hold as h
from tools.pulse_hold import base, anchor, tide, need, patch, sha

OUT = Path("review/g1-bridge/hold.json")
HERE = Path("tools/bridge_hold")
PRIOR = "534e6dabcd29a71b46ae0a4235027c3aa22571ec74a3d61a6233079d286e4617"
MODES = ("pulse", "brake", "pose", "load", "bridge", "straight")
FAULTS = tuple(base.old.NEGATIVE)
INJECT = (22000, 23050)


def local_override():
    src = h.local_override()
    for old, new in (
        ('#include "pulse_hold/trim.hpp"', '#include "bridge_hold/stand.hpp"'),
        ("pulse::Trim seat_{};", "pulse::Trim seat_{}; bridge::Stand stand_{};"),
        (
            "if(t>=deadline_ ||",
            'if(t>=11250 && stand_.kind=="brake")stop("early_damp");\n            if(t>=deadline_ ||',
        ),
        ("seat_.rest(c,s,cfg,t,stance_)", "stand_.update(c,seat_,s,cfg,t,stance_)"),
        (
            "advance,power_cap",
            "advance,power_cap,samples,transfer,mix_owner,owner_ticks,pulse_ticks,retreats,transfer_ok,torque_gap,calm,rise,straight_rad",
        ),
        (
            "<<seat_.ceiling<<",
            "<<seat_.ceiling<<','<<stand_.samples<<','<<stand_.progress<<','<<stand_.mix<<','<<stand_.owner_ticks<<','<<stand_.pulse_ticks<<','<<stand_.retreats<<','<<stand_.ready<<','<<stand_.gap<<','<<stand_.calm<<','<<stand_.rise<<','<<stand_.extension<<",
        ),
    ):
        src = patch(src, old, new)
    return src


def pulse_mode():
    return patch(
        Path("tools/accord_hold/shift.hpp").read_text(),
        'const std::string study=std::getenv("ACCORD_ARM");',
        'const std::string study="pulse";',
    )


def compile_bench(folder):
    exe = h.compile_bench(folder)
    fixture = folder / "fixture"
    # Only in this build, the original controller uses Pulse for every arm.
    need((fixture / "local.hpp").read_text() == h.local_override(), "Fixture changed")
    (fixture / "accord_hold").mkdir(exist_ok=True)
    (fixture / "accord_hold/shift.hpp").write_text(pulse_mode())
    (fixture / "local.hpp").write_text(local_override())
    subprocess.run(
        [
            "cmake",
            "--build",
            folder / "native",
            "--target",
            "g1_cadence_sim",
            "-j",
            "2",
        ],
        check=True,
        timeout=150,
    )
    return exe


@contextmanager
def scenes(folder):
    """Read verified scenes in place, or unpack only archived MJB into scratch."""
    from tools import span_handoff as span

    root = span.ROOT
    need(root == base.old.ROOT, "Scene lookup changed")
    private = folder / "scenes"
    private.mkdir()
    for name in ("summary.json", "matrix.json"):
        (private / name).symlink_to((root / name).resolve())
    rows = span.parent.select(
        json.loads((root / "summary.json").read_bytes())["episodes"]
    )
    catalog = None
    for course in sorted({r["course"] for r in rows}):
        src = root / (course + ".mjb")
        dst = private / src.name
        if src.exists():
            dst.symlink_to(src.resolve())
        else:
            if catalog is None:
                from runs._evidence import restore

                catalog = {r["path"]: r for r in restore.load()}
            data = catalog[src.relative_to("runs").as_posix()]
            with dst.open("xb") as f:
                for chunk in restore.read(data):
                    f.write(chunk)
    try:
        span.ROOT = base.old.ROOT = private
        yield
    finally:
        span.ROOT = base.old.ROOT = root


def fixtures():
    need(sha(h.OUT) == PRIOR, "Pulse report mismatch")
    prior = json.loads(h.OUT.read_bytes())
    for name, digest in prior["source_sha256"].items():
        need(sha(Path(name)) == digest, name)
    references = {base.prior.key(r): r for r in prior["episodes"]}
    panel = [
        (n, b, r, references.pop(base.prior.key(old))) for n, b, r, old in h.fixtures()
    ]
    need(len(panel) == 8 and not references, "Missing reference")
    return panel


def jobs(panel):
    for _, b, r, _ in panel:
        for z in h.LOADS.values():
            for mode in MODES:
                yield (r, mode, b, 60, z)
    for _, b, r, _ in panel:
        if r["case"].startswith("h6_"):
            for ms in INJECT:
                for fault in FAULTS:
                    yield (r, "bridge", b, 60, 75, fault, ms)


def simulate(folder, exe, panel):
    tasks = list(jobs(panel))
    with ThreadPoolExecutor(max_workers=3) as pool:
        for i, path in enumerate(
            pool.map(lambda args: h.run(exe, folder, *args), tasks), 1
        ):
            if i % 8 == 0 or i == len(tasks):
                print(i, path.name, flush=True)


def authority(a, p, mode, fault, inject):
    """Reconstruct all command owners before using the simulator outcomes."""
    t = np.arange(len(a))
    active = int(np.sum(a["phase"] != b"damp"))
    reason = a["reason"][-1].decode()
    need(
        10750 <= active <= 12500
        and np.array_equal(a["phase"] == b"damp", t >= active)
        and np.array_equal(p["stop"], t >= active)
        and np.all(p["packet_seq"] == 0)
        and np.all(a["phase"][5000:active] == b"hold")
        and np.all(a["reason"][:active] == b"none")
        and np.all(a["reason"][active:] == reason.encode())
        and np.all(a["age_us"][5000:] == 0)
        and np.all(a["network_calls"][5000:] == 165)
        and np.all(a["ankle_ratio"][7500:active] <= 0.260002)
        and np.all(a["max_ratio"][5000:active] <= 0.285002)
        and np.all(a["abs_nm"][active:] == 0)
        and np.all(a["knee_kp"][active:] == 0),
        "Latch, limit or local clock mismatch",
    )
    if fault != "normal":
        need(
            reason == tide.NEGATIVE[fault] and active * 2 == inject, "Missed emergency"
        )
    elif mode == "brake":
        need(reason == "early_damp" and active == 11250, "Wrong early damping")
    else:
        need(
            (reason == "deadline") == (active == 12500)
            and reason in ("deadline", "tilt", "sensor", "upstream_estop"),
            "Unauthorized termination",
        )
    x = a["transfer"]
    moves = np.diff(x, prepend=0)
    ready = moves > 0
    u = x / 500
    need(
        np.all((x >= 0) & (x <= 500))
        and np.all((moves == 0) | (moves == 1) | ((moves < 0) & (moves >= -10)))
        and np.all(x[:10750] == 0)
        and np.all(moves[active:] == 0)
        and np.all(a["samples"][ready] == 100)
        and np.all(a["transfer_ok"][ready] == 1)
        and np.all(a["weight"][ready] >= 0.25)
        and np.all(a["weight"][ready] <= 0.75)
        and np.all(a["confidence"][ready] >= 0.98)
        and np.all(a["trigger"][ready] <= 0.650001)
        and np.all(a["boost"][ready] <= 0.00001)
        and np.all(np.hypot(a["vx"][ready], a["vy"][ready]) <= 0.040001)
        and np.allclose(
            a["mix_owner"], u**3 * (10 + u * (-15 + 6 * u)), rtol=0, atol=3e-6
        ),
        "Invalid capture or blend",
    )
    exits = np.flatnonzero(x == 500)
    end = int(exits[0]) + 1 if exits.size else None
    boundary = active if end is None else end
    need(
        np.array_equal(a["pulse_ticks"], np.minimum(t + 1, boundary))
        and np.array_equal(
            a["owner_ticks"], np.clip(t + 1 - boundary, 0, active - boundary)
        )
        and np.all(a["knee_kp"][boundary:active] == 360)
        and np.all(a["mix_owner"][boundary:active] == 1),
        "Overlap between owners or rearm",
    )
    rise = a["rise"]
    move = np.diff(rise, prepend=0)
    need(
        np.all((move == 0) | (move == 1))
        and np.all(rise[:boundary] == 0)
        and np.all(move[active:] == 0)
        and np.all(rise <= 900)
        and np.all(a["calm"][move > 0] == 100)
        and np.all(a["straight_rad"] <= 0.140001)
        and (mode == "straight" or not rise.any()),
        "Invalid standing adjustment",
    )
    return active, reason, end


def measure(folder, r, mode, b, force, pulse=0, fault="normal", inject=16500):
    work = h.path(folder, r, mode, b, force, pulse, fault, inject)
    trip = (b + 30) // 2
    n = 13500
    rows = tide.read_table(
        work / "branch.csv", tide.PLANT + ("fail_height", "fail_tilt", "fail_drop")
    )
    a = tide.read_table(work / "audit.csv")
    meter = tide.read_table(work / "meter.csv")
    pose = (work / "branch.pose").read_bytes()
    need(
        len(rows) == len(meter) == trip + n
        and len(a) == n + 15
        and len(pose) == base.RECORD * (trip + n + 1)
        and np.array_equal(a["tick"], np.arange(b // 2, len(rows)))
        and np.array_equal(meter["tick"], np.arange(len(rows)))
        and np.all(meter["free"] == 0)
        and np.all(rows["survived"][: trip + 10750] == 1)
        and np.array_equal(a["armed"], a["tick"] >= trip - 10)
        and np.array_equal(a["expired"], a["tick"] >= trip)
        and np.allclose(
            rows["power_W"],
            meter["positive"] + meter["negative"],
            rtol=1e-9,
            atol=1e-10,
        ),
        "Clock, state or work mismatch",
    )
    a, p, e = a[15:], rows[trip:], meter[trip:]
    h.h.check_load(e, pulse)
    active, why, end = authority(a, p, mode, fault, inject)
    servo = json.loads((work / "servo.json").read_bytes())
    drive = json.loads((work / "drive.json").read_bytes())
    need(
        servo["bypass"] == 29 * (n - active)
        and not drive["invalid_inputs"]
        and drive["peak_output_ratio"] <= 1.000001,
        "Unexpected drive behavior",
    )
    first = anchor.first_ms(p["survived"] == 0)
    live = active == 12500 and (first is None or first > 25000)
    stable = (
        (p["left_support"] > 0)
        & (p["right_support"] > 0)
        & (p["h_rel"] >= 0.50)
        & (p["pelvis_tilt_deg"] <= 18)
        & (np.abs(p["vx_heading"]) <= 0.30)
    )
    sustained = live and bool(np.all(stable[12000:12500]))
    response = tide.response(p, 23000, active, first) if pulse else None
    recovered = bool(
        response and response.get("settle_ms") is not None and response["settled_end"]
    )
    m = base.load_meter(e, 10750, active)
    post = base.load_meter(e, active, n)

    def digest(t):
        return hashlib.sha256(pose[: (trip + t // 2 + 1) * base.RECORD]).hexdigest()

    owner = int(a["owner_ticks"][-1])
    success = bool(
        sustained and owner >= 1000 and not m["over_ticks"] and (not pulse or recovered)
    )
    return dict(
        active_ms=2 * active,
        reason=why,
        live=live,
        sustained=sustained,
        end_of_blend_ms=end * 2 if end else None,
        independent_ms=owner * 2,
        last_transfer_tick=int(a["transfer"][-1]),
        retreats=int(a["retreats"][-1]),
        first_blend_ms=anchor.first_ms(a["transfer"] > 0),
        rise_ticks=int(a["rise"][-1]),
        extension_rad=float(a["straight_rad"][-1]),
        recovered=recovered if pulse else None,
        response=response,
        success=success,
        max_request_ratio=float(a["max_ratio"][10750:active].max(initial=0)),
        max_ankle_ratio=float(a["ankle_ratio"][10750:active].max(initial=0)),
        peak_gap_nm=float(a["torque_gap"][10750:active].max(initial=0)),
        meter=m,
        post_meter=post,
        window=anchor.power(e[11250:12500]) if live else None,
        first_failure_ms=first,
        loss_after_stop_ms=first - 2 * active if first and first > 2 * active else None,
        height_loss_500_mm=h.h.previous.withdrawal(p, active)["height_loss_mm"]["500"],
        prefix_sha256={
            str(t): digest(t) for t in (21500, 22000, 22500, 23000, 23050, 25000)
        },
        pose_sha256=digest(27000),
        csv_sha256=sha(work / "branch.csv"),
        meter_sha256=sha(work / "meter.csv"),
        audit_sha256=sha(work / "audit.csv"),
    )


def counts(rows):
    def duration(key):
        return anchor.distribution([r[key] for r in rows])

    return dict(
        n=len(rows),
        exited=sum(r["end_of_blend_ms"] is not None for r in rows),
        independent_2s=sum(r["independent_ms"] >= 2000 for r in rows),
        remained_powered=sum(r["live"] for r in rows),
        stable_last_s=sum(r["sustained"] for r in rows),
        successful_transfers=sum(r["success"] for r in rows),
        retreats=sum(r["retreats"] for r in rows),
        recovered=sum(r["recovered"] is True for r in rows)
        if any(r["response"] for r in rows)
        else None,
        settle_ms=anchor.distribution(
            [r["response"].get("settle_ms") for r in rows if r["response"]]
        ),
        residual_mm=anchor.distribution(
            [r["response"].get("residual_mm") for r in rows if r["response"]]
        ),
        started_ms=duration("first_blend_ms"),
        independent_ms=duration("independent_ms"),
        peak_gap_nm=duration("peak_gap_nm"),
        peak_nm=max(r["meter"]["peak_nm"] for r in rows),
        peak_ratio=max(r["meter"]["peak_ratio"] for r in rows),
        over_ticks=sum(r["meter"]["over_ticks"] for r in rows),
        after_stop_over_ticks=sum(r["post_meter"]["over_ticks"] for r in rows),
        effort_nm2_s=anchor.distribution(
            [r["window"]["integral_nm2_s"] for r in rows if r["window"]]
        ),
        work_j=anchor.distribution(
            [r["window"]["work_abs_j"] for r in rows if r["window"]]
        ),
        extended=sum(r["rise_ticks"] == 900 for r in rows),
        extension_rad=duration("extension_rad"),
        failed_before_stop=sum(
            r["first_failure_ms"] is not None
            and r["first_failure_ms"] <= r["active_ms"]
            for r in rows
        ),
        failed_after_stop=sum(r["loss_after_stop_ms"] is not None for r in rows),
        loss_ms=duration("loss_after_stop_ms"),
        height_loss_500_mm=duration("height_loss_500_mm"),
    )


def comparison(rows, m, n):
    def pair(fn):
        values = [(fn(r[m]), fn(r[n])) for r in rows]
        diff = [round(a - b, 6) for a, b in values if a is not None and b is not None]
        return dict(
            n=len(diff), lower=sum(k < 0 for k in diff), delta=anchor.distribution(diff)
        )

    return dict(
        gained=sum(r[m]["success"] and not r[n]["success"] for r in rows),
        lost=sum(not r[m]["success"] and r[n]["success"] for r in rows),
        recovery_ms=pair(
            lambda r: r["response"].get("settle_ms") if r["response"] else None
        ),
        work_j=pair(lambda r: r["window"]["work_abs_j"] if r["window"] else None),
        effort_nm2_s=pair(
            lambda r: r["window"]["integral_nm2_s"] if r["window"] else None
        ),
        loss_ms=pair(lambda r: r["loss_after_stop_ms"]),
        height_loss_500_mm=pair(lambda r: r["height_loss_500_mm"]),
    )


def aggregate(rows):
    need(
        len(rows) == len({base.prior.key(x) for x in rows}) == 8
        and sum(r["development"] for r in rows) == 2,
        "Unpaired panel",
    )

    def group(part):
        return dict(
            arms={m: counts([r[m] for r in part]) for m in MODES},
            paired={
                m + "_vs_" + n: comparison(part, m, n)
                for m, n in (
                    ("load", "pose"),
                    ("bridge", "load"),
                    ("bridge", "pulse"),
                    ("straight", "bridge"),
                    ("straight", "pulse"),
                )
            },
        )

    return {
        key: dict(
            all=group([r[key] for r in rows]),
            remaining=group([r[key] for r in rows if not r["development"]]),
        )
        for key in h.LOADS
    }


def bind(rows, negative):
    panel = json.loads(h.OUT.read_bytes())["episodes"]
    by_id = {base.prior.key(r): r for r in panel}
    for row in rows:
        need(base.prior.key(row) in by_id, "Unknown or duplicated trial")
        original = by_id.pop(base.prior.key(row))
        need(row["development"] == original["development"], "Cohort label")
        for key in h.LOADS:
            ref = original[key]["pulse"]
            pair = row[key]
            need(set(pair) == set(MODES), "Arm missing")
            for metric in ("csv_sha256", "meter_sha256", "pose_sha256"):
                need(ref[metric] == pair["pulse"][metric], "Original replay changed")
            for mode, trial in pair.items():
                h.h.prefix(trial, ref, 21500)
                handover = trial["end_of_blend_ms"]
                stop = trial["active_ms"]
                measured = trial["meter"]
                need(
                    stop <= 25000
                    and (stop == 22500 if mode == "brake" else True)
                    and measured["ticks"] * 2 + 21500 == stop
                    and trial["post_meter"]["ticks"] * 2 + stop == 27000
                    and trial["independent_ms"] == (stop - handover if handover else 0)
                    and (
                        not handover
                        or 22500 <= handover <= stop
                        and mode not in ("pulse", "brake")
                    )
                    and trial["max_request_ratio"] <= 0.285002
                    and trial["max_ankle_ratio"] <= 0.260002,
                    "Invalid owner or authority",
                )
                recovered = trial["response"]
                if key == "pulse":
                    need(
                        trial["recovered"]
                        == bool(
                            recovered
                            and recovered.get("settle_ms") is not None
                            and recovered["settled_end"]
                        ),
                        "Recovery mismatch",
                    )
                else:
                    need(
                        recovered is None and trial["recovered"] is None,
                        "Unexpected disturbance",
                    )
                need(
                    trial["success"]
                    == bool(
                        trial["live"]
                        and trial["sustained"]
                        and stop == 25000
                        and trial["independent_ms"] >= 2000
                        and not measured["over_ticks"]
                        and (key == "quiet" or trial["recovered"])
                    ),
                    "False handover",
                )
            h.h.prefix(pair["brake"], ref, 22500)
            h.h.prefix(pair["straight"], pair["bridge"], 22500)
        for m in MODES:
            h.h.prefix(row["quiet"][m], row["pulse"][m], 23000)
    need(
        not by_id and len(negative) == len(FAULTS) * len(INJECT), "Incomplete controls"
    )
    ref = next(r["pulse"]["bridge"] for r in rows if r["case"].startswith("h6_"))
    for f in FAULTS:
        for when in INJECT:
            trial = negative[f"{f}_{when}"]
            h.h.prefix(trial, ref, when)
            need(
                trial["reason"] == tide.NEGATIVE[f]
                and trial["active_ms"] == when
                and not trial["success"],
                "Failure to latch",
            )


def study(folder, panel):
    rows = []
    for cohort, b, r, prev in panel:
        row = dict(
            cohort=cohort,
            case=r["case"],
            actor=r["actor"],
            development=prev["development"],
        )
        for key, z in h.LOADS.items():
            row[key] = {m: measure(folder, r, m, b, 60, z) for m in MODES}
        rows.append(row)
    negative = {}
    for args in jobs(panel):
        if len(args) == 7:
            f, ms = args[-2:]
            negative[f"{f}_{ms}"] = measure(folder, *args)
    bind(rows, negative)
    return dict(episodes=rows, negative=negative, summary=aggregate(rows))


def sources():
    files = json.loads(h.OUT.read_bytes())["source_sha256"].copy()
    for p in (HERE / "stand.hpp", HERE / "__init__.py", HERE / "__main__.py"):
        files[p.as_posix()] = sha(p)
    return files


def report(data):
    return dict(
        pulse_sha256=PRIOR,
        source_sha256=sources(),
        overlay_sha256=hashlib.sha256(local_override().encode()).hexdigest(),
        shift_sha256=hashlib.sha256(pulse_mode().encode()).hexdigest(),
        protocol=dict(
            step_ms=2,
            states=8,
            development_states=2,
            arms=list(MODES),
            loads=h.LOADS,
            branches=len(MODES) * 16 + len(FAULTS) * len(INJECT),
            capture_ms=200,
            earliest_start_ms=21500,
            blend_ms=1000,
            deadline_ms=25000,
            horizon_ms=27000,
            fault_injections_ms=list(INJECT),
            impulse_ms=[12000, 23000],
            impulse_n=[[36, -48], [45, 60]],
            duration_ms=100,
            scope="Selected Pulse stress states in MuJoCo only. Same eight historical entries and overlapping models, routes and disturbance family. The remaining six were not used for initial implementation checks.",
            criterion="Record a transfer only after the 500-tick blend. Require at least 2 s without Pulse calls, no physical failure before deadline, final 1 s continuous dual support under posture limits, no monitored actuator overruns before stop, and recovery through the end for disturbed trials.",
            outcomes="Original Pulse replay and early damping are controls, never scored as successful handovers. Powered work and effort refer to 22.5 to 25 s if live. Post-stop observation continues to 27 s. Actual motor work is mechanical only.",
            authority="No extension of the original 25 s authority, power still needed after handover. All latches use original damping. No remote rearm or hardware deployment.",
            promote=False,
        ),
        **data,
    )


def verify(doc):
    need(doc["pulse_sha256"] == sha(h.OUT) == PRIOR, "Wrong historical pulse panel")
    need(
        doc["source_sha256"] == sources()
        and all(sha(Path(k)) == v for k, v in sources().items()),
        "Source mismatch",
    )
    rows, negative = doc["episodes"], doc["negative"]
    bind(rows, negative)
    need(
        doc == report(dict(episodes=rows, negative=negative, summary=aggregate(rows))),
        "Summary mismatch",
    )
