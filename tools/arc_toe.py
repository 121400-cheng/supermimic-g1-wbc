"""Measure toe displacement against the first matched Relay alarm on new Arc trajectories."""

from __future__ import annotations

import hashlib
from concurrent.futures import ThreadPoolExecutor
import io
from pathlib import Path

import numpy as np

from tools import eval_arc as ev
from tools import foresight_toe as toe
from tools.servo_stress import require
from tools.step_data import sha, check
from tools.train_step import write_json

FAMILIES = {"adaptive": ("cue", "swing", "arc"), "fixed": ("fixed", "powered")}
REPORT = ev.REVIEW / "toe.json"
PLANT = (
    "packet_seq",
    "policy_seq",
    "applied_seq",
    "send_age_us",
    "stop",
    "left_wall",
    "right_wall",
)
CONTROL = (
    "tick",
    "seq",
    "adaptive",
    "fixed",
    "trigger",
    "enabled",
    "near",
    "leg",
    "stage",
    "skip",
    "eta",
    "fixed_eta",
    "ik",
    "rise",
    "ff",
    "bias",
)


def contact_events(wall):
    """Map integration k to onset k+1, retaining the terminal contact."""
    ticks = np.flatnonzero(wall) + 1
    if not len(ticks):
        return []
    return [
        (int(group[0]), int(group[-1]))
        for group in np.split(ticks, np.flatnonzero(np.diff(ticks) > 20) + 1)
    ]


def nearest_event(events, alarm):
    # The first upcoming event wins even if its lead is too short. A forecast
    # cannot skip a nearer event, including one starting right on this tick.
    event = next((e for e in events if e[0] >= alarm), None)
    if not event or not 20 <= event[0] - alarm <= 60:
        return None
    return event


def window(wall, events, alarm, onset):
    """Use a complete +/-10 ms window before giving credit for an absent onset."""
    complete = len(wall) >= onset + 5
    nearby = any(abs(start - onset) <= 5 for start, _ in events)
    touch = bool(np.any(wall[max(0, onset - 6) : onset + 5]))
    later = next((t for t, _ in events if t >= alarm), None)
    delay = 2 * (later - onset) if later is not None else None
    return dict(
        complete=complete,
        nearby=nearby,
        touch=touch,
        avoided=complete and not nearby,
        contact_free=complete and not touch,
        next_onset_ms=None if later is None else 2 * later,
        offset_ms=delay,
        delayed=complete and not nearby and delay is not None and 10 < delay <= 120,
        advanced=complete and not nearby and delay is not None and delay < -10,
        clear_120ms=len(wall) >= onset + 60 and (later is None or later > onset + 60),
    )


def first(signal):
    require(np.isin(signal, [-1, 0, 1]).all(), "Invalid pulse")
    times = np.flatnonzero(signal >= 0)
    require(np.all(np.diff(times) >= 50), "Alarm cooldown failed")
    return (int(times[0]), int(signal[times[0]])) if times.size else None


def columns(payload, names):
    buf = io.BytesIO(payload)
    header = buf.readline().decode("ascii").strip().split(",")
    data = np.loadtxt(
        buf, delimiter=",", usecols=[header.index(k) for k in names], ndmin=2
    )
    require(np.isfinite(data).all(), "Invalid log entries")
    return dict(zip(names, data.T, strict=True))


def load_trial(root, r):
    def verified(k):
        buf = (root / r[k]).read_bytes()
        require(
            hashlib.sha256(buf).hexdigest() == r[k + "_sha256"], "Trial changed " + r[k]
        )
        return buf

    poses = np.frombuffer(verified("pose"), dtype="<f8").reshape(-1, 37)
    d = columns(verified("diag"), CONTROL)
    p = columns(verified("csv"), PLANT)
    n = r["ticks"]
    require(
        poses.shape == (n + 1, 37)
        and np.isfinite(poses).all()
        and np.allclose(poses[:, 0], np.arange(n + 1) * 0.002, atol=1e-8, rtol=0)
        and np.array_equal(d["tick"], np.arange(n))
        and np.array_equal(p["policy_seq"], d["seq"]),
        "Trace timing mismatch",
    )
    packet = p["packet_seq"]
    require(
        np.all((packet >= 0) & (packet % 1 == 0) & (packet <= np.arange(n) + 1))
        and np.all(np.diff(packet) >= 0),
        "Bad packet sequence",
    )
    good = np.flatnonzero((p["applied_seq"] > 0) & (p["stop"] == 0))
    sent = packet[good].astype(int) - 1
    require(
        np.all(sent >= 0)
        and np.array_equal(p["applied_seq"][good], d["seq"][sent])
        and np.array_equal(p["send_age_us"][good], 2000 * (good - sent)),
        "Wrong packet source",
    )
    wall = (p["left_wall"] > 0, p["right_wall"] > 0)
    return dict(
        ref=r,
        poses=poses,
        d=d,
        good=good,
        sent=sent,
        wall=wall,
        events=[contact_events(w) for w in wall],
    )


def prefix(a, b, alarm):
    t = len(a) if alarm is None else alarm + 1
    require(
        len(a) >= t
        and len(b) >= t
        and (alarm is not None or len(a) == len(b))
        and a[:t].tobytes() == b[:t].tobytes(),
        "Pre-alarm pose divergence",
    )


def first_control(trial, t, side):
    d = trial["d"]
    skip = int(d["skip"][t])
    require(
        skip in (0, 1, 2, 3)
        and d["trigger"][t] == side
        and d["enabled"][t] == 1
        and d["near"][t] == 1,
        "Unexplained first alarm",
    )
    active = (d["stage"] > 0) & (d["leg"] == side)
    require(bool(active[t]) == (skip == 0), "Rejection/stage mismatch")
    # Stop at the first inactive row; never credit a second accepted event.
    ends = np.flatnonzero(~active[t:])
    end = t + int(ends[0]) if len(ends) else len(active)
    command = (d["bias"] > 1e-8) | (d["ff"] > 1e-8)
    src = trial["sent"]
    receipts = trial["good"][(src >= t) & (src < end) & command[src]]
    return dict(
        skip=skip,
        ik_mm=float(d["ik"][t]),
        rise_ms=float(d["rise"][t]),
        requested=bool(command[t:end].any()),
        ff_requested=bool(np.any(d["ff"][t:end] > 1e-8)),
        first_move_ms=2 * int(receipts[0]) if receipts.size else None,
    )


def outcome(trial):
    r = trial["ref"]
    return dict(
        actor=r["actor"],
        passed=r["passed"],
        fall=r["fall"],
        stop=r["stop"],
        end_ms=2 * r["ticks"],
        early_end=r["ticks"] < round(500 * r["duration_s"]),
    )


def compare(mode, trials, measure):
    relay = trials["relay"]
    alert = first(relay["d"][mode])
    r = relay["ref"]
    row = dict(
        mode=mode,
        case=r["case"],
        group=r["group"],
        relay=outcome(relay),
        pulse_ms=None,
        foot=None,
        onset_ms=None,
        span_ms=None,
        short=None,
        reference_mm=None,
        arms={},
    )
    event = None
    if alert:
        t, side = alert
        row.update(
            pulse_ms=2 * t,
            foot=side,
            eta_ms=float(relay["d"]["eta" if mode == "adaptive" else "fixed_eta"][t]),
        )
        event = nearest_event(relay["events"][side], t)
        if event:
            onset, last = event
            span = 2 * (last - onset + 1)
            ref = measure(side, relay["poses"][onset - 1])
            row.update(
                onset_ms=2 * onset,
                span_ms=span,
                short=span <= 10,
                reference_mm=ref.tolist(),
            )
    for arm in FAMILIES[mode]:
        trial = trials[arm]
        d = trial["d"]
        require(
            first(d[mode]) == alert and np.array_equal(d[mode], d["trigger"]),
            "Alarm mismatch",
        )
        prefix(relay["poses"], trial["poses"], alert[0] if alert else None)
        out = outcome(trial)
        out.update(prefix_equal=True, control=None, window=None, before_mm=None)
        if alert:
            out["control"] = first_control(trial, t, side)
        if event:
            out["window"] = window(trial["wall"][side], trial["events"][side], t, onset)
            if onset - 1 < len(trial["poses"]):
                out["before_mm"] = (
                    measure(side, trial["poses"][onset - 1]) - ref
                ).tolist()
        row["arms"][arm] = out
    return row


def geometry_stats(values):
    z = np.asarray(values, float)
    require(np.isfinite(z).all(), "Invalid geometry")
    return dict(
        valid=len(z),
        median_toe_mm=float(np.median(z[:, 0])) if len(z) else None,
        median_sole_mm=float(np.median(z[:, 1])) if len(z) else None,
        median_forward_mm=float(np.median(z[:, 2])) if len(z) else None,
        up=int((z[:, 0] > 0).sum()) if len(z) else 0,
        over_one_mm=int((z[:, 0] >= 1).sum()) if len(z) else 0,
        min_toe_mm=float(z[:, 0].min()) if len(z) else None,
        max_toe_mm=float(z[:, 0].max()) if len(z) else None,
    )


def summarize(rows, arm):
    items = [r["arms"][arm] for r in rows]
    alerted = [x for x in items if x["control"] is not None]
    hits = [x for x in alerted if x["window"] is not None]
    complete = [x for x in hits if x["window"]["complete"]]
    valid = [x for x in hits if x["before_mm"] is not None]
    counts = dict(
        n=len(rows),
        alerts=len(alerted),
        no_alert=len(rows) - len(alerted),
        matched=len(hits),
        short=sum(r["short"] is True for r in rows),
        rejected=sum(x["control"]["skip"] > 0 for x in alerted),
        no_correction=sum(x["control"]["first_move_ms"] is None for x in alerted),
        matched_rejected=sum(x["control"]["skip"] > 0 for x in hits),
        matched_no_correction=sum(x["control"]["first_move_ms"] is None for x in hits),
        matched_no_early_move=sum(
            (
                x["control"]["first_move_ms"] is None
                or x["control"]["first_move_ms"] >= r["onset_ms"] - 2
            )
            for r, x in zip(rows, items, strict=True)
            if x["window"] is not None
        ),
        early_end=sum(x["early_end"] for x in items),
        matched_early_end=sum(x["early_end"] for x in hits),
        missing=len(hits) - len(valid),
        censored=len(hits) - len(complete),
        passed=sum(x["passed"] for x in items),
        matched_passed=sum(x["passed"] for x in hits),
        relay_matched_passed=sum(
            r["relay"]["passed"] for r in rows if r["onset_ms"] is not None
        ),
        gain=sum(
            x["passed"] and not r["relay"]["passed"]
            for r, x in zip(rows, items, strict=True)
            if x["window"] is not None
        ),
        loss=sum(
            not x["passed"] and r["relay"]["passed"]
            for r, x in zip(rows, items, strict=True)
            if x["window"] is not None
        ),
        **{
            field: sum(x["window"][field] for x in complete)
            for field in (
                "nearby",
                "avoided",
                "touch",
                "contact_free",
                "delayed",
                "advanced",
                "clear_120ms",
            )
        },
        **geometry_stats([x["before_mm"] for x in valid]),
    )
    require(
        counts["matched"] == counts["nearby"] + counts["avoided"] + counts["censored"],
        "Wrong coverage",
    )
    return counts


def paired(rows, base, arm):
    pairs = [
        (r["arms"][base], r["arms"][arm]) for r in rows if r["onset_ms"] is not None
    ]
    valid = [
        np.subtract(y["before_mm"], x["before_mm"])
        for x, y in pairs
        if x["before_mm"] is not None and y["before_mm"] is not None
    ]
    windows = [
        (x["window"], y["window"])
        for x, y in pairs
        if x["window"]["complete"] and y["window"]["complete"]
    ]
    return dict(
        reference=base,
        candidate=arm,
        matched=len(pairs),
        missing=len(pairs) - len(valid),
        censored=len(pairs) - len(windows),
        avoided_gain=sum(x["nearby"] and y["avoided"] for x, y in windows),
        avoided_loss=sum(y["nearby"] and x["avoided"] for x, y in windows),
        pass_gain=sum(not x["passed"] and y["passed"] for x, y in pairs),
        pass_loss=sum(x["passed"] and not y["passed"] for x, y in pairs),
        **geometry_stats(valid),
    )


def aggregate(rows):
    stats = {}
    for mode, arms in FAMILIES.items():
        selected = [r for r in rows if r["mode"] == mode]
        stats[mode] = {arm: summarize(selected, arm) for arm in arms}
        stats[mode]["inverse"] = paired(selected, *arms[-2:])
    return stats


def run():
    import mujoco as mj

    root = ev.ROOT
    summary_sha = sha(root / "summary.json")
    data = ev.read(root / "summary.json")
    check(root / "matrix.json", data["matrix_sha256"])
    matrix = ev.read(root / "matrix.json")
    plan = matrix["protocol"]
    require(
        data["complete"]
        and data["actors"] == ev.ACTORS
        and plan["arms"] == list(ev.ARMS)
        and plan["cases"] == ev.matrix()
        and plan["screen"] == ev.SCREEN
        and plan["mujoco"] == mj.__version__,
        "Unverified campaign",
    )
    records = {(r["actor"], r["case"]): r for r in data["episodes"]}
    require(
        len(records) == len(data["episodes"]) == 640
        and set(records) == {(a, c["case"]) for c in plan["cases"] for a in ev.ACTORS},
        "Incomplete Arc matrix",
    )
    cases = [c for c in plan["cases"] if c["group"] not in ("regression", "nongap")]
    require(
        len(cases) == 30 and len({c["course"] for c in cases}) == 5,
        "Wrong route coverage",
    )
    rows = []
    trial_sources = {}
    outcomes = {a: dict(n=0, passed=0, fall=0, stop=0) for a in ev.ARMS}
    with ThreadPoolExecutor(max_workers=4) as pool:
        for course in dict.fromkeys(c["course"] for c in cases):
            scene = matrix["scenes"][course]
            path = root / (course + ".mjb")
            check(path, scene["sha256"])
            model = mj.MjModel.from_binary_path(str(path))
            state = mj.MjData(model)
            geom = [toe.geometry(model, s) for s in range(2)]

            def measure(side, pose):
                return toe.heights(model, state, geom[side], pose)

            for c in cases:
                if c["course"] != course:
                    continue
                for seed in ev.SEEDS:
                    selected = {}
                    for arm in ev.ARMS:
                        r = records[arm + "_" + seed, c["case"]]
                        require(all(r[k] == v for k, v in c.items()), "Wrong case")
                        outcomes[arm]["n"] += 1
                        for flag in ("passed", "fall", "stop"):
                            outcomes[arm][flag] += int(r[flag])
                        if arm in ("predict", "combined"):
                            continue
                        for k in ("csv", "pose", "diag"):
                            require(
                                r[k] == r["actor"] + "/" + r["case"] + ev.FILES[k],
                                "Unexpected input",
                            )
                            trial_sources[r[k]] = r[k + "_sha256"]
                        selected[arm] = pool.submit(load_trial, root, r)
                    trials = {k: v.result() for k, v in selected.items()}
                    for mode in FAMILIES:
                        rows.append(compare(mode, trials, measure))
            print("Measured", course, len(rows), flush=True)
    require(len(rows) == 120 and len(trial_sources) == 1080, "Missing condition")
    check(root / "summary.json", summary_sha)
    check(root / "matrix.json", data["matrix_sha256"])
    stats = aggregate(rows)
    write_json(
        REPORT,
        dict(
            summary_sha256=summary_sha,
            matrix_sha256=data["matrix_sha256"],
            source_sha256=sha(Path(__file__)),
            geometry_sha256=sha(Path(toe.__file__)),
            mujoco=mj.__version__,
            outcomes=outcomes,
            stats=stats,
            rows=rows,
            scope="All 60 new route/chain/seed conditions per alarm family. Eight-arm outcome counts, geometry only on "
            "Relay versus cue/swing/arc (adaptive) and fixed/powered (fixed). Legacy predict/combined can intervene "
            "earlier and are excluded from geometric comparisons. SHA-256 checked all 1080 CSV, diagnostics and pose "
            "files for 360 trajectories against the raw summary. Require identical poses through first send, or entire "
            "trajectory if no alarm. Never skip the first alarm to seek a hit.",
            protocol="Same foot contacts observed at integration end. Merge intervals <=40 ms, short spans <=10 ms inclusive. "
            "Match only the nearest onset on or after the first alarm when lead is 40 to 120 ms inclusive. "
            "Before_mm is trial minus Relay at 2 ms before Relay onset: lowest forward capsule end minus radius, "
            "lowest capsule surface, furthest forward x, all in world mm. Inverse is a paired difference of the "
            "last two arms within each family. All matched samples with a pose count, including rejected, no move or "
            "earlier contact. No imputation for missing geometry or incomplete contact windows.",
            definitions="Rejected and no_correction refer to first alarms; no_correction includes rejected. First move is "
            "the first received nonzero q bias or feedforward from that plan. An active command may start too late "
            "to affect the measured pose. Early end is any shortened rollout. Avoided only means no same-foot onset "
            "in the complete +/-10 ms window. Contact_free requires no contact samples at all there. Delayed means "
            "first same-foot onset after the alarm was more than 10 and at most 120 ms late. No causal claim that a "
            "later event concerns the same physical edge. Final passage is evaluated separately.",
        ),
    )
    for key, items in stats.items():
        for arm, s in items.items():
            print(
                key,
                arm,
                {
                    k: v
                    for k, v in s.items()
                    if k
                    in (
                        "alerts",
                        "matched",
                        "valid",
                        "rejected",
                        "missing",
                        "median_toe_mm",
                        "over_one_mm",
                        "avoided",
                        "delayed",
                        "matched_passed",
                        "pass_gain",
                        "pass_loss",
                    )
                },
            )
    return stats


if __name__ == "__main__":
    run()
