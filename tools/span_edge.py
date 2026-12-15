"""Independent, paired full-foot geometry and post-intervention gait diagnostics for Span."""

from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path

import numpy as np

from tools import arc_edge as edge
from tools import arc_toe as toe
from tools import eval_span as ev
from tools.servo_stress import require
from tools.step_data import check, sha
from tools.train_step import write_json

REPORT = ev.REVIEW / "edge.json"
ARMS = ("arc", "free", "lock", "passive", "span")
PAIRS = (
    ("arc", "free"),
    ("free", "lock"),
    ("passive", "lock"),
    ("lock", "span"),
    ("passive", "span"),
    ("arc", "span"),
)
SKIP = ("accepted", "invalid", "low", "infeasible", "busy", "locked")
POST = 150
GAIT = (
    "pelvis_peak_deg",
    "trunk_peak_deg",
    "pelvis_excursion_deg",
    "lateral_excursion_mm",
    "wall_ms",
    "saturation_ms",
    "saturated_joint_ticks",
    "forward_mm",
)
PLANT = (*toe.PLANT, "t", "pelvis_tilt_deg", "torso_tilt_deg", "saturated")
DIAG = (
    "tick",
    "seq",
    "adaptive",
    "eta",
    "trigger",
    "enabled",
    "near",
    "leg",
    "stage",
    "skip",
    "elapsed",
    "bias",
    "ff",
    "locked",
    "epoch",
    "expected",
    "shortfall",
    "section",
    "station",
    "edge_age",
)


def load_trial(root, r):
    def verified(field):
        content = (root / r[field]).read_bytes()
        require(
            sha256(content).hexdigest() == r[field + "_sha256"], "Changed " + r[field]
        )
        return content

    n = r["ticks"]
    poses = np.frombuffer(verified("pose"), dtype="<f8").reshape(-1, 37)
    d = toe.columns(verified("diag"), DIAG)
    p = toe.columns(verified("csv"), PLANT)
    require(
        poses.shape == (n + 1, 37)
        and np.isfinite(poses).all()
        and np.allclose(poses[:, 0], np.arange(n + 1) * 0.002, atol=1.0e-8, rtol=0)
        and np.allclose(p["t"], poses[1:, 0], atol=1.0e-8, rtol=0)
        and np.array_equal(d["tick"], np.arange(n))
        and np.array_equal(d["seq"], p["policy_seq"]),
        "Invalid trajectory times",
    )
    require(
        np.isin(d["skip"], range(6)).all()
        and np.isin(d["stage"], range(4)).all()
        and np.isin(d["leg"], [-1, 0, 1]).all()
        and np.isin(d["locked"], [0, 1]).all()
        and np.all(
            (d["skip"] != 5)
            | ((d["locked"] == 1) & (d["stage"] == 0) & (d["trigger"] >= 0))
        )
        and np.all((d["bias"] >= 0) & (d["ff"] >= 0))
        and np.isin(p["saturated"], np.arange(30)).all(),
        "Invalid telemetry",
    )
    packet = p["packet_seq"]
    require(
        np.all((packet >= 0) & (packet <= np.arange(n) + 1) & (packet % 1 == 0))
        and np.all(np.diff(packet) >= 0),
        "Invalid packet sequence",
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
        p=p,
        good=good,
        sent=sent,
        wall=wall,
        events=[toe.contact_events(w) for w in wall],
    )


def control(trial, t, side):
    """Credit only the plan started at this alert, including late packet receipt."""
    d = trial["d"]
    skip = int(d["skip"][t])
    require(d["trigger"][t] == side and 0 <= skip < len(SKIP), "Unexpected trigger")
    result = dict(
        skip=skip,
        reason=SKIP[skip],
        requested=False,
        first_rx_ms=None,
        first_ff_ms=None,
        planner={
            k: float(d[k][t])
            for k in ("expected", "shortfall", "section", "station", "edge_age")
        }
        if d["epoch"][t] > 0
        else None,
    )
    if skip:
        return result
    active = (d["stage"] > 0) & (d["leg"] == side)
    require(
        active[t]
        and d["elapsed"][t] == 0
        and d["enabled"][t] == 1
        and d["near"][t] == 1,
        "Invalid plan start",
    )
    next_start = np.flatnonzero((~active[t + 1 :]) | (d["elapsed"][t + 1 :] == 0))
    end = t + 1 + int(next_start[0]) if len(next_start) else len(active)
    command = (d["bias"] > 0) | (d["ff"] > 0)
    sent = trial["sent"]
    valid = (sent >= t) & (sent < end)

    def receipt(signal):
        rx = trial["good"][valid & signal[sent]]
        return 2 * int(rx[0]) if rx.size else None

    result.update(
        requested=bool(command[t:end].any()),
        first_rx_ms=receipt(command),
        first_ff_ms=receipt(d["ff"] > 0),
    )
    return result


def window(wall, events, alert, onset):
    row = toe.window(wall, events, alert, onset)
    # A strict clearance also rules out a continuing contact and an earlier
    # touch. Integration k contributes to physical time k+1.
    row["complete_120ms"] = len(wall) >= onset + 60
    row["clear_since_alert_120ms"] = (
        row["complete_120ms"] and not wall[max(0, alert - 1) : onset + 60].any().item()
    )
    return row


def gait(trial, t):
    """Exactly 150 integrations after the control decision at t, with censoring."""
    poses = trial["poses"]
    end = min(t + POST, len(poses) - 1)
    require(0 <= t <= end, "Bad intervention time")
    row = dict(start_ms=t * 2, observed_ms=(end - t) * 2, complete=end - t == POST)
    if not row["complete"]:
        return row
    z = poses[t : end + 1]
    q = z[:, 4:8]
    length = np.linalg.norm(q, axis=1)
    require(np.all(np.abs(length - 1.0) < 0.001), "Nonunit pelvis quaternion")
    q = q / length[:, None]
    excursion = np.rad2deg(2 * np.arccos(np.clip(np.abs(q @ q[0]), 0, 1)))
    p = trial["p"]
    interval = slice(t, end)
    sat = p["saturated"][interval]
    row.update(
        pelvis_peak_deg=float(np.max(p["pelvis_tilt_deg"][interval])),
        trunk_peak_deg=float(np.max(p["torso_tilt_deg"][interval])),
        pelvis_excursion_deg=float(excursion.max()),
        lateral_excursion_mm=float(1000 * np.abs(z[:, 2] - z[0, 2]).max()),
        forward_mm=float(1000 * (z[-1, 1] - z[0, 1])),
        wall_ms=int((trial["wall"][0] | trial["wall"][1])[interval].sum()) * 2,
        saturation_ms=int((sat > 0).sum()) * 2,
        saturated_joint_ticks=int(sat.sum()),
    )
    return row


def plane_location(rear, front, r, x):
    """Whether the whole capsule envelope is before, after, or spans the plane."""
    if (np.maximum(rear[:, 0], front[:, 0]) + r).max() < x:
        return "before"
    if (np.minimum(rear[:, 0], front[:, 0]) - r).min() > x:
        return "past"
    return "between"


def section(m, d, ids, poses, onset, ref):
    """Evaluate at exactly 2 ms before the reference onset, at its face."""
    if len(poses) <= onset - 1:
        return dict(status="early_end")
    if not ref:
        return dict(status="missing_face")
    if not ref["single_face"]:
        return dict(status="ambiguous_face")
    face = ref["deepest"]
    pose = poses[onset - 1]
    row = edge.clearance(m, d, ids, pose, face)
    rear, front, radii, _, _ = edge.segments(m, d, ids)
    x, top, _, _ = edge.edge(m, d, face["deck"], face["sign"])
    row["heel_mm"] = float(1000 * (np.min(rear[:, 2] - radii) - top))
    row["mid_mm"] = float(
        1000 * (np.min((rear[:, 2] + front[:, 2]) * 0.5 - radii) - top)
    )
    row["status"] = (
        "intersect"
        if row["edge_mm"] is not None
        else plane_location(rear, front, radii, x)
    )
    return row


def contact(m, d, ids, poses, t):
    if t is None:
        return None
    entries = edge.candidates(m, d, ids, poses[t])
    if not entries:
        return None
    return dict(
        onset_ms=2 * t,
        deepest=entries[0],
        n=len(entries),
        regions=sorted({x["region"] for x in entries}),
        single_face=len({(e["deck"], e["sign"]) for e in entries}) == 1,
    )


def same_edge(a, b):
    if not a or not b or not a["single_face"] or not b["single_face"]:
        return None
    return all(a["deepest"][k] == b["deepest"][k] for k in ("deck", "sign"))


def first_block(trials):
    """The first refusal unique to the same-edge lock, even when free also declines."""
    free, lock = trials["free"], trials["lock"]
    indices = np.flatnonzero(lock["d"]["skip"] == 5)
    t = int(indices[0]) if len(indices) else None
    toe.prefix(free["poses"], lock["poses"], t)
    if t is None:
        require(
            np.array_equal(free["d"]["adaptive"], lock["d"]["adaptive"]),
            "Different lock cues",
        )
        return None
    side = int(lock["d"]["trigger"][t])
    prev = np.flatnonzero(
        (lock["d"]["stage"][:t] > 0) & (lock["d"]["elapsed"][:t] == 0)
    )
    epoch = int(lock["d"]["epoch"][t])
    require(
        side in (0, 1)
        and epoch > 0
        and lock["d"]["locked"][t] == 1
        and len(prev) > 0
        and lock["d"]["epoch"][prev[-1]] == epoch
        and free["d"]["trigger"][t] == side
        and np.array_equal(
            free["d"]["adaptive"][: t + 1], lock["d"]["adaptive"][: t + 1]
        ),
        "Different lock cues",
    )
    a = control(free, t, side)
    return dict(
        pulse_ms=2 * t,
        foot=side,
        epoch=epoch,
        previous_start_ms=2 * int(prev[-1]),
        previous_foot=int(lock["d"]["leg"][prev[-1]]),
        free_control=a,
        prefix_equal=True,
        free=gait(free, t),
        lock=gait(lock, t),
    )


def compare(m, d, ids, trials):
    base = trials["relay"]
    r = base["ref"]
    alert = toe.first(base["d"]["adaptive"])
    t, side = alert or (None, None)
    event = toe.nearest_event(base["events"][side], t) if alert else None
    row = dict(
        case=r["case"],
        group=r["group"],
        seed=r["actor"][-2:],
        foot=side,
        pulse_ms=2 * t if alert else None,
        onset_ms=None,
        short=None,
        arms={},
        repeat=first_block(trials),
    )
    ref = None
    if event:
        onset, last = event
        ref = contact(m, d, ids[side], base["poses"], onset)
        row.update(onset_ms=2 * onset, short=(last - onset + 1) <= 5)
    for arm, trial in trials.items():
        out = toe.outcome(trial)
        sig = trial["d"]["adaptive"]
        require(
            toe.first(sig) == alert
            and np.array_equal(
                sig[: t + 1 if alert else None],
                base["d"]["adaptive"][: t + 1 if alert else None],
            ),
            "Different first warning",
        )
        toe.prefix(base["poses"], trial["poses"], t)
        if arm != "relay":
            require(
                np.array_equal(sig, trial["d"]["trigger"]), "Unmatched adaptive trigger"
            )
        out.update(
            prefix_equal=True,
            blocks=int(np.count_nonzero(trial["d"]["skip"] == 5)),
            control=None,
            window=None,
            section=None,
            contact=None,
            same_edge=None,
            gait=None,
        )
        if alert:
            out["gait"] = gait(trial, t)
            if arm != "relay":
                out["control"] = control(trial, t, side)
                require(out["control"]["skip"] != 5, "Lock at first alert")
        if event:
            out["window"] = window(trial["wall"][side], trial["events"][side], t, onset)
            out["section"] = section(m, d, ids[side], trial["poses"], onset, ref)
            own = out["window"]["next_onset_ms"]
            if own is not None:
                out["contact"] = (
                    ref
                    if arm == "relay"
                    else contact(m, d, ids[side], trial["poses"], own // 2)
                )
                out["same_edge"] = same_edge(ref, out["contact"])
        row["arms"][arm] = out
    return row


def matched(rows):
    return [r for r in rows if r["onset_ms"] is not None]


def region_stats(items):
    contacts = [x["contact"] for x in items if x["contact"]]
    return dict(
        located=len(contacts),
        unlocated=sum(
            x["window"]["next_onset_ms"] is not None and not x["contact"] for x in items
        ),
        mixed=sum(len(c["regions"]) > 1 for c in contacts),
        deepest={
            k: sum(c["deepest"]["region"] == k for c in contacts) for k in edge.ZONES
        },
        unambiguous={k: sum(c["regions"] == [k] for c in contacts) for k in edge.ZONES},
    )


def summarize(rows, arm):
    items = [r["arms"][arm] for r in rows]
    warned = [r["arms"][arm] for r in rows if r["pulse_ms"] is not None]
    valid = [r["arms"][arm] for r in matched(rows)]
    gated = [x["control"] for x in valid if x["control"]]
    complete = [x for x in valid if x["window"]["complete"]]
    long = [x for x in valid if x["window"]["complete_120ms"]]
    section = [x["section"] for x in valid if "edge_mm" in x["section"]]
    gaps = edge.gaps(section)
    # Non-intersection also includes an entire foot beyond the plane.
    gaps["nonintersect"] = gaps.pop("not_reached_x")
    masks = ("nearby", "avoided", "touch", "contact_free", "advanced", "delayed")
    result = dict(
        n=len(items),
        alerts=len(warned),
        no_alert=len(items) - len(warned),
        unmatched=len(warned) - len(valid),
        matched=len(valid),
        passed=sum(x["passed"] for x in items),
        early_end=sum(x["early_end"] for x in items),
        matched_early_end=sum(x["early_end"] for x in valid),
        matched_passed=sum(x["passed"] for x in valid),
        first_rejected=sum(
            x["control"] is not None and x["control"]["skip"] > 0 for x in warned
        ),
        matched_decisions={
            name: sum(x["reason"] == name for x in gated) for name in SKIP
        },
        matched_rejected=sum(x["skip"] > 0 for x in gated),
        matched_no_rx=sum(x["first_rx_ms"] is None for x in gated),
        matched_accepted_no_rx=sum(
            x["first_rx_ms"] is None and x["skip"] == 0 for x in gated
        ),
        blocks=sum(x["blocks"] for x in items),
        matched_early_rx=sum(
            x["first_rx_ms"] is not None and x["first_rx_ms"] < r["onset_ms"] - 2
            for r, x in zip(matched(rows), gated, strict=True)
        )
        if arm != "relay"
        else 0,
        section_status={
            s: sum(x["section"]["status"] == s for x in valid)
            for s in (
                "intersect",
                "before",
                "past",
                "between",
                "early_end",
                "ambiguous_face",
                "missing_face",
            )
        },
        paired_time_sections=gaps,
        complete=len(complete),
        censored=len(valid) - len(complete),
        **{k: sum(x["window"][k] for x in complete) for k in masks},
        complete_120=len(long),
        censored_120=len(valid) - len(long),
        clear_120ms=sum(x["window"]["clear_120ms"] for x in long),
        clear_since_alert_120ms=sum(
            x["window"]["clear_since_alert_120ms"] for x in long
        ),
        no_later_onset=sum(x["window"]["next_onset_ms"] is None for x in valid),
        same_edge=sum(x["same_edge"] is True for x in valid),
        contacts=region_stats(valid),
        nearby_contacts=region_stats([x for x in complete if x["window"]["nearby"]]),
    )
    require(
        result["matched"] == sum(result["section_status"].values())
        and result["complete"]
        == result["nearby"] + result["avoided"]
        == result["touch"] + result["contact_free"]
        and (arm == "relay" or sum(result["matched_decisions"].values()) == len(valid)),
        "Wrong event coverage",
    )
    return result


def gait_pairs(items):
    usable = [(a, b) for a, b in items if a["complete"] and b["complete"]]
    result = dict(n=len(items), paired=len(usable), censored=len(items) - len(usable))
    for field in GAIT:
        a = [x[field] for x, _ in usable]
        b = [x[field] for _, x in usable]
        delta = [y - x for x, y in zip(a, b, strict=True)]
        result[field] = dict(
            median=[edge.median(a), edge.median(b)],
            median_delta=edge.median(delta),
            greater=sum(v > 1e-7 for v in delta),
            smaller=sum(v < -1e-7 for v in delta),
        )
        if field in ("wall_ms", "saturation_ms", "saturated_joint_ticks"):
            result[field]["total"] = [sum(a), sum(b)]
    return result


def pair(rows, base, arm):
    hits = matched(rows)
    pairs = [(r["arms"][base], r["arms"][arm]) for r in hits]
    paired = [
        (x["section"], y["section"])
        for x, y in pairs
        if x["section"]["status"] == y["section"]["status"] == "intersect"
    ]
    complete = [
        (x["window"], y["window"])
        for x, y in pairs
        if x["window"]["complete"] and y["window"]["complete"]
    ]
    full = [(x, y) for x, y in complete if x["complete_120ms"] and y["complete_120ms"]]
    gains = [y["edge_mm"] - x["edge_mm"] for x, y in paired]
    result = dict(
        reference=base,
        candidate=arm,
        n=len(pairs),
        paired_edge_count=len(paired),
        missing=len(pairs) - len(paired),
        median_delta_edge_mm=edge.median(gains),
        higher=sum(d > 1e-7 for d in gains),
        lower=sum(d < -1e-7 for d in gains),
        over_one_mm=sum(d >= 1.0 for d in gains),
        below=[
            sum(x["edge_mm"] < 0 for x, _ in paired),
            sum(y["edge_mm"] < 0 for _, y in paired),
        ],
        complete=len(complete),
        censored=len(pairs) - len(complete),
        complete_120=len(full),
        censored_120=len(pairs) - len(full),
        pass_gain=sum(not x["passed"] and y["passed"] for x, y in pairs),
        pass_loss=sum(x["passed"] and not y["passed"] for x, y in pairs),
        gait=gait_pairs([(x["gait"], y["gait"]) for x, y in pairs]),
    )
    for field in ("heel_mm", "mid_mm", "toe_mm", "sole_mm"):
        height = [
            y["section"][field] - x["section"][field]
            for x, y in pairs
            if field in x["section"] and field in y["section"]
        ]
        result[field] = dict(n=len(height), median_delta=edge.median(height))
    for field, key, subset in (
        ("avoided", "avoided", complete),
        ("contact_free", "contact_free", complete),
        ("clear_120", "clear_since_alert_120ms", full),
    ):
        result[field + "_gain"] = sum(not x[key] and y[key] for x, y in subset)
        result[field + "_loss"] = sum(x[key] and not y[key] for x, y in subset)
    return result


def repeat_stats(rows):
    pairs = [r for r in rows if r["repeat"]]
    received = [
        r for r in pairs if r["repeat"]["free_control"]["first_rx_ms"] is not None
    ]

    def windows(selection):
        return gait_pairs(
            [(r["repeat"]["free"], r["repeat"]["lock"]) for r in selection]
        )

    return dict(
        reference="free",
        candidate="lock",
        n=len(rows),
        first_lock=len(pairs),
        no_lock=len(rows) - len(pairs),
        blocks=sum(r["arms"]["lock"]["blocks"] for r in rows),
        same_foot=sum(
            r["repeat"]["foot"] == r["repeat"]["previous_foot"] for r in pairs
        ),
        free_accepted=sum(r["repeat"]["free_control"]["skip"] == 0 for r in pairs),
        free_received=len(received),
        gain=sum(
            not r["arms"]["free"]["passed"] and r["arms"]["lock"]["passed"]
            for r in pairs
        ),
        loss=sum(
            r["arms"]["free"]["passed"] and not r["arms"]["lock"]["passed"]
            for r in pairs
        ),
        early_end=[
            sum(r["arms"][a]["early_end"] for r in pairs) for a in ("free", "lock")
        ],
        gait=windows(pairs),
        received_gait=windows(received),
    )


def sensitivity(rows):
    """Inspect region differences and route dependence without changing the screen."""

    def compact(items):
        def one(ref):
            p = pair(items, ref, "span")
            return {
                k: p[k]
                for k in (
                    "n",
                    "paired_edge_count",
                    "median_delta_edge_mm",
                    "higher",
                    "lower",
                    "complete",
                    "avoided_gain",
                    "avoided_loss",
                    "contact_free_gain",
                    "contact_free_loss",
                )
            }

        return dict(
            n=len(items),
            matched=len(matched(items)),
            span_vs_relay=one("relay"),
            span_vs_arc=one("arc"),
        )

    def region(row):
        contact = row["arms"]["relay"]["contact"]
        return contact["deepest"]["region"] if contact else "unlocated"

    def course(row):
        return row["case"].rsplit("_v", 1)[0]

    courses = sorted({course(r) for r in rows})
    return dict(
        by_region={
            k: compact([r for r in matched(rows) if region(r) == k])
            for k in (*edge.ZONES, "unlocated")
        },
        by_course={
            name: compact([r for r in rows if course(r) == name]) for name in courses
        },
        without_course={
            name: compact([r for r in rows if course(r) != name]) for name in courses
        },
    )


def aggregate(rows):
    hits = matched(rows)
    return dict(
        n=len(rows),
        matched=len(hits),
        short=sum(r["short"] is True for r in rows),
        arms={k: summarize(rows, k) for k in ("relay", *ARMS)},
        pairs={
            b + "_vs_" + a: pair(rows, a, b)
            for a, b in (*PAIRS, *(("relay", k) for k in ARMS))
        },
        repeat=repeat_stats(rows),
        sensitivity=sensitivity(rows),
    )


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
        and plan["arms"] == ["relay", *ARMS]
        and plan["cases"] == ev.matrix()
        and plan["screen"] == ev.SCREEN
        and plan["mujoco"] == mj.__version__,
        "Changed campaign",
    )
    records = {(r["actor"], r["case"]): r for r in data["episodes"]}
    require(
        len(records) == len(data["episodes"]) == 480
        and set(records) == {(a, c["case"]) for c in plan["cases"] for a in ev.ACTORS},
        "Incomplete sample",
    )
    cases = [c for c in plan["cases"] if c["group"] not in ("regression", "nongap")]
    require(
        len(cases) == 30 and len({c["course"] for c in cases}) == 5,
        "Wrong route coverage",
    )
    rows = []
    observed = set()
    with ThreadPoolExecutor(max_workers=4) as pool:
        for course in dict.fromkeys(c["course"] for c in cases):
            path = root / (course + ".mjb")
            check(path, matrix["scenes"][course]["sha256"])
            m = mj.MjModel.from_binary_path(str(path))
            d = mj.MjData(m)
            ids = [toe.toe.geometry(m, side) for side in range(2)]
            for c in cases:
                if c["course"] != course:
                    continue
                for seed in ev.SEEDS:
                    pending = {}
                    for arm in ev.ARMS:
                        source = records[arm + "_" + seed, c["case"]]
                        require(
                            all(source[k] == v for k, v in c.items()), "Wrong trial row"
                        )
                        for k in ("csv", "pose", "diag"):
                            require(
                                source[k]
                                == source["actor"] + "/" + c["case"] + ev.FILES[k],
                                "Invalid path",
                            )
                            observed.add(source[k])
                        pending[arm] = pool.submit(load_trial, root, source)
                    trials = {a: f.result() for a, f in pending.items()}
                    rows.append(compare(m, d, ids, trials))
            print(course, len(rows), flush=True)
    require(len(rows) == 60 and len(observed) == 1080, "Missing coverage")
    check(root / "summary.json", summary_sha)
    check(root / "matrix.json", data["matrix_sha256"])
    stats = aggregate(rows)
    write_json(
        REPORT,
        dict(
            summary_sha256=summary_sha,
            matrix_sha256=data["matrix_sha256"],
            source_sha256=sha(Path(__file__)),
            dependencies={
                Path(mod.__file__).name: sha(Path(mod.__file__))
                for mod in (edge, toe, toe.toe)
            },
            mujoco=mj.__version__,
            verified_files=len(observed),
            stats=stats,
            rows=rows,
            sensitivity="Descriptive subgroups by deepest reference contact and by course. Without-course rows omit "
            "all seeds and chains for one course at a time. These are not independent samples or additional screen gates.",
            scope="60 new route, chain and seed combinations only. Each uses the first Relay adaptive alarm, with bitwise "
            "identical poses and alarms in every arm up to the sender tick or the full no-alarm episode. No replacement of misses. "
            "Closest same-foot physical onset at or after that alert must have a sender lead of 40..120 ms. "
            "Same-foot gaps <=40 ms merge. Historical and non-gap cases excluded.",
            geometry="At 2 ms before the Relay onset compare all seven full capsule sections at the same vertical deck plane "
            "and physical time. Missing or multiple reference faces and early terminations are censored. No capsule spanning "
            "the edge is not counted as vertical clearance. Positive millimetres mean above the deck top. "
            "Heel, middle and toe heights use the rear, mid and front stations of all seven segments. Regions use the deepest "
            "geometric candidate at each arm's first own onset and the normalized full-foot axis. Saved qpos and the sign "
            "of the wall normal do not reconstruct load sharing or identify the force-carrying capsule.",
            windows="Integration k produces the observation at k+1. Nearby counts onsets in +/-10 ms, touch counts any "
            "same-foot contact sample there. Delayed is a next onset 12..120 ms later without a nearby onset. "
            "Clear since alert requires continuous same-foot absence through reference +120 ms. Only complete pairs earn credit.",
            repeat="Compare free to lock from their first matched cue suppressed by skip=5, including refused alternatives. "
            "Require identical poses through suppression or entire episodes if there is none. Received subset requires a "
            "nonzero free bias or feedforward packet from that single plan. This is not isolation from later interventions.",
            gait="After a matched alert or suppression, use 150 completed integrations, excluding truncated pairs. "
            "Angles are absolute peak tilt and largest pelvis quaternion rotation since the cue. Wall and saturation durations "
            "are the union over feet and joints. Pairs and totals are [reference,candidate]. Deltas are candidate minus reference.",
        ),
    )
    print(
        "Matched", stats["matched"], "first suppressions", stats["repeat"]["first_lock"]
    )


if __name__ == "__main__":
    run()
