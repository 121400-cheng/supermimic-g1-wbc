"""Temporal attribution of first-plan interventions and the next support transfer."""

from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from statistics import median

import numpy as np
from tools import eval_tempo as ev, landing_contact as previous
from tools.arc_toe import columns, prefix
from tools.landing_contact import onset, packet_counts, paired, PHYSICAL, window
from tools.servo_stress import require
from tools.step_data import check, sha
from tools.train_step import write_json

OUT = ev.REVIEW / "tempo.json"
PAIRS = (
    ("guard", "landing"),
    ("smooth", "landing"),
    ("blend", "guard"),
    ("blend", "smooth"),
    ("pace", "guard"),
    ("tempo", "pace"),
    ("tempo", "blend"),
    ("tempo", "guard"),
    ("tempo", "landing"),
    ("guard", "tide"),
    ("tempo", "tide"),
    ("landing", "balance"),
)
DIAG = (
    previous.DIAG
    + "ordinal held constrained progress slow pair_p vx600 dx900 next_risk fore_mm elapsed".split()
)
OBS = previous.OBS + ["vx_heading"]
COUNTS = "plans retries held constrained weighted sent received active_ms saturated_ms cap_ms inverse_ticks delay_sum_ms delay_abs_ms passed clean_pass fall stop".split()
PEAKS = ("bias", "ff", "stance", "waist")
MOTION = previous.METRICS + ("speed_mps",)
SIDES = ("left_support_fz", "right_support_fz")
NEW = ev.ARMS[4:]


def load(r):
    def data(k):
        buf = (ev.ROOT / r[k]).read_bytes()
        require(sha256(buf).hexdigest() == r[k + "_sha256"], "Changed " + k)
        return buf

    p = columns(data("csv"), OBS)
    d = columns(data("diag"), DIAG)
    pose = np.frombuffer(data("pose"), "<f8").reshape(-1, 37)
    require(
        len(p["x"]) == len(pose) - 1 == r["ticks"]
        and np.array_equal(d["tick"], np.arange(r["ticks"])),
        "Clock mismatch",
    )
    return p, d, pose


def validate(d, arm):
    fired = d["trigger"] >= 0
    accept = fired & (d["skip"] == 0)
    active = d["stage"] != 0
    held = d["held"] != 0
    limited = d["constrained"] != 0
    retry = d["retry"] != 0
    if arm in NEW or arm in ("balance", "landing"):
        require(
            np.all(
                ~retry
                | (
                    fired
                    & (d["gate"] == 2)
                    & (d["adaptive"] == d["trigger"])
                    & (d["eta"] - d["actuator_ms"] >= 45.999)
                )
            )
            and np.all(~fired | (d["gate"] == 1) | retry)
            and not np.any(accept & (d["locked"] != 0))
            and np.array_equal(d["actuator_ms"], d["used_ms"])
            and np.array_equal(accept, active & (d["elapsed"] == 0)),
            "Admission or timing changed",
        )
    for k in ("progress", "slow", "pair_p", "next_risk", "hazard", "caution"):
        require(np.all((d[k] >= 0) & (d[k] <= 1)), "Invalid forecast " + k)
    require(
        arm in ("pace", "tempo") or not np.any(d["progress"]),
        "Unexpected progress cost",
    )
    if arm in NEW:
        count = np.cumsum(accept)
        require(np.array_equal(count * active, d["ordinal"]), "Wrong plan boundary")
        first = accept & (count == 1)
        high = (
            (np.abs(d["drift_mm"]) >= 60)
            | (d["tilt_rad"] >= 0.24)
            | (d["hazard"] >= 0.20)
        )
        bypass = arm != "smooth" and np.any(first & (d["fore_mm"] < 0) & high)
        require(
            np.array_equal(held, active & (count == 1) & bypass),
            "Unlatched first swing",
        )
        require(
            np.array_equal(
                limited, active & ~held & (arm in ("smooth", "blend", "tempo"))
            ),
            "Wrong gain schedule",
        )
        require(
            np.array_equal(d["compensated"] > 0, active & ~held),
            "Compensation mismatch",
        )
    else:
        require(not (held | limited).any(), "Reference mode contaminated")
    return accept


def describe(r, p, d):
    a = r["actor"][:-3]
    ok = validate(d, a)
    first = np.flatnonzero(ok)
    v = {k: r[k] for k in (*previous.KEYS, *ev.HASHES.values())}
    v.update(
        packet_counts(p, d),
        plans=len(first),
        retries=int(d["retry"][ok].sum()),
        held=int(d["held"][ok].sum()),
        constrained=int(d["constrained"][ok].sum()),
        weighted=int((d["progress"][ok] > 0).sum()),
        saturated_ms=2 * int((p["saturated"] > 0).sum()),
        cap_ms=2 * int((d["ff"] >= 3.99999).sum()),
        inverse_ticks=int(d["compensated"].sum()),
        **{k: float(d[k].max()) for k in PEAKS},
    )
    v["first_ms"] = 2 * int(first[0]) if len(first) else None
    return v


def transfer(force, touch):
    """Strictly later fresh onset. Confirmation must fit in the 600 ms window."""
    if touch is None:
        return None
    n = ev.SCREEN["second_contact_ms"] // 2
    if touch + n >= len(force):
        return None
    loaded = force[touch : touch + n + 1] >= ev.SCREEN["support_n"]
    width = ev.SCREEN["consecutive_ticks"]
    for j in range(1, len(loaded) - width + 1):
        if not loaded[j - 1] and loaded[j : j + width].all():
            return 2 * j
    return 0


def measure(p, touch):
    if touch is None:
        return None
    ms = ev.SCREEN["post_window_ms"]
    result = window(p, touch, ms)
    if result is not None:
        end = touch + ms // 2
        result["speed_mps"] = round(
            float(np.mean(p["vx_heading"][end - 49 : end + 1])), 5
        )
    return result


def difference(data, a, b):
    _, x, pa = data[a]
    _, y, pb = data[b]
    n = min(len(pa), len(pb)) - 1
    # A changed mode is observable before a changed torque. Peak FF alone is not a vector comparison.
    change = np.flatnonzero(
        np.logical_or.reduce(
            [
                x[k][:n] != y[k][:n]
                for k in (
                    "candidate",
                    "bias",
                    "ff",
                    "stage",
                    "stance",
                    "waist",
                    "compensated",
                    "constrained",
                )
            ]
        )
    )
    t = int(change[0]) if change.size else None
    prefix(pa, pb, t)
    if t is None:
        return None
    altered = np.flatnonzero(
        np.any(pa[: n + 1].view(np.uint64) != pb[: n + 1].view(np.uint64), axis=1)
    )
    return dict(sender_ms=2 * t, pose_ms=int(altered[0]) * 2 if altered.size else None)


def event(arg):
    case, seed, rows = arg
    data = {a: load(r) for a, r in rows.items()}
    scores = {a: describe(rows[a], p, d) for a, (p, d, _) in data.items()}
    ref, alarm, poses = data["relay"]
    alarms = np.flatnonzero(alarm["adaptive"] >= 0)
    r = dict(
        case=case,
        seed=seed,
        group=rows["relay"]["group"],
        arms=scores,
        contact=None,
        divergence={a + "_vs_" + b: difference(data, a, b) for a, b in PAIRS[:9]},
    )
    if not alarms.size:
        return r
    t = int(alarms[0])
    foot = int(alarm["adaptive"][t])
    touch = onset(ref[SIDES[foot]], t)
    e = r["contact"] = dict(
        alarm_ms=2 * t, foot=foot, eta_ms=float(alarm["eta"][t]), arms={}
    )
    for a, (p, d, pose) in data.items():
        if a not in ("relay", "tide"):
            prefix(poses, pose, t)
        own = onset(p[SIDES[foot]], t)
        starts = np.flatnonzero((d["trigger"] >= 0) & (d["skip"] == 0))
        signals = (
            {
                k: float(d[k][starts[0]])
                for k in "fore_mm drift_mm tilt_rad hazard slow pair_p progress vx600 next_risk dx900 held constrained".split()
            }
            if starts.size
            else None
        )
        e["arms"][a] = dict(
            first=signals,
            reference=measure(p, touch),
            actual=measure(p, own),
            touch_ms=2 * (own + 1) if own is not None else None,
            transfer_ms=transfer(p[SIDES[1 - foot]], own),
        )
    return r


def motion(rows, a, b, clock):
    pts = []
    for r in rows:
        e = r["contact"]
        if e and e["arms"]["relay"]["touch_ms"] is not None:
            x, y = (e["arms"][k][clock] for k in (a, b))
            if x and y:
                pts.append((x, y))

    def dist(k):
        values = [round(x[k] - y[k], 5) for x, y in pts]
        return dict(
            median=round(median(values), 5) if values else None,
            positive=sum(v > 0 for v in values),
            negative=sum(v < 0 for v in values),
        )

    return dict(n=len(pts), **{k: dist(k) for k in MOTION})


def totals(rows, a):
    items = [r["arms"][a] for r in rows]
    t = [r["contact"]["arms"][a] for r in rows if r["contact"]]
    observed = [j["transfer_ms"] for j in t if j["transfer_ms"] is not None]
    valid = [x for x in observed if x > 0]
    return dict(
        n=len(items),
        **{k: sum(r[k] for r in items) for k in COUNTS},
        **{k: max(r[k] for r in items) for k in PEAKS},
        alarms=len(t),
        touches=sum(j["touch_ms"] is not None for j in t),
        complete=len(observed),
        transfers=len(valid),
        transfer_ms=median(valid) if valid else None,
    )


def aggregate(rows, cases):
    ix = {c["case"]: c for c in cases}
    require(
        len(ix) == len(cases) == 35
        and len(rows) == 70
        and {(r["case"], r["seed"]) for r in rows}
        == {(c, s) for c in ix for s in ev.SEEDS},
        "Pair coverage",
    )
    for r in rows:
        c = ix[r["case"]]
        require(c["group"] == r["group"] and set(r["arms"]) == set(ev.ARMS), "Arm set")
        for a, v in r["arms"].items():
            require(
                v["actor"] == a + "_" + r["seed"]
                and all(v[k] == c[k] for k in ("group", "case", "course"))
                and not (v["passed"] and (v["fall"] or v["stop"]))
                and v["clean_pass"] == (v["passed"] and not (v["wall"] or v["pit"]))
                and 0 <= v["received"] <= v["sent"] <= v["ticks"]
                and 0 <= v["held"] <= min(1, v["plans"])
                and v["held"] + v["constrained"] <= v["plans"],
                "Trial mismatch",
            )
        for pair, when in r["divergence"].items():
            a, b = pair.split("_vs_")
            if when is None:
                require(
                    r["arms"][a]["pose_sha256"] == r["arms"][b]["pose_sha256"],
                    "Unattributed pose change",
                )
            elif when["pose_ms"] is not None:
                require(when["pose_ms"] > when["sender_ms"], "Acausal response")
    out = {}
    target = [r for r in rows if r["group"] in ev.GROUPS]
    for g in ("gaps", *ev.GROUPS, "nongap", "regression", *ev.SEEDS):
        block = (
            target
            if g == "gaps"
            else [r for r in target if r["seed"] == g]
            if g in ev.SEEDS
            else [r for r in rows if r["group"] == g]
        )
        out[g] = dict(
            arms={a: totals(block, a) for a in ev.ARMS},
            pairs={a + "_vs_" + b: paired(block, a, b) for a, b in PAIRS},
        )
    out["motion"] = {
        clock: {a + "_vs_" + b: motion(target, a, b, clock) for a, b in PAIRS}
        for clock in ("reference", "actual")
    }
    return out


def decide(rows, stats, a):
    goal = ev.SCREEN
    gates = {}
    for b in goal["comparators"]:
        for g in ("gaps", "stress"):
            x, y = (stats[g]["arms"][k] for k in (a, b))
            gains = goal["pass_gain" if g == "gaps" else "minimum_stress_gain"]
            gates[g + "_" + b + "_passes"] = x["passed"] - y["passed"] >= gains
            gates[g + "_" + b + "_falls"] = (
                x["fall"] - y["fall"] <= goal["max_extra_falls"]
            )
        pair = a + "_vs_" + b
        x, y = (stats["gaps"]["arms"][k] for k in (a, b))
        gates[b + "_clean"] = (
            x["clean_pass"] - y["clean_pass"] >= goal["min_clean_gain"]
        )
        gates[b + "_new_falls"] = (
            stats["gaps"]["pairs"][pair]["fall"]["gains"] <= goal["max_new_falls"]
        )
        gates[b + "_transfer"] = (
            y["transfers"] - x["transfers"] <= goal["max_lost_contacts"]
        )
        m = stats["motion"]["reference"][pair]
        gates[b + "_coverage"] = m["n"] >= goal["min_paired"]
        for key, limit, sign in (
            ("advance_mm", "min_advance_delta_mm", 1),
            ("drift_mm", "max_drift_delta_mm", -1),
            ("tilt_deg", "max_tilt_delta_deg", -1),
        ):
            value = m[key]["median"]
            gates[b + "_" + key] = (
                value is not None and sign * (value - goal[limit]) >= 0
            )
    for k, unit in zip(PEAKS, ("rad", "nm", "rad", "rad"), strict=True):
        gates["limit_" + k] = all(
            r["arms"][a][k] <= goal["max_" + k + "_" + unit] for r in rows
        )
    gates["nongap"] = all(
        r["arms"][a][h] == r["arms"]["relay"][h]
        for r in rows
        if r["group"] == "nongap"
        for h in PHYSICAL
    )
    gates["stops"] = sum(r["arms"][a]["stop"] for r in rows) <= goal["max_stops"]
    ix = {(r["case"], r["seed"]): r["arms"] for r in rows}
    for c in ev.LOSSES:
        require(
            ix[c, "s1"]["landing"]["fall"] and not ix[c, "s1"]["balance"]["fall"],
            "Prior fault absent",
        )
    for c in ev.WINS:
        require(
            ix[c, "s1"]["landing"]["passed"] and not ix[c, "s1"]["balance"]["passed"],
            "Prior win absent",
        )
    for c in ev.BACK:
        gates["regression_" + c] = ix[c, "s1"][a]["passed"]
    # Preserve the actual s2 regression as well as the stricter s1 screen.
    gates["regression_226_s2"] = ix[ev.BACK[0], "s2"][a]["passed"]
    return gates


def run():
    root = ev.ROOT
    doc = ev.read(root / "summary.json")
    check(root / "matrix.json", doc["matrix_sha256"])
    spec = ev.read(root / "matrix.json")["protocol"]
    cases = spec["cases"]
    require(
        doc["complete"]
        and doc["actors"] == ev.ACTORS
        and len(doc["episodes"]) == 630
        and spec["screen"] == ev.SCREEN
        and spec["arms"] == list(ev.ARMS),
        "Incomplete study",
    )
    ix = {(r["case"], r["actor"]): r for r in doc["episodes"]}
    jobs = [
        (c["case"], s, {a: ix[c["case"], a + "_" + s] for a in ev.ARMS})
        for c in cases
        for s in ev.SEEDS
    ]
    with ThreadPoolExecutor(4) as pool:
        rows = list(pool.map(event, jobs))
    stats = aggregate(rows, cases)
    gates = {a: decide(rows, stats, a) for a in ev.SCREEN["candidates"]}
    write_json(
        OUT,
        dict(
            rows=rows,
            stats=stats,
            gates=gates,
            promote=False,
            screen_pass={a: all(v.values()) for a, v in gates.items()},
            matrix_sha256=doc["matrix_sha256"],
            summary_sha256=sha(root / "summary.json"),
            source_sha256=sha(Path(__file__)),
        ),
    )
    for a, r in stats["gaps"]["arms"].items():
        print(a, r["passed"], r["fall"], r["clean_pass"], r["held"], r["transfers"])
    for a, d in gates.items():
        print(a, "failed", [k for k, v in d.items() if not v])


if __name__ == "__main__":
    run()
