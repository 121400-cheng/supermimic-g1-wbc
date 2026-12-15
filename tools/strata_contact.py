"""Temporal attribution of first-plan interventions and the next support transfer."""

from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from statistics import median

import numpy as np
from tools import (
    eval_strata as ev,
    tempo_contact as baseline,
    landing_contact as previous,
)
from tools.arc_toe import columns, prefix
from tools.landing_contact import onset, packet_counts, paired, PHYSICAL
from tools.tempo_debounce import reloads
from tools.tempo_contact import motion, measure
from tools.servo_stress import require
from tools.step_data import check, sha
from tools.train_step import write_json

OUT = ev.REVIEW / "strata.json"
PAIRS = (
    ("phase", "landing"),
    ("body", "phase"),
    ("receive", "landing"),
    ("coupled", "body"),
    ("coupled", "receive"),
    ("strata", "coupled"),
    ("adapt", "landing"),
    ("strata", "adapt"),
    ("body", "landing"),
    ("coupled", "landing"),
    ("strata", "landing"),
    ("smooth", "landing"),
    ("tempo", "landing"),
    ("body", "smooth"),
    ("receive", "smooth"),
    ("coupled", "smooth"),
    ("strata", "smooth"),
    ("body", "tempo"),
    ("receive", "tempo"),
    ("coupled", "tempo"),
    ("strata", "tempo"),
)
DIAG = (
    baseline.DIAG
    + "rise search variant tested feasible chosenZ initialZ ref_rise extension rot_r rot_p stance_rise mix uncertain use_rx send_h send_k send_a packet receiving fresh arrival_ms reclip in_h out_h in_k out_k in_a out_a".split()
)
OBS = baseline.OBS
COUNTS = (
    baseline.COUNTS
    + "rx_ticks rx_new corrected hold_corrected reclip before_high after_high raw_energy actual_energy tested feasible adjusted retimed spatial".split()
)
PEAKS = baseline.PEAKS
SIDES = baseline.SIDES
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


def receiver_metrics(p, d, arm):
    """The delivered stream stays frozen while evaluating the instant effort change."""
    seq = d["packet"].astype(int)
    at = np.maximum(0, seq - 1)
    valid = (p["applied_seq"] > 0) & (p["stop"] == 0)
    require(
        np.array_equal(seq, p["packet_seq"])
        and np.all(at <= d["tick"])
        and np.array_equal(d["fresh"] > 0, seq != np.r_[0, seq[:-1]]),
        "Transport clock mismatch",
    )
    known = valid & (p["send_age_us"] <= 24000)
    require(
        np.array_equal(d["arrival_ms"][known] * 1000, p["send_age_us"][known]),
        "Receipt age",
    )
    stage = known & (d["stage"][at] > 0)
    rx = arm in ("receive", "coupled", "strata")
    require(np.array_equal(d["receiving"] > 0, stage & rx), "Unmatched receipt")

    def axes(k):
        return np.stack([d[k + "_" + a] for a in "hka"], axis=1)

    before = axes("in")
    after = axes("out")
    require(
        np.array_equal(before[stage], axes("send")[at[stage]]),
        "Not the installed sender command",
    )
    require(
        np.array_equal(after[~(stage & rx)], before[~(stage & rx)])
        and np.all(np.abs(after) <= np.abs(before) + 1e-6)
        and np.all(after * before >= 0),
        "Excess receiver authority",
    )
    changed = (after != before).any(axis=1)

    # Preserve leg identity even across packet drops and phase changes.
    def jumps(values):
        v = np.zeros((len(seq), 6))
        for side in (0, 1):
            use = stage & (d["leg"][at] == side)
            v[use, 3 * side : 3 * side + 3] = values[use]
        return np.max(np.abs(np.diff(v, axis=0, prepend=np.zeros((1, 6)))), axis=1)

    a, b = jumps(before), jumps(after)
    return dict(
        rx_ticks=int(stage.sum()),
        rx_new=int((stage & (d["fresh"] > 0)).sum()),
        corrected=int(changed.sum()),
        hold_corrected=int((changed & (d["fresh"] == 0)).sum()),
        reclip=int(d["reclip"].sum()),
        before_max=float(a.max()),
        after_max=float(b.max()),
        before_high=int((a > 0.60001).sum()),
        after_high=int((b > 0.60001).sum()),
        raw_energy=float(a @ a),
        actual_energy=float(b @ b),
        first_install_ms=int(np.flatnonzero(changed)[0]) * 2 if changed.any() else None,
    )


def validate(d, arm):
    if arm not in NEW:
        return baseline.validate(d, arm)
    # Use Landing's common confirmation, lock, timing and retry checks.
    ok = baseline.validate(d, "landing")
    active = d["stage"] > 0
    require(
        np.array_equal(d["compensated"] > 0, active)
        and np.array_equal(d["ordinal"], np.cumsum(ok) * active),
        "Phase outside admission",
    )
    mix = d["mix"]
    require(np.all((mix >= 0) & (mix <= 1)), "Invalid authority")
    adaptive = arm in ("adapt", "strata")
    first = active & (d["ordinal"] == 1)
    require(
        np.all(mix[active & ~first] == 1)
        and (
            not first.any()
            or (np.ptp(mix[first]) == 0 and (adaptive or np.all(mix[first] == 1)))
        ),
        "Authority not latched",
    )
    mode = 1 if arm == "phase" else 2 if arm in ("body", "coupled", "strata") else 0
    require(
        np.all(d["search"][ok] == mode)
        and np.all(d["tested"][ok] >= d["feasible"][ok])
        and np.all(d["chosenZ"][ok] >= d["initialZ"][ok] - 0.0501),
        "Lost modeled clearance",
    )
    if mode:
        require(np.all(d["feasible"][ok] >= 1), "Reference path not retained")
    if mode == 1:
        require(np.all(d["variant"][ok] % 4 == 0), "Spatial change in time-only arm")
    return ok


def describe(r, p, d):
    a = r["actor"][:-3]
    ok = validate(d, a)
    first = np.flatnonzero(ok)
    v = {k: r[k] for k in (*previous.KEYS, *ev.HASHES.values())}
    v.update(
        packet_counts(p, d),
        **receiver_metrics(p, d, a),
        tested=int(d["tested"][ok].sum()),
        feasible=int(d["feasible"][ok].sum()),
        adjusted=int((d["variant"][ok] > 0).sum()),
        retimed=int(
            (
                (d["variant"][ok] > 0)
                & (np.abs(d["rise"][ok] - d["ref_rise"][ok]) > 0.01)
            ).sum()
        ),
        spatial=int(((d["variant"][ok] % 4) > 0).sum()),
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
                    "variant",
                    "mix",
                    "rise",
                    "send_h",
                    "send_k",
                    "send_a",
                    "out_h",
                    "out_k",
                    "out_a",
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
        divergence={a + "_vs_" + b: difference(data, a, b) for a, b in PAIRS[:11]},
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
                for k in "fore_mm drift_mm tilt_rad hazard slow pair_p progress vx600 next_risk dx900 held constrained mix uncertain tested feasible variant chosenZ initialZ ref_rise rise extension rot_r rot_p stance_rise".split()
            }
            if starts.size
            else None
        )
        e["arms"][a] = dict(
            first=signals,
            reference=measure(p, touch),
            actual=measure(p, own),
            touch_ms=2 * (own + 1) if own is not None else None,
            transfer_ms=reloads(p[SIDES[1 - foot]], p[SIDES[foot]], own)["filtered_ms"],
        )
    return r


def totals(rows, a):
    items = [r["arms"][a] for r in rows]
    t = [r["contact"]["arms"][a] for r in rows if r["contact"]]
    observed = [j["transfer_ms"] for j in t if j["transfer_ms"] is not None]
    valid = [x for x in observed if x > 0]
    return dict(
        n=len(items),
        **{k: sum(r[k] for r in items) for k in COUNTS},
        **{k: max(r[k] for r in items) for k in (*PEAKS, "before_max", "after_max")},
        alarms=len(t),
        touches=sum(j["touch_ms"] is not None for j in t),
        complete=len(observed),
        transfers=len(valid),
        transfer_ms=median(valid) if valid else None,
    )


def aggregate(rows, cases):
    ix = {c["case"]: c for c in cases}
    require(
        len(ix) == len(cases) == 40
        and len(rows) == 80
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
    gates["historical"] = all(
        not r["arms"]["landing"]["passed"] or r["arms"][a]["passed"]
        for r in rows
        if r["group"] == "regression"
    )
    x = stats["gaps"]["arms"][a]
    if a in ("receive", "coupled", "strata"):
        gates["arrival"] = (
            x["corrected"] > 0
            and x["before_max"] - x["after_max"] >= goal["min_receiver_improvement_nm"]
            and x["after_high"] <= x["before_high"]
        )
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
        and len(doc["episodes"]) == 800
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
        print(
            a,
            r["passed"],
            r["fall"],
            r["clean_pass"],
            r["adjusted"],
            r["corrected"],
            r["transfers"],
        )
    for a, d in gates.items():
        print(a, "failed", [k for k, v in d.items() if not v])


if __name__ == "__main__":
    run()
