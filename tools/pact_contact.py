"""Temporal attribution of first-plan interventions and the next support transfer."""

from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from statistics import median

import numpy as np
from tools import (
    eval_pact as ev,
    strata_contact as previous_stage,
    strata_slew as slew,
    landing_contact as previous,
)
from tools.arc_toe import columns, prefix
from tools.landing_contact import onset, packet_counts, paired, PHYSICAL
from tools.tempo_debounce import reloads
from tools.tempo_contact import motion, measure
from tools.servo_stress import require
from tools.step_data import check, sha
from tools.train_step import write_json

from tools.pact_rt.overlay import FIELDS

OUT = ev.REVIEW / "contact.json"
TX = ("send", "duplex", "fusion", "pact")
PEER = ("listen", "duplex", "fusion", "pact")
DYN = ("contact", "cautious", "fusion", "pact")
SAFE = ("cautious", "pact")
PAIRS = tuple(
    [(a, "strata") for a in ev.ARMS[3:]]
    + [
        ("cautious", "contact"),
        ("duplex", "send"),
        ("duplex", "listen"),
        ("fusion", "contact"),
        ("fusion", "duplex"),
        ("pact", "fusion"),
        ("pact", "cautious"),
        ("pact", "contact"),
        ("pact", "duplex"),
    ]
    + [(a, "landing") for a in ev.ARMS[2:]]
)
DIAG = previous_stage.DIAG + FIELDS + ["raw_h", "raw_k", "raw_a"]
OBS = previous_stage.OBS
COUNTS = (
    previous_stage.COUNTS
    + " tx_active tx_changed tx_veto forced600 avoidable600 above950 before950 projected heightVeto wrenchVeto penalized assessed low_support".split()
)
PEAKS = previous_stage.PEAKS
SIDES = previous_stage.SIDES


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


def link(p, d, arm):
    parent = arm if arm in ("relay", "landing") else "strata"
    rx = previous_stage.receiver_metrics(p, d, parent)
    active = d["stage"] > 0
    require(np.array_equal(d["txActive"] > 0, active & (arm in TX)), "Sender enable")
    raw = np.column_stack([d["raw_" + k] for k in "hka"])
    sent = np.column_stack([d["send_" + k] for k in "hka"])
    same = (raw == sent).all(axis=1)
    require(
        np.all(sent * raw >= 0.0)
        and np.all(np.abs(sent) <= np.abs(raw) + 1e-6)
        and np.all(same[d["txActive"] == 0]),
        "Sender exceeded signed authority",
    )
    delivered = slew.channels(d, "in")
    installed = slew.channels(d, "out")
    score = slew.count(delivered, installed)
    if parent == "strata":
        require(
            score["above600"] == rx["after_high"] and score["peak"] == rx["after_max"],
            "Channel maximum mismatch",
        )
    else:
        # Legacy Landing never enables a receive filter, even during an active swing.
        idx = np.maximum(d["packet"].astype(int) - 1, 0)
        use = (
            (p["applied_seq"] > 0)
            & (p["stop"] == 0)
            & (p["send_age_us"] <= 24000)
            & (d["stage"][idx] > 0)
        )
        raw_rx = dict(d, receiving=use)
        delivered = slew.channels(raw_rx, "in")
        score = slew.count(delivered, delivered)
        require(score["above600"] == rx["after_high"], "Legacy effort")
    return dict(
        rx,
        tx_active=int(d["txActive"].sum()),
        tx_changed=int((~same).sum()),
        tx_veto=int(d["txVeto"].sum()),
        above950=score["above950"],
        before950=slew.count(delivered, delivered)["above950"],
        forced600=score["forced600"],
        avoidable600=score["above600"] - score["forced600"],
    )


def validate(d, arm):
    ok = previous_stage.validate(d, arm if arm in ("relay", "landing") else "strata")
    starts = np.flatnonzero(ok)
    for key, arms in (("newRx", PEER), ("wrenchOn", DYN)):
        require(np.all(d[key][ok] == int(arm in arms)), key)
    require(
        np.all(d["riskOn"][ok] == ((np.arange(len(starts)) == 0) & (arm in SAFE))),
        "First-plan latch",
    )
    require(
        np.all(d["riskCharge"] >= 0.0)
        and np.all(d["riskCharge"] <= 1.0)
        and np.all(d["riskCharge"][d["riskOn"] == 0] == 0.0),
        "Risk without approval",
    )
    if arm in DYN:
        require(
            np.all(d["projected"][ok] >= 1)
            and np.all(d["projected"][ok] <= d["feasible"][ok])
            and np.all(d["maxResidual"][ok] < 1e-7)
            and np.all(d["shadowValid"][ok] == 1)
            and np.allclose(d["shadowLift"][ok], d["pelvisLift"][ok], atol=1e-8),
            "Invalid support projection",
        )
    else:
        require(np.all(d["projected"] == 0), "Unexpected projection")
    return ok


def describe(r, p, d):
    a = r["actor"][:-3]
    ok = validate(d, a)
    first = np.flatnonzero(ok)
    v = {k: r[k] for k in (*previous.KEYS, *ev.HASHES.values())}
    v.update(
        packet_counts(p, d),
        **link(p, d, a),
        **{
            k: int(d[k][ok].sum())
            for k in ("projected", "heightVeto", "wrenchVeto", "penalized")
        },
        assessed=int(d["shadowValid"][ok].sum()),
        low_support=int(np.sum(d["supportProb"][ok] <= 0.35)) if a in DYN else 0,
        projection_error=float(d["maxResidual"].max()),
        load_peak=float(d["loadRatio"][ok].max(initial=0.0)),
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
        divergence={a + "_vs_" + b: difference(data, a, b) for a, b in PAIRS},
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
                + FIELDS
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
    if a in ev.ARMS[2:]:
        gates["arrival"] = (
            x["corrected"] > 0
            and x["before_max"] - x["after_max"] >= goal["min_receiver_improvement_nm"]
            and x["after_high"] <= x["before_high"]
            and x["after_high"]
            <= stats["gaps"]["arms"]["strata"]["after_high"] + goal["max_added_high"]
            and x["forced600"]
            <= stats["gaps"]["arms"]["strata"]["forced600"] + goal["max_added_forced"]
            and x["above950"] <= stats["gaps"]["arms"]["strata"]["above950"]
        )
    gates["old_strata"] = all(
        not r["arms"]["strata"]["passed"] or r["arms"][a]["passed"]
        for r in rows
        if r["group"] == "regression"
    )
    gates["old_falls"] = all(
        not r["arms"][a]["fall"] or r["arms"]["strata"]["fall"]
        for r in rows
        if r["group"] == "regression"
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
            pre_geometry_pass={a: all(v.values()) for a, v in gates.items()},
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
