"""Temporal attribution of first-plan interventions and the next support transfer."""

from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from statistics import median

import numpy as np
from tools import (
    eval_accord as ev,
    pact_contact as pc,
    strata_contact as previous_stage,
    landing_contact as previous,
)
from tools.arc_toe import columns, prefix
from tools.landing_contact import onset, packet_counts, paired, PHYSICAL
from tools.tempo_debounce import reloads
from tools.tempo_contact import MOTION, measure
from tools.servo_stress import require
from tools.step_data import check, sha
from tools.train_step import write_json

from tools.pact_rt.overlay import FIELDS

OUT = ev.REVIEW / "contact.json"
ENDS = ("paired", "accord")
PREDICT = ("forecast", "accord")
DYN = tuple(k for k in ev.ARMS if k != "strata")
PAIRS = tuple((a, b) for a in ev.ARMS for b in ev.ARMS if a != b)
FIELDS = (
    FIELDS
    + "installOn ends firstPlan installSolves installVeto fitError fitPeak fitCost fitDuty predictedK".split()
)
DIAG = (
    previous_stage.DIAG
    + FIELDS
    + "raw_h raw_k raw_a cmdH cmdK cmdA installedH installedK installedA".split()
)
OBS = previous_stage.OBS
COUNTS = (
    previous_stage.COUNTS
    + " tx_active tx_changed tx_veto forced600 avoidable600 above950 before950 projected heightVeto wrenchVeto penalized assessed low_support installSolves installVeto".split()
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


def tracking(d, pose, mask):
    # qpos ordering verified against the 29 name/address pairs in the
    # native model. pose[i] is pre-step, pose[i+1] is after integration.
    ticks = np.flatnonzero(d["receiving"] > 0)
    packet = d["packet"][ticks].astype(int) - 1
    target = np.column_stack([d["cmd" + j][packet] for j in "HKA"])
    installed = np.column_stack([d["installed" + j][ticks] for j in "HKA"])
    require(np.array_equal(target, installed), "Wrong installation sequence")
    side = d["leg"][packet].astype(int)
    require(np.all((side == 0) | (side == 1)), "Unknown support leg")
    col = 8 + 6 * side[:, None] + np.array([0, 3, 4])
    delta = 1000 * (pose[(ticks + 1)[:, None], col] - installed)

    def rms(values):
        return float(np.sqrt(np.mean(values**2))) if values.size else None

    output = dict(
        all_rmse=rms(delta),
        knee_rmse=rms(delta[:, 1]),
        first_rx=None,
        window_rmse=None,
        window_knee=None,
        knee_ff_error=None,
        zero_ff_error=None,
    )
    planned = np.flatnonzero(mask)
    if not len(planned) or len(ticks) < 80:
        return output
    # Compare the same first 160 ms from receipt. Reject interrupted windows.
    start = int(planned[0])
    if (
        not np.array_equal(ticks[:80], np.arange(ticks[0], ticks[0] + 80))
        or (side[:80] != side[0]).any()
    ):
        return output
    require(np.all(d["ordinal"][packet[:80]] == 1), "Crossed plan epoch")
    output.update(
        first_rx=int(ticks[0]),
        window_rmse=rms(delta[:80]),
        window_knee=rms(delta[:80, 1]),
    )
    if d["installOn"][start]:
        t = start + int(np.floor(0.5 * d["eta"][start] + 0.5))
        if t in ticks[:80]:
            applied = d["out_k"][t]
            output.update(
                knee_ff_error=float(abs(applied - d["predictedK"][start])),
                zero_ff_error=float(abs(applied)),
            )
    return output


def validate(d, arm):
    ok = previous_stage.validate(d, "strata")
    for key, enabled in (
        ("ends", arm in ENDS),
        ("installOn", arm in PREDICT),
        ("wrenchOn", arm in DYN),
        ("newRx", arm in (*ENDS, "fusion")),
    ):
        require(np.all(d[key][ok] == int(enabled)), key)
    require(np.all(d["riskOn"] == 0) and np.all(d["maxResidual"][ok] < 1e-7), "Model")
    if arm in DYN:
        require(
            np.all(
                (d["projected"][ok] >= 1) & (d["projected"][ok] <= d["feasible"][ok])
            ),
            "Contact solve",
        )
    if arm in PREDICT:
        require(
            np.all(
                (d["installSolves"][ok] >= 2)
                & (d["installSolves"][ok] <= 2 * d["projected"][ok])
            )
            and np.all((d["fitDuty"][ok] >= 0) & (d["fitDuty"][ok] <= 1.00001))
            and np.all(d["fitCost"][ok] >= 0),
            "Installation solve",
        )
    else:
        require(np.all(d["installSolves"] == 0), "Unexpected prediction")
    return ok


def describe(r, p, d, pose):
    a = r["actor"][:-3]
    ok = validate(d, a)
    first = np.flatnonzero(ok)
    v = {k: r[k] for k in (*previous.KEYS, *ev.HASHES.values())}
    v.update(
        packet_counts(p, d),
        **pc.link(p, d, "fusion" if a in (*ENDS, "fusion") else "strata"),
        **tracking(d, pose, ok),
        installSolves=int(d["installSolves"][ok].sum()),
        installVeto=int(d["installVeto"][ok].sum()),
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


def event(arg):
    case, seed, rows = arg
    data = {a: load(r) for a, r in rows.items()}
    scores = {a: describe(rows[a], p, d, pose) for a, (p, d, pose) in data.items()}
    ref, alarm, poses = data["strata"]
    alarms = np.flatnonzero(alarm["adaptive"] >= 0)
    r = dict(
        case=case,
        seed=seed,
        group=rows["strata"]["group"],
        arms=scores,
        contact=None,
        divergence={
            a + "_vs_" + b: pc.difference(data, a, b)
            for a, b in PAIRS
            if b == "release"
        },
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
        if a not in ("strata",):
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


def motion(rows, a, b, clock):
    pts = []
    for r in rows:
        e = r["contact"]
        if e and e["arms"]["strata"]["touch_ms"] is not None:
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
        **{k: max(r[k] for r in items) for k in (*PEAKS, "before_max", "after_max")},
        alarms=len(t),
        touches=sum(j["touch_ms"] is not None for j in t),
        complete=len(observed),
        transfers=len(valid),
        transfer_ms=median(valid) if valid else None,
    )


def tracking_pairs(rows, a, b):
    from statistics import mean

    v = []
    for row in rows:
        x, y = (row["arms"][i] for i in (a, b))
        if x["first_rx"] is None or y["first_rx"] is None:
            continue
        require(
            x["first_rx"] == y["first_rx"] and x["first_ms"] == y["first_ms"],
            "Unmatched window",
        )
        v.append(
            (x["window_rmse"] - y["window_rmse"], x["window_knee"] - y["window_knee"])
        )
    return dict(
        n=len(v),
        mean=mean(t[0] for t in v) if v else None,
        median=median(t[0] for t in v) if v else None,
        knee_mean=mean(t[1] for t in v) if v else None,
        improved=sum(t[0] < -1.0e-7 for t in v),
        worse=sum(t[0] > 1.0e-7 for t in v),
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
            tracking={a + "_vs_" + b: tracking_pairs(block, a, b) for a, b in PAIRS},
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
        r["arms"][a][h] == r["arms"]["strata"][h]
        for r in rows
        if r["group"] == "nongap"
        for h in PHYSICAL
    )
    gates["stops"] = sum(r["arms"][a]["stop"] for r in rows) <= goal["max_stops"]
    gates["historical"] = all(
        not r["arms"]["release"]["passed"] or r["arms"][a]["passed"]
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
    for b in goal["comparators"]:
        z = stats["gaps"]["tracking"][a + "_vs_" + b]
        gates[b + "_installed"] = (
            z["n"] >= goal["min_installed_pairs"]
            and z["mean"] <= goal["max_added_installed_rmse_mrad"]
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
        and len(doc["episodes"]) == 560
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
