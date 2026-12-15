"""Reconstruct the first loaded step from native logs. Only the untreated arm selects events."""

from pathlib import Path
from hashlib import sha256
from concurrent.futures import ThreadPoolExecutor
from statistics import median

import numpy as np
from tools import eval_landing as ev
from tools.arc_toe import columns, prefix
from tools.servo_stress import require
from tools.step_data import check, sha
from tools.train_step import write_json

OBS = "x y yaw h_rel pelvis_tilt_deg left_support_fz right_support_fz left_wall right_wall packet_seq applied_seq stop send_age_us saturated".split()
DIAG = "tick adaptive eta stage leg trigger skip locked epoch gate candidate veto actuator_ms used_ms bias ff stance waist retry caution drift_mm tilt_rad hazard compensated seq policy_age_ms".split()
METRICS = ("drift_mm", "tilt_deg", "unsupported_ms", "wall_ms", "low_mm", "advance_mm")
TIMES = (120, 300, 600)
COUNTS = "plans retries attempts rejected vetoes active_ms received sent saturated_ms forecast_plans supported_plans inverse_ticks".split()
PAIRS = (
    ("short", "tide"),
    ("gate", "short"),
    ("gate", "lite"),
    ("rescue", "gate"),
    ("rescue", "short"),
    ("balance", "rescue"),
    ("drive", "rescue"),
    ("landing", "balance"),
    ("landing", "drive"),
    ("landing", "rescue"),
    ("landing", "short"),
    ("landing", "anchor"),
    ("landing", "tide"),
)
GROUPS = ("gaps", *ev.GROUPS, "regression", "nongap")
KEYS = "actor case course group ticks passed fall clean_pass stop wall pit end_x_m max_lateral_m".split()
HASHES = tuple(ev.HASHES.values())
PHYSICAL = ("csv_sha256", "pose_sha256", "drive_sha256", "servo_sha256")
OUT = ev.REVIEW / "landing.json"


def onset(force, start):
    """Index j is the measurement AFTER integration j. A continuing contact is not an onset."""
    loaded = force >= ev.SCREEN["support_n"]
    width = ev.SCREEN["consecutive_ticks"]
    for j in range(max(1, start), min(len(force) - width + 1, start + 200)):
        if not loaded[j - 1] and loaded[j : j + width].all():
            return j
    return None


def window(p, touch, ms):
    # Shift relative to the pelvis heading at the start of this window.
    end = touch + ms // 2
    if end >= len(p["x"]):
        return None
    sl = slice(touch + 1, end + 1)
    dx, dy = (p[k][sl] - p[k][touch] for k in ("x", "y"))
    c, s = np.cos(p["yaw"][touch]), np.sin(p["yaw"][touch])
    return dict(
        drift_mm=round(float(abs(-s * dx + c * dy).max()) * 1000, 3),
        tilt_deg=round(float(p["pelvis_tilt_deg"][sl].max()), 3),
        unsupported_ms=2
        * int(
            (
                (p["left_support_fz"][sl] + p["right_support_fz"][sl])
                < ev.SCREEN["support_n"]
            ).sum()
        ),
        wall_ms=2 * int(((p["left_wall"][sl] > 0) | (p["right_wall"][sl] > 0)).sum()),
        low_mm=round(float(p["h_rel"][sl].min()) * 1000, 3),
        advance_mm=round(float((c * dx + s * dy)[-1]) * 1000, 3),
    )


def load(r):
    def verified(k):
        data = (ev.ROOT / r[k]).read_bytes()
        require(sha256(data).hexdigest() == r[k + "_sha256"], "Changed " + k)
        return data

    p = columns(verified("csv"), OBS)
    d = columns(verified("diag"), DIAG)
    poses = np.frombuffer(verified("pose"), "<f8").reshape(-1, 37)
    n = r["ticks"]
    require(
        len(p["x"]) == n == len(poses) - 1 and np.array_equal(d["tick"], np.arange(n)),
        "Plant clock mismatch",
    )
    return p, d, poses


def packet_counts(p, d):
    valid = np.flatnonzero((p["applied_seq"] > 0) & (p["stop"] == 0))
    seq = p["packet_seq"][valid]
    sent = seq.astype(int) - 1
    require(
        np.all((sent >= 0) & (sent <= valid))
        and np.all(np.diff(sent) >= 0)
        and np.array_equal(p["applied_seq"][valid], d["seq"][sent])
        and np.array_equal(p["send_age_us"][valid], (valid - sent) * 2000),
        "Bad sender association",
    )
    active = (d["bias"] > 0) | (d["ff"] > 0)
    first = np.unique(sent, return_index=True)[1]
    use = first[active[sent[first]]]
    lag = 2 * (valid[use] - sent[use])
    return dict(
        sent=int(active.sum()),
        received=len(use),
        active_ms=2 * int(active[sent].sum()),
        delay_sum_ms=int(lag.sum()),
        delay_abs_ms=float(np.abs(lag - d["actuator_ms"][sent[use]]).sum()),
    )


def describe(r, p, d):
    arm = r["actor"][:-3]
    issued = d["trigger"] >= 0
    ok = issued & (d["skip"] == 0)
    retry = d["retry"] > 0
    require(
        np.all(
            ~retry
            | (
                (d["gate"] == 2)
                & issued
                & (d["trigger"] == d["adaptive"])
                & (d["eta"] - d["actuator_ms"] >= 45.999)
            )
        )
        and (arm in ("rescue", "drive", "balance", "landing") or not retry.any()),
        "Unpermitted recovery",
    )
    require(not (ok & (d["locked"] > 0)).any(), "Locked plan")
    if arm in ("gate", "lite", "rescue", "drive", "balance", "landing"):
        require(
            np.all(~issued | (d["gate"] == 1) | retry)
            and np.array_equal(d["actuator_ms"], d["used_ms"]),
            "Unconfirmed or shifted",
        )
    if arm not in ("drive", "landing"):
        require(not d["compensated"].any(), "Unexpected motor overlay")
    if arm not in ("balance", "landing"):
        require(not d["caution"].any(), "Unexpected stability term")
    require(
        np.all(
            (d["caution"] >= 0)
            & (d["caution"] <= 1)
            & (d["hazard"] >= 0)
            & (d["hazard"] <= 1)
        ),
        "Risk outside bounds",
    )
    v = {k: r[k] for k in (*KEYS, *HASHES)}
    v.update(
        packet_counts(p, d),
        plans=int(ok.sum()),
        retries=int((ok & retry).sum()),
        attempts=int(retry.sum()),
        rejected=int((issued & ~ok).sum()),
        vetoes=int((ok & (d["veto"] > 0)).sum()),
        saturated_ms=2 * int((p["saturated"] > 0).sum()),
        forecast_plans=int((ok & (d["caution"] > 0)).sum()),
        supported_plans=int(
            ((d["stance"] > 0) & np.r_[True, d["stance"][:-1] == 0]).sum()
        ),
        inverse_ticks=int(d["compensated"].sum()),
        **{k: float(d[k].max()) for k in ("bias", "ff", "waist", "stance")},
    )
    return v


def first_difference(data, base, candidate):
    _, x, pa = data[base]
    _, y, pb = data[candidate]
    n = min(len(x["tick"]), len(y["tick"]))
    # ff is only a peak across joints. Equal peaks do not imply equal
    # commands. Record motor-mode activation and physical divergence separately.
    where = np.flatnonzero(
        np.logical_or.reduce(
            [
                x[k][:n] != y[k][:n]
                for k in (
                    "candidate",
                    "bias",
                    "ff",
                    "stance",
                    "waist",
                    "stage",
                    "compensated",
                )
            ]
        )
    )
    t = int(where[0]) if len(where) else None
    prefix(pa, pb, t)
    if t is None:
        return None

    def state(z):
        return {
            k: float(z[k][t])
            for k in (
                "trigger",
                "gate",
                "skip",
                "retry",
                "candidate",
                "veto",
                "compensated",
                "caution",
                "ff",
                "eta",
                "bias",
            )
        }

    different = np.flatnonzero(
        np.any(pa[: n + 1].view(np.uint64) != pb[: n + 1].view(np.uint64), axis=1)
    )
    physical = int(different[0]) * 2 if len(different) else None
    return dict(ms=t * 2, pose_ms=physical, base=state(x), candidate=state(y))


def event(items):
    case, seed, rows = items
    data = {a: load(r) for a, r in rows.items()}
    base, d, poses = data["relay"]
    scores = {a: describe(rows[a], p, diag) for a, (p, diag, _) in data.items()}
    alarms = np.flatnonzero(d["adaptive"] >= 0)
    row = dict(
        case=case,
        seed=seed,
        group=rows["relay"]["group"],
        arms=scores,
        first={},
        contact=None,
    )
    for arm, ref in PAIRS:
        if (arm, ref) in (
            ("gate", "short"),
            ("gate", "lite"),
            ("rescue", "gate"),
            ("balance", "rescue"),
            ("drive", "rescue"),
            ("landing", "rescue"),
        ):
            row["first"][arm + "_vs_" + ref] = first_difference(data, ref, arm)
    if not len(alarms):
        return row
    t = int(alarms[0])
    foot = int(d["adaptive"][t])
    name = ("left", "right")[foot] + "_support_fz"
    for a in (
        "short",
        "gate",
        "lite",
        "anchor",
        "rescue",
        "balance",
        "drive",
        "landing",
    ):
        prefix(poses, data[a][2], t)
    touchdown = onset(base[name], t)
    contact = dict(
        send_ms=2 * t,
        foot=foot,
        eta=float(d["eta"][t]),
        risk=float(d["hazard"][t]),
        already_loaded=bool(t and base[name][t - 1] >= 40),
        touch_ms=2 * (touchdown + 1) if touchdown is not None else None,
        arms={},
    )
    row["contact"] = contact
    for a, (p, g, _) in data.items():
        own = onset(p[name], t)

        # Both fixed-clock and arm-specific onset records. Only the former defines the primary comparison.
        def after(j):
            return {} if j is None else {str(ms): window(p, j, ms) for ms in TIMES}

        contact["arms"][a] = dict(
            touch_ms=2 * (own + 1) if own is not None else None,
            reference=after(touchdown),
            actual=after(own),
        )
    return row


def paired(rows, a, b):
    pairs = [(r["arms"][a], r["arms"][b]) for r in rows]

    def delta(k):
        return dict(
            gains=sum(x[k] and not y[k] for x, y in pairs),
            losses=sum(y[k] and not x[k] for x, y in pairs),
        )

    return dict(
        **{k: delta(k) for k in ("passed", "fall", "clean_pass")},
        identical=sum(all(x[h] == y[h] for h in PHYSICAL) for x, y in pairs),
    )


def by_clock(rows, a, b, ms, clock):
    pts = []
    for r in rows:
        e = r["contact"]
        if not e or e["touch_ms"] is None:
            continue
        x, y = [e["arms"][arm][clock].get(str(ms)) for arm in (a, b)]
        if x and y:
            pts.append((x, y))
    stats = {}
    for k in METRICS:
        xs = [round(x[k] - y[k], 4) for x, y in pts]
        stats[k] = dict(
            median=round(median(xs), 4) if xs else None,
            positive=sum(x > 0 for x in xs),
            negative=sum(x < 0 for x in xs),
        )
    return dict(n=len(pts), **stats)


def totals(rows, arm):
    items = [r["arms"][arm] for r in rows]
    return dict(
        n=len(rows),
        **{
            k: sum(r[k] for r in items)
            for k in (
                *COUNTS,
                "passed",
                "fall",
                "clean_pass",
                "stop",
                "wall",
                "delay_sum_ms",
                "delay_abs_ms",
            )
        },
        **{k: max(v[k] for v in items) for k in ("bias", "ff", "stance", "waist")},
    )


def aggregate(rows):
    cases = {c["case"]: c for c in ev.matrix()}
    require(
        len(rows) == 60
        and {(r["case"], r["seed"]) for r in rows}
        == set((c, s) for c in cases for s in ev.SEEDS),
        "Missing paired scenarios",
    )
    for r in rows:
        c = cases[r["case"]]
        require(
            r["group"] == c["group"] and set(r["arms"]) == set(ev.ARMS),
            "Unmatched groups",
        )
        for a, v in r["arms"].items():
            require(
                v["actor"] == a + "_" + r["seed"]
                and all(v[k] == c[k] for k in ("case", "group", "course"))
                and not (v["passed"] and (v["stop"] or v["fall"]))
                and v["clean_pass"] == (v["passed"] and not (v["wall"] or v["pit"])),
                "Outcome mismatch",
            )
            require(
                0 <= v["received"] <= v["sent"] <= v["ticks"]
                and 0 <= v["retries"] <= v["attempts"],
                "Count mismatch",
            )
        for k, v in r["first"].items():
            if v is None:
                a, b = k.split("_vs_")
                require(
                    r["arms"][a]["pose_sha256"] == r["arms"][b]["pose_sha256"],
                    "Unattributed pose difference",
                )
    stats = {}
    gaps = [r for r in rows if r["group"] in ev.GROUPS]
    for g in GROUPS:
        block = gaps if g == "gaps" else [r for r in rows if r["group"] == g]
        stats[g] = dict(
            arms={a: totals(block, a) for a in ev.ARMS},
            pairs={a + "_vs_" + b: paired(block, a, b) for a, b in PAIRS},
        )
    stats["motion"] = {
        clock: {
            str(ms): {a + "_vs_" + b: by_clock(gaps, a, b, ms, clock) for a, b in PAIRS}
            for ms in TIMES
        }
        for clock in ("reference", "actual")
    }
    obs = [r["contact"] for r in gaps if r["contact"]]
    matched = [r for r in obs if r["touch_ms"] is not None]
    stats["timing"] = dict(
        alarms=len(obs),
        matched=len(matched),
        already_loaded=sum(x["already_loaded"] for x in obs),
        eta_error_ms=round(
            sum(abs(x["touch_ms"] - x["send_ms"] - x["eta"]) for x in matched)
            / len(matched),
            3,
        )
        if matched
        else None,
        same_foot={
            a: sum(x["arms"][a]["touch_ms"] is not None for x in obs) for a in ev.ARMS
        },
    )
    return stats


def decide(rows, stats):
    gate = {}
    goal = ev.SCREEN
    for b in goal["comparators"]:
        for g in ("gaps", "stress"):
            s = stats[g]["arms"]
            a = s["landing"]
            gate[g + "_" + b + "_passes"] = a["passed"] - s[b]["passed"] >= (
                goal["pass_gain"] if g == "gaps" else goal["minimum_stress_gain"]
            )
            gate[g + "_" + b + "_falls"] = (
                a["fall"] - s[b]["fall"] <= goal["max_extra_falls"]
            )
        u = stats["gaps"]["arms"]
        gate[b + "_clean"] = (
            u["landing"]["clean_pass"] - u[b]["clean_pass"] >= goal["min_clean_gain"]
        )
        m = stats["motion"]["reference"][str(goal["post_window_ms"])]["landing_vs_" + b]
        gate[b + "_coverage"] = m["n"] >= goal["min_paired"]
        for k, z in (
            ("drift_mm", "max_drift_delta_mm"),
            ("tilt_deg", "max_tilt_delta_deg"),
        ):
            gate[b + "_" + k] = m[k]["median"] is not None and m[k]["median"] <= goal[z]
    for k, bound in (
        ("bias", "max_bias_rad"),
        ("ff", "max_ff_nm"),
        ("stance", "max_stance_rad"),
        ("waist", "max_waist_rad"),
    ):
        gate["limit_" + k] = all(
            r["arms"][a][k] <= goal[bound]
            for r in rows
            for a in ("rescue", "balance", "drive", "landing")
        )
    gate["stop"] = sum(r["arms"]["landing"]["stop"] for r in rows) <= goal["max_stops"]
    gate["nongap"] = all(
        all(r["arms"][a][k] == r["arms"]["relay"][k] for k in PHYSICAL)
        for r in rows
        if r["group"] == "nongap"
        for a in ("rescue", "drive", "balance", "landing")
    )
    for name, s in ((ev.BACK[0], "s2"), (ev.BACK[1], "s1")):
        r = next(r for r in rows if r["case"] == name and r["seed"] == s)
        require(
            r["arms"]["short"]["passed"] and r["arms"]["lite"]["fall"],
            "Failed to reproduce old loss",
        )
        gate["repair_" + name] = r["arms"]["landing"]["passed"]
    return gate


def run():
    root = ev.ROOT
    report = ev.read(root / "summary.json")
    matrix = ev.read(root / "matrix.json")
    check(root / "matrix.json", report["matrix_sha256"])
    require(
        report["complete"]
        and len(report["episodes"]) == 600
        and matrix["protocol"]["cases"] == ev.matrix(),
        "Incomplete primary run",
    )
    ix = {(r["case"], r["actor"]): r for r in report["episodes"]}
    jobs = [
        (c["case"], s, {a: ix[c["case"], a + "_" + s] for a in ev.ARMS})
        for c in ev.matrix()
        for s in ev.SEEDS
    ]
    with ThreadPoolExecutor(4) as pool:
        rows = list(pool.map(event, jobs))
    stats = aggregate(rows)
    gates = decide(rows, stats)
    out = dict(
        rows=rows,
        stats=stats,
        gates=gates,
        promote=False,
        screen_pass=all(gates.values()),
        matrix_sha256=report["matrix_sha256"],
        summary_sha256=sha(root / "summary.json"),
        source_sha256=sha(Path(__file__)),
    )
    write_json(OUT, out)
    print(stats["timing"])
    print(
        {
            a: (v["passed"], v["fall"], v["clean_pass"])
            for a, v in stats["gaps"]["arms"].items()
        }
    )
    print("Failed:", [k for k, v in gates.items() if not v])


if __name__ == "__main__":
    run()
