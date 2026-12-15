"""Offline whole-sole measurements on matched poses at the far bank nearest the shared planning pose."""

from pathlib import Path
from statistics import median
from hashlib import sha256
import numpy as np

from tools import eval_accord as ev
from tools.arc_toe import columns, prefix
from tools.foresight_toe import geometry
from tools.step_data import check, sha
from tools.train_step import write_json
from tools.strata_geometry import HORIZON, evaluate
from tools.accord_contact import PAIRS
from tools.servo_stress import require

OUT = ev.REVIEW / "geometry.json"
ARMS = ev.ARMS


def shift_stats(records):
    valid = [v for v in records if v is not None]
    changed = [r for r in valid if r["motion_changed"]]

    def block(data):
        return dict(
            n=len(data),
            sign_match=sum(v["measured_mm"] * v["predicted_mm"] > 0 for v in data),
            nonzero=sum(abs(v["predicted_mm"]) > 1e-5 for v in data),
            above_noise=sum(abs(v["measured_mm"]) > 0.05 for v in data),
            zero_mae_mm=float(np.mean([abs(v["measured_mm"]) for v in data]))
            if data
            else None,
            model_mae_mm=float(
                np.mean([abs(v["measured_mm"] - v["predicted_mm"]) for v in data])
            )
            if data
            else None,
            measured_force_delta_n=median([v["peak_force_change_n"] for v in data])
            if data
            else None,
        )

    return dict(
        all=block(valid),
        changed=block(changed),
        supported=block([r for r in changed if r["support"] > 0.35]),
    )


def at_eta(arms, a, b):
    if not arms or not arms[a] or not arms[b]:
        return None
    x, y = arms[a], arms[b]
    if not x["shadow"] or not y["shadow"]:
        return None
    return dict(
        predicted_mm=x["prediction_mm"] - y["prediction_mm"],
        measured_mm=x["z_eta_mm"] - y["z_eta_mm"],
        peak_force_change_n=x["peak_support_n"] - y["peak_support_n"],
        motion_changed=x["signature"] != y["signature"],
        support=x["support"],
    )


def stats(rows):
    require(len(rows) == len({(r["case"], r["seed"]) for r in rows}) == 50, "Coverage")
    for r in rows:
        require(
            (not r["arms"] and r["tick"] is None) or set(r["arms"]) == set(ARMS),
            "Unmatched geometry",
        )
    pairs = {}
    for a, b in PAIRS:
        shared = [
            (r["arms"][a], r["arms"][b])
            for r in rows
            if r["arms"] and r["arms"][a] and r["arms"][b]
        ]
        out = dict(windows=len(shared))
        for k in (
            "swept_mm",
            "section_mm",
            "near_mm",
            "pelvis_min_mm",
            "height_change_mm",
            "remaining_mm",
        ):
            delta = [
                round(x[k] - y[k], 5)
                for x, y in shared
                if x[k] is not None and y[k] is not None
            ]
            out[k] = dict(
                n=len(delta),
                median=median(delta) if delta else None,
                up=sum(v > 0 for v in delta),
                down=sum(v < 0 for v in delta),
            )
        pairs[a + "_vs_" + b] = out
    scores = {}
    for arm in ARMS:
        items = [r["arms"][arm] for r in rows if r["arms"] and r["arms"][arm]]
        crossed = [x for x in items if x["swept_mm"] is not None]
        scores[arm] = dict(
            windows=len(items),
            overlap=len(crossed),
            below=sum(x["swept_mm"] < 0 for x in crossed),
            below_ms=sum(x["below_ms"] for x in crossed),
            near=sum(x["near_mm"] is not None for x in crossed),
        )
    pelvis = {
        a + "_vs_" + b: shift_stats([at_eta(r["arms"], a, b) for r in rows])
        for a, b in (
            ("contact", "strata"),
            ("forecast", "release"),
            ("paired", "release"),
            ("accord", "release"),
        )
    }
    return dict(scores=scores, pairs=pairs, pelvis=pelvis)


def run():
    import mujoco as mj

    doc = ev.read(ev.ROOT / "summary.json")
    check(ev.ROOT / "matrix.json", doc["matrix_sha256"])
    spec = ev.read(ev.ROOT / "matrix.json")
    require(doc["complete"], "Missing episode")
    ix = {(r["actor"], r["case"]): r for r in doc["episodes"]}
    rows = []
    for course in sorted(
        {c["course"] for c in spec["protocol"]["cases"] if c["group"] in ev.GROUPS}
    ):
        scene = spec["scenes"][course]
        path = ev.ROOT / (course + ".mjb")
        check(path, scene["sha256"])
        model = mj.MjModel.from_binary_path(str(path))
        data = mj.MjData(model)
        banks = []
        for j, gap in enumerate(scene["gaps_m"], 1):
            deck = model.geom("gap_deck_" + str(j))
            lip = float(deck.pos[0] - deck.size[0])
            require(
                abs(lip - gap[1]) < 1e-8 and abs(deck.pos[2] + deck.size[2]) < 1e-8,
                "Wrong bank",
            )
            banks.append(lip)
        for c in spec["protocol"]["cases"]:
            if c["course"] != course:
                continue
            for s in ev.SEEDS:
                case = c["case"]

                def read(arm, key):
                    r = ix[arm + "_" + s, case]
                    buf = (ev.ROOT / r[key]).read_bytes()
                    require(
                        sha256(buf).hexdigest() == r[key + "_sha256"],
                        "Pose log changed",
                    )
                    return buf

                d = columns(read("strata", "diag"), "trigger skip leg eta".split())
                alarms = np.flatnonzero((d["trigger"] >= 0) & (d["skip"] == 0))
                row = dict(
                    case=case, seed=s, group=c["group"], tick=None, arms={}, lip_m=None
                )
                rows.append(row)
                if not alarms.size:
                    continue
                t = int(alarms[0])
                row.update(tick=t, side=int(d["leg"][t]), eta_ms=float(d["eta"][t]))
                ids = geometry(model, row["side"])
                orig = None
                seen = {}
                for a in ARMS:
                    buf = read(a, "pose")
                    pose = np.frombuffer(buf, "<f8").reshape(-1, 37)
                    if orig is None:
                        orig = pose
                        lip = min(banks, key=lambda bank: abs(bank - pose[t, 1]))
                        row.update(lip_m=lip, bank=banks.index(lip) + 1)
                    prefix(orig, pose, t)
                    window = pose[t : t + HORIZON + 1]
                    if len(window) != HORIZON + 1:
                        row["arms"][a] = None
                        continue
                    key = sha256(window.tobytes()).hexdigest()
                    if key not in seen:
                        seen[key] = evaluate(
                            model, data, ids, window, lip, row["eta_ms"]
                        )
                    d2 = columns(
                        read(a, "diag"),
                        "trigger skip leg eta shadowValid supportProb shadowLift".split(),
                    )
                    t2 = np.flatnonzero((d2["trigger"] >= 0) & (d2["skip"] == 0))
                    require(
                        len(t2) > 0
                        and t == t2[0]
                        and d2["leg"][t] == row["side"]
                        and d2["eta"][t] == row["eta_ms"],
                        "First action mismatch",
                    )
                    eta = row["eta_ms"]
                    idx = eta / 2
                    # Index 0 is the pre-step planning pose; position samples
                    # at integer multiples of 2 ms are integrated states.
                    z = window[:, 3]
                    fz = ("left" if row["side"] == 1 else "right") + "_support_fz"
                    force = columns(read(a, "csv"), [fz])[fz][t : t + 100]
                    row["arms"][a] = dict(
                        seen[key],
                        signature=key,
                        shadow=bool(d2["shadowValid"][t]),
                        support=float(d2["supportProb"][t]),
                        prediction_mm=float(d2["shadowLift"][t]),
                        z_eta_mm=1000.0
                        * float(np.interp(idx, np.arange(len(z)), z) - z[0]),
                        peak_support_n=float(force.max()),
                    )
    summary = stats(rows)
    write_json(
        OUT,
        dict(
            rows=rows,
            summary=summary,
            source_sha256=sha(Path(__file__)),
            summary_sha256=sha(ev.ROOT / "summary.json"),
            matrix_sha256=doc["matrix_sha256"],
            scope="New routes. Same first accepted Strata clock, initial pose and foot. Far lip closest to the shared initial pelvis x, at deck height. Seven capsules. No intersection or truncated windows receive no clearance score. 240 ms from plan acceptance. Near restricts to ETA +/-24 ms. 2 ms hull is a conservative linear interpolation diagnostic, not a contact sensor or exact continuous-time bound on curved motion.",
        ),
    )
    print(summary["scores"])
    print(summary["pairs"]["accord_vs_release"], summary["pelvis"])


if __name__ == "__main__":
    run()
