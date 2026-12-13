"""Use frozen double-gap CSVs to describe strictly pre-wall ground-contact phases."""

from __future__ import annotations

import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import re

import numpy as np

SIDES = ("left", "right")
LEADS_MS = (80, 40, 20, 2)
WINDOW = 40  # 80 ms, including the last available tick
VELOCITY = 10  # 20 ms backward difference
HORIZON = 20  # 40 ms for the separate, fixed-clock exposure audit
FIELDS = ("ankle_x", "sole_z", "support", "support_x", "support_fz", "wall", "pit")
PHASES = ("sparse", "mixed", "loaded")


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def verify(path, expected):
    if sha(path) != expected:
        raise ValueError(f"Source hash mismatch: {path}")


def read_csv(path):
    with path.open(encoding="ascii") as f:
        headers = f.readline().strip().split(",")
        data = np.loadtxt(f, delimiter=",", ndmin=2)
    if len(headers) != data.shape[1] or len(set(headers)) != len(headers):
        raise ValueError(f"Invalid CSV: {path}")
    return data.view([(k, "f8") for k in headers]).ravel()


def validate(data, gaps):
    g = np.asarray(gaps, dtype=float)
    if g.shape != (2, 2) or not np.isfinite(g).all() or np.any(np.diff(g.ravel()) <= 0):
        raise ValueError("Expected two ordered openings")
    fields = {"t", "stop", "survived"} | {s + "_" + f for s in SIDES for f in FIELDS}
    if data.ndim != 1 or not len(data) or not fields.issubset(data.dtype.names or ()):
        raise ValueError("Missing samples or foot telemetry")
    if not all(np.isfinite(data[k]).all() for k in fields):
        raise ValueError("Nonfinite sample")
    if not np.allclose(data["t"], (np.arange(len(data)) + 1) * 0.002, rtol=0.0, atol=1.0e-8):
        raise ValueError("Expected 500 Hz from 2 ms without missing ticks")
    flags = ["stop", "survived"] + [s + "_" + f for f in ("wall", "pit", "support") for s in SIDES]
    if any(not np.isin(data[f], (0.0, 1.0)).all() for f in flags):
        raise ValueError("Flags must be binary")
    for s in SIDES:
        fz = data[s + "_support_fz"]
        # Rounding at exactly 1 N can erase which side of the threshold a flag was on.
        if (fz < 0).any() or np.any(((fz >= 1) != data[s + "_support"]) & (np.abs(fz - 1) > 1.0e-8)):
            raise ValueError("Support flag disagrees with positive normal load")
    stop = np.flatnonzero((data["stop"] == 1) | (data["survived"] == 0))
    return data[: stop[0] + 1] if len(stop) else data, g


def edge(x, gaps):
    gap, side = divmod(int(np.argmin(abs(gaps - x))), 2)
    a, b = gaps[gap]
    return dict(
        gap=gap + 1,
        nearest="near" if not side else "far",
        inside=bool(a < x < b),
        from_near_mm=float((x - a) * 1000),
        to_far_mm=float((b - x) * 1000),
    )


def features(prefix, side, gaps):
    """No impact tick, future support, opposite-foot outcome or action used."""
    if len(prefix) < WINDOW:
        return None
    foot = prefix[-WINDOW:]
    other = "right" if side == "left" else "left"
    x, z, b, contact_x, fz = (foot[side + "_" + f] for f in FIELDS[:5])
    active = b.astype(bool)
    changes = np.flatnonzero(active[1:] != active[:-1]) + 1
    n = int(active.sum())
    vx = float((x[-1] - x[-1 - VELOCITY]) / (VELOCITY * 0.002))
    vz = float((z[-1] - z[-1 - VELOCITY]) / (VELOCITY * 0.002))
    return dict(
        t_sample_s=float(foot["t"][-1]),
        **edge(x[-1], gaps),
        ankle_x_m=float(x[-1]),
        sole_mm=float(z[-1] * 1000),
        low=bool(z[-1] < 0.0),
        vx_m_s=vx,
        vz_m_s=vz,
        fast_descending=vx > 1 and vz < 0,
        forward_rising=vx > 0 and vz > 0,
        support=bool(active[-1]),
        other_support=bool(foot[other + "_support"][-1]),
        support_ticks=n,
        phase="sparse" if n <= 10 else "loaded" if n >= 30 else "mixed",
        transitions=int(len(changes)),
        last_change_ms=int((WINDOW - 1 - changes[-1]) * 2) if len(changes) else None,
        last_change=("on" if active[-1] else "off") if len(changes) else None,
        support_x_m=float(contact_x[-1]) if active[-1] else None,
        support_fz_N=float(fz[-1]),
        mean_support_fz_N=float(fz.mean()),
        ankle_delta_mm=float((x[-1] - foot[other + "_ankle_x"][-1]) * 1000),
    )


def exposure(a, g, hit, sides):
    """At 50 Hz, count each over-gap ankle until the first wall or censoring.

    The first wall in (now, now+40 ms] is a positive label for the foot
    involved. A competing wall or incomplete follow-up is censored.
    """
    out = Counter()
    for k in range(9, hit if hit is not None else len(a), 10):
        for side in SIDES:
            x = a[side + "_ankle_x"][k]
            if not np.any((g[:, 0] < x) & (x < g[:, 1])):
                continue
            state = "low" if a[side + "_sole_z"][k] < 0 else "other"
            if hit is not None and hit <= k + HORIZON:
                label = "hit" if side in sides else "censored"
            elif k + HORIZON >= len(a):
                label = "censored"
            else:
                label = "clear"
            out[state + "_" + label] += 1
    return {
        s + "_" + label: out[s + "_" + label]
        for s in ("low", "other")
        for label in ("hit", "clear", "censored")
    }


def diagnose(data, gaps):
    """Measure both feet when the first contact is simultaneous. Keep wall-free trials."""
    data, g = validate(data, gaps)
    hits = np.flatnonzero((data["left_wall"] == 1) | (data["right_wall"] == 1))
    i = int(hits[0]) if len(hits) else None
    sides = [s for s in SIDES if i is not None and data[s + "_wall"][i]]
    rows = []
    for s in sides:
        for lead in LEADS_MS:
            end = i - lead // 2
            result = features(data[: end + 1], s, g) if end >= 0 else None
            if result is not None:
                rows.append(dict(side=s, lead_ms=lead, **result))
    return dict(
        t_wall_s=float(data["t"][i]) if i is not None else None,
        wall=i is not None,
        first_feet=sides,
        pit=any(data[s + "_pit"].any() for s in SIDES),
        exposure=exposure(data, g, i, sides),
        rows=rows,
    )


def stats(rows):
    out = dict(feet=len(rows))
    if not rows:
        return out
    for field in (
        "inside",
        "low",
        "support",
        "other_support",
        "fast_descending",
        "forward_rising",
        "passed",
    ):
        out[field] = sum(bool(r[field]) for r in rows)
    out.update(
        first_gap=sum(r["gap"] == 1 for r in rows),
        left=sum(r["side"] == "left" for r in rows),
        changed=sum(r["transitions"] > 0 for r in rows),
        support_on=sum(r["last_change"] == "on" for r in rows),
        support_off=sum(r["last_change"] == "off" for r in rows),
    )
    out["median"] = {
        k: float(np.median([r[k] for r in rows]))
        for k in (
            "vx_m_s",
            "vz_m_s",
            "sole_mm",
            "from_near_mm",
            "to_far_mm",
            "support_ticks",
            "mean_support_fz_N",
            "ankle_delta_mm",
        )
    }
    return out


def support_edges(rows, scenes):
    """Locate the vertical-load centroid, not the side-wall collision point."""
    distances = []
    far = mismatch = 0
    for r in rows:
        x = r["support_x_m"]
        if x is None:
            continue
        edges = np.asarray(scenes[r["course"]]["gaps_m"][r["gap"] - 1], dtype=float)
        delta = np.abs(edges - x)
        i = int(np.argmin(delta))
        far += i
        mismatch += int(("near", "far")[i] != r["nearest"])
        distances.append(float(1000 * delta[i]))
    return dict(
        feet=len(distances),
        near=len(distances) - far,
        far=far,
        differs_from_ankle=mismatch,
        within_2mm=sum(d <= 2.0 for d in distances),
        median_mm=float(np.median(distances)) if distances else None,
        max_mm=max(distances, default=None),
    )


def summarize(trials, events, scenes):
    out = dict(episodes=len(trials), ties=sum(len(r["first_feet"].split("+")) == 2 for r in trials))
    for k in ("wall", "pit", "passed", "clean_pass", "fall", "stop"):
        out[k] = sum(bool(r[k]) for r in trials)
    out["exposure"] = {
        k: sum(r[k] for r in trials)
        for k in ("low_hit", "low_clear", "low_censored", "other_hit", "other_clear", "other_censored")
    }
    out["leads"] = {}
    for lead in LEADS_MS:
        rows = [r for r in events if r["lead_ms"] == lead]
        out["leads"][str(lead)] = stats(rows)
        out["leads"][str(lead)]["support_edges"] = support_edges(rows, scenes)
    last = [r for r in events if r["lead_ms"] == 2]
    out["phases"] = {}
    for k in PHASES:
        rows = [r for r in last if r["phase"] == k]
        out["phases"][k] = dict(**stats(rows), support_edges=support_edges(rows, scenes))
    return out


def dump_csv(path, rows):
    if not rows:
        return
    with path.open("x", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def run(root, out):
    root, out = Path(root), Path(out)
    if out.exists():
        raise FileExistsError(out)
    summary, matrix = root / "summary.json", root / "matrix.json"
    report = json.loads(summary.read_bytes())
    if not report["complete"]:
        raise ValueError("Incomplete evaluation")
    verify(matrix, report["matrix_sha256"])
    frozen = json.loads(matrix.read_bytes())
    protocol = frozen["protocol"]
    if protocol["physics_hz"] != 500:
        raise ValueError("Expected 500 Hz physics")
    profiles = protocol.get("primary")
    cases = [
        c
        for c in protocol["cases"]
        if c["scene"] == "gap" and (c["profile"] in profiles if profiles else c["profile"] != "wait")
    ]
    names = {c["case"]: c for c in cases}
    if not cases or len(names) != len(cases):
        raise ValueError("Missing or repeated primary gap cases")
    scenes = {c["course"]: frozen["scenes"][c["course"]] for c in cases}
    for key, scene in scenes.items():
        verify(root / (key + ".mjb"), scene["sha256"])
    trials, events = [], []
    seen = set()
    for row in report["episodes"]:
        if row["case"] not in names:
            continue
        case = names[row["case"]]
        pair = (row["actor"], row["case"])
        if pair in seen or any(row[k] != v for k, v in case.items()):
            raise ValueError(f"Duplicate or modified trial: {pair}")
        seen.add(pair)
        path = root / row["csv"]
        verify(path, row["csv_sha256"])
        data = read_csv(path)
        result = diagnose(data, scenes[row["course"]]["gaps_m"])
        if (
            len(data) != row["ticks"]
            or result["wall"] != row["wall"]
            or result["pit"] != row["pit"]
            or bool(row["passed"] and not (result["pit"] or result["wall"])) != row["clean_pass"]
        ):
            raise ValueError(f"Inconsistent recorded wall or outcome: {pair}")
        base = dict(
            group=re.sub(r"_s\d+$", "", row["actor"]),
            **{
                k: row[k]
                for k in ("actor", "case", "course", "profile", "passed", "clean_pass", "fall", "stop")
            },
            t_wall_s=result["t_wall_s"],
        )
        trials.append(
            dict(
                **base,
                wall=result["wall"],
                pit=result["pit"],
                first_feet="+".join(result["first_feet"]),
                **result["exposure"],
                csv=row["csv"],
                csv_sha256=row["csv_sha256"],
            )
        )
        events.extend(dict(**base, **event) for event in result["rows"])
    if not seen or seen != {(name, c) for name in report["models"] for c in names}:
        raise ValueError("Expected every model x primary gap case")
    group_names = sorted({r["group"] for r in trials})
    groups = {
        group: summarize(
            [r for r in trials if r["group"] == group],
            [r for r in events if r["group"] == group],
            scenes,
        )
        for group in group_names
    }
    audit = dict(
        source=str(root),
        summary_sha256=sha(summary),
        matrix_sha256=sha(matrix),
        script_sha256_lf=hashlib.sha256(Path(__file__).read_bytes().replace(b"\r\n", b"\n")).hexdigest(),
        profiles=sorted({c["profile"] for c in cases}),
        scenes=scenes,
        protocol=dict(
            leads_ms=LEADS_MS,
            window_ms=2 * WINDOW,
            velocity_ms=2 * VELOCITY,
            sparse_max_ticks=10,
            loaded_min_ticks=30,
            exposure_horizon_ms=2 * HORIZON,
        ),
        groups=groups,
    )
    out.mkdir(parents=True)
    dump_csv(out / "events.csv", events)
    dump_csv(out / "trials.csv", trials)
    audit["artifacts"] = {p.name: sha(p) for p in out.glob("*.csv")}
    with (out / "summary.json").open("x", encoding="utf-8", newline="\n") as f:
        json.dump(audit, f, indent=2, allow_nan=False)
        f.write("\n")
    for name, g in groups.items():
        print(
            name,
            {k: g[k] for k in ("episodes", "wall", "passed", "clean_pass")},
            {k: g["phases"][k]["feet"] for k in PHASES},
        )
    return audit


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eval", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.eval, args.output)
