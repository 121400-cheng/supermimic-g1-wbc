"""Offline, strictly pre-wall approach data and geometric swing-entry comparisons."""

from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
import re

import numpy as np

from tools.foothold_phase import SIDES, read_csv, sha, validate, verify

LEADS = (500, 400, 300, 200)
HZ = 500
MIN_LOAD = 20.0
DWELL = 20
MARGIN = 0.03
HISTORY = 10
V_MIN = 1.0


def first_index(mask):
    indices = np.flatnonzero(mask)
    return int(indices[0]) if len(indices) else len(mask)


def side_other(s):
    return SIDES[1 - SIDES.index(s)]


def prewall(d, gaps):
    """The contact time/foot and nearest opening are retrospective labels only."""
    t = first_index((d["left_wall"] > 0) | (d["right_wall"] > 0))
    if not t or t == len(d):
        return []
    rows = []
    for f in SIDES:
        if not d[f + "_wall"][t]:
            continue
        gap = int(np.argmin(abs(gaps - d[f + "_ankle_x"][t - 1]))) // 2
        near, far = gaps[gap]
        for ms in LEADS:
            k = t - ms // 2
            if k < 0:
                continue
            row = dict(wall_foot=f, opening=gap + 1, wall_s=d["t"][t], lead_ms=ms, time_s=d["t"][k])
            for name, side in (("wall", f), ("other", side_other(f))):
                fz = d[side + "_support_fz"][k]
                row[name + "_near_mm"] = 1000 * (near - d[side + "_ankle_x"][k])
                row[name + "_far_mm"] = 1000 * (far - d[side + "_ankle_x"][k])
                row[name + "_load_N"] = fz
                row[name + "_center_near_mm"] = (
                    1000 * (near - d[side + "_support_x"][k]) if fz >= MIN_LOAD else None
                )
            rows.append(row)
    return rows


def swing_entries(data, near, end):
    """First positively moving, unloaded ankle crossing before any wall, pit or terminal tick."""
    candidates = []
    for side in SIDES:
        x = data[side + "_ankle_x"][:end]
        if len(x) <= HISTORY:
            continue
        fast = x[HISTORY:] - x[:-HISTORY] > V_MIN * HISTORY / HZ
        unloaded = data[side + "_support_fz"][HISTORY:end] < MIN_LOAD
        crossed = (x[HISTORY - 1 : -1] < near) & (x[HISTORY:] >= near)
        hits = np.flatnonzero(crossed & fast & unloaded)
        if len(hits):
            candidates.append((int(hits[0]) + HISTORY, side))
    return sorted(candidates)


def qualified_support(data, side, begin, end, far, limit):
    """Credit once, only after 40 ms consecutive interior load and before a terminal event."""
    x = data[side + "_support_x"][begin:end]
    if len(x) < DWELL:
        return None
    loaded = data[side + "_support_fz"][begin:end] >= MIN_LOAD
    ok = loaded & (x >= far + MARGIN) & (x < limit - MARGIN)
    starts = np.flatnonzero(np.convolve(ok.astype(int), np.ones(DWELL), "valid") == DWELL)
    return int(begin + starts[0] + DWELL - 1) if len(starts) else None


def entering(d, gaps, opening):
    """Compare at a common approach landmark, also available for non-wall trials."""
    near, far = gaps[opening - 1]
    end = first_index(
        (d["left_wall"] > 0)
        | (d["right_wall"] > 0)
        | (d["left_pit"] > 0)
        | (d["right_pit"] > 0)
        | (d["survived"] == 0)
        | (d["stop"] > 0)
    )
    candidates = swing_entries(d, near, end)
    if not candidates:
        return dict(eligible=False, reason="no_preincident_swing")
    k, f = candidates[0]
    if len(candidates) > 1 and candidates[1][0] == k:
        return dict(eligible=False, reason="two_simultaneous")
    if k < 50:
        return dict(eligible=False, reason="short_history")
    o = side_other(f)
    limit = gaps[1, 0] if opening == 1 else np.inf
    loads = [qualified_support(d, s, k, end, far, limit) for s in (f, o)]
    ok = all(i is not None for i in loads)
    x, z = d[f + "_ankle_x"], d[f + "_sole_z"]
    behind = near - d[o + "_ankle_x"][k]
    fz = d[o + "_support_fz"][k]
    center = d[o + "_support_x"][k]
    return dict(
        eligible=True,
        reason="",
        swing=f,
        t_s=d["t"][k],
        both=ok,
        both_ms=(max(loads) - k) * 2 if ok else None,
        swing_landed=loads[0] is not None,
        other_landed=loads[1] is not None,
        stance_near_mm=1000 * behind,
        required_mm=1000 * (far + MARGIN - d[o + "_ankle_x"][k]),
        stance_fz_N=fz,
        stance_center_mm=1000 * (near - center) if fz >= MIN_LOAD else None,
        stance_100ms_mm=1000 * (near - d[o + "_ankle_x"][k - 50]),
        sole_mm=1000 * z[k],
        sole_50ms_mm=1000 * z[k - 25],
        sole_100ms_mm=1000 * z[k - 50],
        vx_m_s=(x[k] - x[k - HISTORY]) * HZ / HISTORY,
        vz_m_s=(z[k] - z[k - HISTORY]) * HZ / HISTORY,
        base_speed_m_s=d["vx_heading"][k],
    )


def med(rows, key):
    values = [r[key] for r in rows if r[key] is not None]
    return float(np.median(values)) if values else None


def describe(rows):
    return dict(
        n=len(rows),
        support=sum(int(r["stance_fz_N"] >= MIN_LOAD) for r in rows),
        support_center_within_2mm=sum(
            int(r["stance_center_mm"] is not None and abs(r["stance_center_mm"]) <= 2) for r in rows
        ),
        median={
            k: med(rows, k)
            for k in (
                "stance_near_mm",
                "required_mm",
                "stance_fz_N",
                "stance_center_mm",
                "stance_100ms_mm",
                "sole_mm",
                "sole_50ms_mm",
                "sole_100ms_mm",
                "vx_m_s",
                "vz_m_s",
                "base_speed_m_s",
            )
        },
    )


def summarize(entries, events):
    result = {}
    for opening in (1, 2):
        raw = [r for r in entries if r["opening"] == opening]
        active = [r for r in raw if r["eligible"]]
        own = dict(
            total=len(raw),
            eligible=len(active),
            both=describe([r for r in active if r["both"]]),
            other=describe([r for r in active if not r["both"]]),
        )
        # Exploratory thresholds from the historical analysis. Never used to filter exposures.
        for mm in (120, 150):
            part = [r for r in active if r["stance_near_mm"] >= mm]
            own[f"at_least_{mm}mm"] = dict(n=len(part), both=sum(r["both"] for r in part))
        result[f"opening_{opening}"] = own
    result["prewall"] = {}
    for ms in LEADS:
        matched = [r for r in events if r["lead_ms"] == ms]
        result["prewall"][str(ms)] = dict(
            n=len(matched),
            **{
                side: dict(
                    loaded=sum(int(r[side + "_load_N"] >= MIN_LOAD) for r in matched),
                    median_near_mm=med(matched, side + "_near_mm"),
                    median_fz_N=med(matched, side + "_load_N"),
                    median_loaded_center_near_mm=med(matched, side + "_center_near_mm"),
                )
                for side in ("wall", "other")
            },
        )
    return result


def within_case(entries):
    """Compare groups of runs in the same case, not matched failures and successes at different widths."""
    grouped = defaultdict(list)
    for r in entries:
        if r["eligible"]:
            grouped[(r["case"], r["opening"], r["split"])].append(r)
    paired = []
    for (case, opening, split), rows in sorted(grouped.items()):
        yes = [r for r in rows if r["both"]]
        no = [r for r in rows if not r["both"]]
        if not yes or not no:
            continue
        diff = {
            "diff_" + k: med(yes, k) - med(no, k)
            for k in ("sole_mm", "sole_100ms_mm", "stance_near_mm", "required_mm", "vx_m_s", "vz_m_s")
        }
        paired.append(
            dict(case=case, opening=opening, split=split, n_both=len(yes), n_other=len(no), **diff)
        )
    return paired


def read_source(label, folder, actor_group):
    root = Path(folder)
    if root.name == "summary.json":
        root = root.parent
    summary, matrix = root / "summary.json", root / "matrix.json"
    doc = json.loads(summary.read_bytes())
    if not doc["complete"]:
        raise ValueError("Incomplete evaluation")
    verify(matrix, doc["matrix_sha256"])
    frozen = json.loads(matrix.read_bytes())
    protocol = frozen["protocol"]
    if protocol["physics_hz"] != 500:
        raise ValueError("Expected 500 Hz")
    cases = {c["case"]: c for c in protocol["cases"] if c["scene"] == "gap" and c["profile"] != "wait"}
    scenes = {c["course"]: frozen["scenes"][c["course"]] for c in cases.values()}
    for key, item in scenes.items():
        verify(root / (key + ".mjb"), item["sha256"])
    actors = {a for a in doc["models"] if not actor_group or re.sub(r"_s\d+$", "", a) == actor_group}
    entries, pre, seen = [], [], set()
    for r in doc["episodes"]:
        if r["actor"] not in actors or r["case"] not in cases:
            continue
        key = (r["actor"], r["case"])
        if key in seen or any(r[k] != v for k, v in cases[r["case"]].items()):
            raise ValueError(f"Repeated or modified case {key}")
        seen.add(key)
        path = root / r["csv"]
        verify(path, r["csv_sha256"])
        d, g = validate(read_csv(path), scenes[r["course"]]["gaps_m"])
        if len(d) != r["ticks"] or bool((d["left_wall"] + d["right_wall"]).any()) != r["wall"]:
            raise ValueError(f"Unexpected episode data: {key}")
        base = dict(
            group=label or re.sub(r"_s\d+$", "", r["actor"]),
            actor=r["actor"],
            case=r["case"],
            split=r.get("split", "unassigned"),
            profile=r["profile"],
            passed=r["passed"],
            clean_pass=r["clean_pass"],
            wall=r["wall"],
        )
        if not np.isfinite(d["vx_heading"]).all():
            raise ValueError("Nonfinite speed")
        for opening in (1, 2):
            entry = entering(d, g, opening)
            entries.append(dict(**base, opening=opening, csv_sha256=r["csv_sha256"], **entry))
        pre.extend(dict(**base, **event) for event in prewall(d, g))
    if not seen or seen != {(a, c) for a in actors for c in cases}:
        raise ValueError("Expected complete model × gap matrix")
    return (
        entries,
        pre,
        dict(
            root=str(root),
            actors=sorted(actors),
            matrix_sha256=sha(matrix),
            summary_sha256=sha(summary),
            scenes=scenes,
            cases=cases,
        ),
    )


def dump(path, rows):
    if not rows:
        return
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("x", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def run(sources, out):
    out = Path(out)
    if out.exists():
        raise FileExistsError(out)
    origins = []
    entries = []
    pre = []
    reference = None
    for source in sources:
        e, p, origin = read_source(*source)
        frozen = (origin.pop("cases"), origin["scenes"])
        if reference is not None and frozen != reference:
            raise ValueError("Cannot pool different case definitions or geometry")
        reference = frozen
        entries.extend(e)
        pre.extend(p)
        origins.append(origin)
    if len({(r["group"], r["actor"], r["case"], r["opening"]) for r in entries}) != len(entries):
        raise ValueError("Repeated source")
    groups = {}
    for name in sorted({r["group"] for r in entries}):
        e = [r for r in entries if r["group"] == name]
        p = [r for r in pre if r["group"] == name]
        groups[name] = dict(
            all=summarize(e, p),
            by_split={
                split: summarize(
                    [r for r in e if r["split"] == split], [r for r in p if r["split"] == split]
                )
                for split in sorted({r["split"] for r in e})
            },
        )
    pairs = within_case(entries)
    result = dict(
        sources=origins,
        source_lf_sha256={
            f.name: hashlib.sha256(f.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
            for f in (Path(__file__), Path(__file__).with_name("foothold_phase.py"))
        },
        protocol=dict(
            min_force_N=MIN_LOAD,
            dwell_ticks=DWELL,
            margin_m=MARGIN,
            min_swing_speed=V_MIN,
            difference_ticks=HISTORY,
            leads_ms=LEADS,
        ),
        groups=groups,
        pooled=summarize(entries, pre),
    )
    out.mkdir(parents=True)
    dump(out / "entries.csv", entries)
    dump(out / "prewall.csv", pre)
    dump(out / "paired.csv", pairs)
    result["artifacts"] = {f.name: sha(f) for f in out.glob("*.csv")}
    with (out / "summary.json").open("x", encoding="utf-8", newline="\n") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")
    print("first opening", result["pooled"]["opening_1"])
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--source", nargs=3, action="append", metavar=("LABEL", "EVAL", "ACTOR_GROUP"))
    source.add_argument("--eval", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.source or [(None, args.eval, None)], args.output)
