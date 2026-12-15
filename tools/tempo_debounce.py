"""Post-hoc opposite-foot reloading sensitivity. Does not change the Tempo screen."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
import numpy as np
from tools import tempo_contact as contact
from tools.tempo_contact import ev, columns, require, check, sha

OUT = ev.REVIEW / "debounce.json"
ORIGINAL = ev.REVIEW / "tempo.json"
UNLOAD = 10  # 20 ms of consecutive subthreshold measurements
TICK = 2
WINDOW = 300
WIDTH = 5
THRESHOLD = 40


def reloads(other, first, touch):
    """Both clocks start at the same first-foot onset. Zero means none; None means missing."""
    require(len(other) == len(first), "Unaligned feet")
    raw = contact.transfer(other, touch)
    result = dict(
        raw_ms=raw,
        filtered_ms=None,
        raw_unload_ms=None,
        loaded_at_touch=None,
        first_still_loaded=None,
    )
    if touch is not None:
        result["loaded_at_touch"] = bool(other[touch] >= THRESHOLD)
    if raw is None:
        return result
    on = other >= THRESHOLD
    end = touch + WINDOW
    require(end < len(other), "Incomplete observation")
    valid = 0
    if raw:
        idx = touch + raw // TICK
        last = np.flatnonzero(on[:idx])
        # Lower bound if the foot was never loaded earlier in the recorded trace.
        result["raw_unload_ms"] = TICK * (idx - 1 - int(last[-1]) if len(last) else idx)
        result["first_still_loaded"] = bool(first[idx] >= THRESHOLD)
    # The off-run may start before the reference touchdown. Confirmation must
    # finish by 600 ms. Missing prehistory cannot establish a full 20 ms.
    for i in range(max(touch + 1, UNLOAD), end - WIDTH + 2):
        if on[i] and not on[i - UNLOAD : i].any() and on[i : i + WIDTH].all():
            valid = TICK * (i - touch)
            break
    result["filtered_ms"] = valid
    return result


def event(args):
    row, index = args
    entry = row["contact"]
    stamp = None if not entry else entry["alarm_ms"]
    side = None if not entry else entry["foot"]
    out = dict(
        case=row["case"],
        seed=row["seed"],
        group=row["group"],
        alarm_ms=stamp,
        foot=side,
        arms={},
    )
    for arm in ev.ARMS:
        info = row["arms"][arm]
        trial = index[row["case"], arm + "_" + row["seed"]]
        csv = (ev.ROOT / trial["csv"]).read_bytes()
        require(
            sha256(csv).hexdigest() == trial["csv_sha256"] == info["csv_sha256"],
            "CSV changed",
        )
        p = columns(csv, contact.SIDES)
        require(
            len(p[contact.SIDES[0]]) == info["ticks"] == trial["ticks"], "Length drift"
        )
        if entry:
            require(side in (0, 1) and stamp % TICK == 0, "Bad alarm frame")
            first, other = p[contact.SIDES[side]], p[contact.SIDES[1 - side]]
            t = contact.onset(first, stamp // TICK)
            result = reloads(other, first, t)
            when = (t + 1) * TICK if t is not None else None
            require(
                when == entry["arms"][arm]["touch_ms"]
                and result["raw_ms"] == entry["arms"][arm]["transfer_ms"],
                "Cannot reproduce original timing",
            )
        else:
            when = None
            result = reloads(p[contact.SIDES[0]], p[contact.SIDES[1]], None)
        out["arms"][arm] = dict(touch_ms=when, csv_sha256=info["csv_sha256"], **result)
    return out


def summarize(rows, arm):
    items = [row["arms"][arm] for row in rows]
    raw = [r for r in items if r["raw_ms"]]
    filtered = [r for r in items if r["filtered_ms"]]
    require(
        all(r["raw_ms"] and r["raw_ms"] <= r["filtered_ms"] for r in filtered),
        "Filtered event precedes original",
    )
    return dict(
        n=len(rows),
        alarms=sum(r["alarm_ms"] is not None for r in rows),
        touches=sum(r["touch_ms"] is not None for r in items),
        complete=sum(r["raw_ms"] is not None for r in items),
        raw_n=len(raw),
        raw_ms=median(r["raw_ms"] for r in raw) if raw else None,
        filtered_n=len(filtered),
        filtered_ms=median(r["filtered_ms"] for r in filtered) if filtered else None,
        short_unload_n=sum(r["raw_unload_ms"] < TICK * UNLOAD for r in raw),
        already_loaded_n=sum(r["loaded_at_touch"] for r in raw),
        first_still_loaded_n=sum(r["first_still_loaded"] for r in raw),
        raw_under_20ms_n=sum(r["raw_ms"] < 20 for r in raw),
        unchanged_n=sum(r["filtered_ms"] == r["raw_ms"] for r in raw),
        delayed_n=sum(r["filtered_ms"] > r["raw_ms"] for r in raw),
        lost_n=sum(r["filtered_ms"] == 0 for r in raw),
    )


def compare(rows, a, b):
    out = {}
    for key in ("raw_ms", "filtered_ms"):
        both = [(r["arms"][a][key], r["arms"][b][key]) for r in rows]
        diff = [u - v for u, v in both if u and v]
        out[key] = dict(
            paired_n=len(diff),
            median_delta_ms=median(diff) if diff else None,
            earlier_n=sum(d < 0 for d in diff),
            later_n=sum(d > 0 for d in diff),
            lost_n=sum(bool(v) and not u for u, v in both),
            gained_n=sum(bool(u) and not v for u, v in both),
        )
    return out


def analyze(rows):
    require(
        len(rows) == 50
        and len({(r["case"], r["seed"]) for r in rows}) == 50
        and all(set(r["arms"]) == set(ev.ARMS) for r in rows)
        and all(sum(r["group"] == g for r in rows) == 10 for g in ev.GROUPS),
        "Incomplete new-course panel",
    )
    return dict(
        summary={a: summarize(rows, a) for a in ev.ARMS},
        pairs={a + "_vs_" + b: compare(rows, a, b) for a, b in contact.PAIRS},
        rows=rows,
    )


def run(out=OUT):
    result = json.loads(ORIGINAL.read_bytes())
    root = ev.ROOT
    check(root / "summary.json", result["summary_sha256"])
    check(root / "matrix.json", result["matrix_sha256"])
    check(Path(contact.__file__), result["source_sha256"])
    main = json.loads((root / "summary.json").read_bytes())
    require(
        main["complete"]
        and len(main["episodes"]) == 630
        and main["matrix_sha256"] == result["matrix_sha256"]
        and ev.SCREEN["support_n"]
        == contact.previous.ev.SCREEN["support_n"]
        == THRESHOLD
        and ev.SCREEN["consecutive_ticks"]
        == contact.previous.ev.SCREEN["consecutive_ticks"]
        == WIDTH
        and ev.SCREEN["second_contact_ms"] == WINDOW * TICK,
        "Different experiment",
    )
    index = {(r["case"], r["actor"]): r for r in main["episodes"]}
    subset = [r for r in result["rows"] if r["group"] in ev.GROUPS]
    with ThreadPoolExecutor(2) as pool:
        rows = list(pool.map(event, [(r, index) for r in subset]))
    data = analyze(rows)
    for arm, v in data["summary"].items():
        ref = result["stats"]["gaps"]["arms"][arm]
        require(
            (v["alarms"], v["touches"], v["complete"], v["raw_n"], v["raw_ms"])
            == tuple(
                ref[k]
                for k in ("alarms", "touches", "complete", "transfers", "transfer_ms")
            ),
            "Original counts changed",
        )
    data.update(
        source_sha256=sha(Path(__file__)),
        summary_sha256=result["summary_sha256"],
        matrix_sha256=result["matrix_sha256"],
        tempo_sha256=sha(ORIGINAL),
        dependencies={
            k: sha(Path(k))
            for k in (
                "tools/tempo_contact.py",
                "tools/landing_contact.py",
                "tools/eval_tempo.py",
            )
        },
        protocol=dict(
            tick_ms=TICK,
            threshold_n=THRESHOLD,
            consecutive_ticks=WIDTH,
            prior_unloaded_ticks=UNLOAD,
            window_ms=TICK * WINDOW,
            csv_count=len(rows) * len(ev.ARMS),
            status="Post-hoc sensitivity analysis, independent of promotion criteria. Only the five new courses with five regimes and two policy seeds. Same Relay alarm and first-foot onset throughout.",
            rule="First strictly later opposite-foot upward crossing, with five loaded samples confirmed inside 600 ms. The filtered event also requires ten consecutive samples below 40 N immediately beforehand. That run can start before first-foot onset. If the first candidate fails, later candidates remain eligible.",
            denominators="Null for absent alarm, absent first-foot onset or incomplete follow-up. Zero means no qualifying crossing in a complete window. Medians use positive times. Short-unload, already-loaded, first-still-loaded and under-20-ms counts use raw positives. Pair differences are first arm minus second on jointly positive windows.",
            limits="Threshold crossings do not establish a step, foot clearance, ground-truth swing phase or transfer of body weight. Rows reuse routes and models. No classifier or screen was modified.",
        ),
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes((json.dumps(data, indent=2, allow_nan=False) + "\n").encode())
    print(sha(out))
    for a, r in data["summary"].items():
        print(
            a,
            *(
                r[k]
                for k in (
                    "raw_n",
                    "raw_ms",
                    "filtered_n",
                    "filtered_ms",
                    "short_unload_n",
                )
            ),
        )
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    run(parser.parse_args().out)
