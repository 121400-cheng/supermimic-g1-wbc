"""Check archived pair identities and reconstruct the wall contrasts, without MuJoCo."""

import csv
import io
import math
from pathlib import Path
from statistics import mean

from tools.bridge_review import digest, require, verify_sources
from tools.harbor_handoff.protocol import raw, save_once
from tools.harbor_handoff.review import timing
from tools.harbor_wall import plan
from tools.harbor_wall.measure import SIDES, frame

OUT = plan.OUT


def inspect_window(w, event):
    require(w is not None, "Unmatched contact frame")
    require(
        w["side"] == SIDES[event["side"]]
        and w["ms"] == 2 * (event["tick"] + 1)
        and w["deck"] == event["deck"]
        and w["sign"] == event["sign"],
        "Foot, wall or clock",
    )
    stamps = [s["ms"] for s in w["samples"]]
    require(stamps == list(range(w["ms"] - 10, w["ms"] + 11, 2)), "Incomplete window")
    for s in w["samples"]:
        require(
            s["ms"] == 2 * (s["tick"] + 1)
            and s["stage"] in range(4)
            and (s["stage"] == 0) == (s["swing"] is None)
            and math.isfinite(s["sole_mm"])
            and len(s["fz_n"]) == 2
            and all(s["fz_n"][SIDES.index(foot)] > 60 for foot in s["loaded"]),
            "Contact sample",
        )
        require(
            (s["edge_mm"] is None) == (s["intersecting_capsules"] == 0)
            and (s["edge_mm"] is None or s["edge_mm"] >= s["sole_mm"] - 1e-8),
            "Invalid section",
        )


def verify(rows, g):
    require(tuple(rows) == plan.ARMS, "Missing pair")
    joint, watch = rows["hexpire"], rows["hwatch"]
    ticks = [i for i, _ in g["envelope"]]
    require(joint["rx"] and joint["rx"][0][1] >= g["entry"], "No delivery")
    rx_tick = joint["rx"][0][0]
    for arm, r in rows.items():
        require(
            r["case"] == g["case"]["case"]
            and r["actor"] == arm + "_s2"
            and r["prefix"] == g["prefix"]
            and r["entry_phase"] == joint["entry_phase"]
            and r["entry_phase"]["tick"] == g["entry"],
            "Pre-entry drift",
        )
        if arm in g["references"]:
            require(
                all(r[k] == v for k, v in g["references"][arm].items()),
                "Historical replay drift",
            )
        require(
            r["admissions"] == [e["tick"] for e in r["events"] if e["reason"] == 0]
            and len(r["posts"]) == len(r["events"])
            and all(
                2 * (e["tick"] - t) == e["age"] == 6 and 0 <= e["solver_us"] < math.inf
                for t, e in zip(r["posts"], r["events"], strict=True)
            ),
            "Read clock",
        )
        require([v[0] for v in r["gains"]] == ticks, "Sample times")
        if arm == "hwatch":
            require(
                not any((r["envelope"], r["release"], r["rx"], r["applied"])),
                "Active watch",
            )
        else:
            require(
                r["envelope"] == g["envelope"]
                and r["release"] == g["release"]
                and r["applied"] == ticks
                and r["rx"] == joint["rx"]
                and all(t >= src and src in ticks for t, src in r["rx"]),
                "Exposure changed",
            )
            require(
                r["pose_change_ms"]["hwatch"] == 2 * (rx_tick + 1),
                "Unexpected pose divergence",
            )
        inspect_window(r["matched"], joint["first"])
        first = r["first"]
        require(r["wall"] == (first is not None), "Wall label")
        if first:
            own = r["own"] or r["matched"]
            inspect_window(own, first)
            require(
                frame(own)["wall"]
                and not any(s["wall"] for s in own["samples"][:5])
                and first["candidates"]
                and all(
                    c["deck"] == first["deck"] and c["sign"] == first["sign"]
                    for c in first["candidates"]
                ),
                "Wrong onset",
            )
        else:
            require(
                not r["own"] and not any(s["wall"] for s in r["matched"]["samples"]),
                "Absent onset",
            )
    # These are the actual post-limiter peak position increments of each group.
    for both, base, leg, waist in zip(
        joint["gains"],
        watch["gains"],
        rows["hlegoff"]["gains"],
        rows["hwaistoff"]["gains"],
        strict=True,
    ):
        require(
            0 < both[1] < base[1]
            and 0 < both[2] < base[2]
            and leg[1:] == [base[1], both[2]]
            and waist[1:] == [both[1], base[2]],
            "Mixed intervention",
        )


def summary_row(batch, arm, r):
    event = r["first"]
    anchor = r["matched"]
    prev = frame(anchor, -2)
    own = (r["own"] or anchor) if event else None
    point = frame(own) if own else None
    before = frame(own, -2) if own else None
    return dict(
        width_mm=int(batch),
        mode=arm,
        **{k: r[k] for k in plan.SCORES},
        peak_n=r["peak_n"],
        first_rx_write_ms=2 * r["rx"][0][0] if r["rx"] else None,
        first_wall_ms=own["ms"] if own else None,
        foot=own["side"] if own else None,
        region="+".join(sorted({c["region"] for c in event["candidates"]}))
        if event
        else None,
        stage=point["stage"] if point else None,
        swing=point["swing"] if point else None,
        loaded="+".join(point["loaded"]) if point else None,
        prior_sole_mm=before["sole_mm"] if before else None,
        prior_edge_mm=before["edge_mm"] if before else None,
        onset_sole_mm=point["sole_mm"] if point else None,
        onset_edge_mm=point["edge_mm"] if point else None,
        matched_foot=anchor["side"],
        matched_prior_ms=prev["ms"],
        matched_prior_sole_mm=prev["sole_mm"],
        matched_prior_edge_mm=prev["edge_mm"],
    )


def evaluate(panel, arm):
    reasons = []
    base = [g["hexpire"] for g in panel.values()]
    trial = [g[arm] for g in panel.values()]
    other = "hwaistoff" if arm == "hlegoff" else "hlegoff"
    if not panel["267"][arm]["clean_pass"] or not panel["267"][other]["wall"]:
        reasons.append("267:no_unique_clean_rescue")
    informative = []
    for batch, g in panel.items():
        a, b = g["hexpire"], g[arm]
        write = b["first_rx_write_ms"]
        if a["matched_prior_ms"] <= write:
            if batch == "267":
                reasons.append("267:pre_delivery")
            continue
        if batch != "267":
            informative.append(batch)
        if b["first_wall_ms"] is not None and b["first_wall_ms"] < a["first_wall_ms"]:
            reasons.append(batch + ":earlier_wall")
        diff = b["matched_prior_sole_mm"] - a["matched_prior_sole_mm"]
        if diff < 0 or (batch == "267" and diff == 0):
            reasons.append(batch + ":sole")
        if (
            b["fall"]
            or b["stop"]
            or (a["passed"] and not b["passed"])
            or (a["clean_pass"] and not b["clean_pass"])
        ):
            reasons.append(batch + ":outcome")
    if not informative:
        reasons.append("no_neighbor")
    delta = {
        k: mean(v[k] for v in trial) - mean(v[k] for v in base)
        for k in ("above950", "peak_n", "window_rmse")
    }
    reasons.extend(k for k, v in delta.items() if v > 0)
    return dict(
        eligible=not reasons,
        blocked=reasons,
        post_rx_controls=informative,
        mean_delta=delta,
    )


def report():
    spec = plan.locked()
    build = raw(OUT / "build.json")
    verify_sources(build["sources"])
    tables, receipts, times = {}, {}, []
    assets = None
    for batch, g in spec["groups"].items():
        f = OUT / (batch + ".json")
        doc = raw(f)
        state = doc["resources"]
        require(
            not state["other_simulators"]
            and state["idle_fraction"] > 0.5
            and state["available_kib"] > 3 * 1024**2
            and state["shm_bytes"] > 2 * 1024**3,
            "Preflight",
        )
        require(
            doc["batch"] == batch
            and doc["build"] == digest(OUT / "build.json")
            and doc["scene"] == g["scene"]
            and set(doc["assets"]) == {"relay_s2.onnx", "meta.txt"}
            and (assets is None or doc["assets"] == assets),
            "Source mismatch",
        )
        assets = doc["assets"]
        rows = doc["rows"]
        verify(rows, g)
        receipts[batch] = digest(f)
        tables[batch] = {a: summary_row(batch, a, r) for a, r in rows.items()}
        times.extend(e["solver_us"] for r in rows.values() for e in r["events"])
    results = {arm: evaluate(tables, arm) for arm in plan.ARMS[2:]}
    return (
        dict(
            analysis=digest(Path(__file__)),
            receipts=receipts,
            solver=timing(times, 10000),
            decision=results,
            deployment=False,
        ),
        [r for g in tables.values() for r in g.values()],
    )


def csv_bytes(rows):
    buffer = io.StringIO()
    out = csv.DictWriter(buffer, fieldnames=list(rows[0]), lineterminator="\n")
    out.writeheader()
    out.writerows(rows)
    return buffer.getvalue().encode()


if __name__ == "__main__":
    result, rows = report()
    path = OUT / "scores.csv"
    data = csv_bytes(rows)
    if path.exists():
        require(path.read_bytes() == data, "CSV differs")
    else:
        with path.open("xb") as f:
            f.write(data)
    save_once(OUT / "summary.json", result)
    print(result["solver"], result["decision"])
