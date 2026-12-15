"""Explain >0.95 N m changes using the packet actually installed on that tick."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
import numpy as np
from tools import bridge_drive as d
from tools import pulse_drive as p
from tools.arc_inverse import ROOT, check, digest

REPORT = ROOT / "review/g1-bridge/drive_events.json"
LIMIT = 0.950001


def classify(rx, permit, actual):
    """For each joint, clamp its previous effort to this tick's signed authority."""
    previous = np.vstack((np.zeros((1, 3)), actual[:-1]))
    nearest = np.clip(previous, np.minimum(0.0, permit), np.maximum(0.0, permit))
    required = np.abs(nearest - previous)
    steps = np.abs(actual - previous)
    check(
        np.all((permit * actual >= 0.0) & (np.abs(actual) <= np.abs(permit))),
        "Authority violation",
    )
    advance = np.diff(rx, prepend=0)
    check(np.all(advance >= 0), "Nonmonotonic delivery")
    events = {}
    for tick, axis in np.argwhere(steps > LIMIT):
        k = (int(tick), int(axis))
        kind = (
            "hold" if advance[tick] == 0 else "skip" if advance[tick] > 1 else "single"
        )
        reason = (
            "zero"
            if permit[k] == 0.0
            else "reverse"
            if permit[k] * previous[k] < 0.0
            else "shrink"
        )
        if required[k] <= LIMIT:
            reason = "other"
        events[k] = (kind, reason, float(steps[k]), float(required[k]))
    return events


def compare(rx, prior, after):
    events = []
    for z in (prior, after):
        check(np.array_equal(z[:, 11], rx), "Packet identity drift")
        events.append(classify(rx, z[rx, 1:9:3], z[:, 12:15]))
    before, now = events
    rows = []
    for tick, axis in sorted(set(before) | set(now)):
        k = (tick, axis)
        source = now.get(k, before.get(k))
        rows.append(
            [
                tick,
                axis,
                int(rx[tick]),
                int(rx[tick] - rx[tick - 1]),
                source[0],
                list(before[k][1:]) if k in before else None,
                list(now[k][1:]) if k in now else None,
            ]
        )
    return rows


def summarize(items):
    result = {}
    for group in ("all", *d.GROUPS):
        selected = [r for r in items if group in ("all", r["profile"])]
        stats = {}
        for name, select in (
            ("pulse", lambda a, b: a),
            ("bridge", lambda a, b: b),
            ("added", lambda a, b: b if a is None else None),
            ("removed", lambda a, b: a if b is None else None),
        ):
            counts = Counter()
            peak = 0.0
            for r in selected:
                for tick, axis, rx, advance, kind, old, new in r["events"]:
                    value = select(old, new)
                    if value is None:
                        continue
                    reason, change, required = value
                    check(
                        required <= change + 1e-6 and change > LIMIT,
                        "Incorrect projection",
                    )
                    check(
                        (required > LIMIT) == (reason != "other"),
                        "Incorrect attribution",
                    )
                    counts.update(
                        ("total", kind, reason, ("hip", "knee", "ankle")[axis])
                    )
                    peak = max(peak, change)
            stats[name] = dict(counts, peak_nm=peak)
        result[group] = stats
    return result


def study():
    doc = json.loads(d.REPORT.read_bytes())
    reference = json.loads(p.REPORT.read_bytes())
    traces, links, src = p.history()
    check(src == doc["history"], "Packet history drift")
    jobs = [
        j
        for j in p.heldout(reference["geometry"], links)
        if j[0]["profile"] in d.GROUPS
    ]
    jobs += list(d.new_links(jobs))
    payload = p.old.pack(p.tide.previous()["geometry"], jobs, p.SHAPES, traces)
    result = {}
    with d.engine() as native, d.engine(True) as ablation:
        ablation.set(np.zeros(12))
        base = p.run(native, "background", payload)
        for ms in (0, 8, 16):
            key = f"lag_{ms}ms"
            frozen = (
                doc["rows"][key]
                if ms
                else [r for r in doc["rows"]["reference"] if r["profile"] in d.GROUPS]
                + doc["rows"]["new_links"]
            )
            for lib in (native, ablation):
                lib.latency(ms // 2)
            pulse = p.run(ablation, "pulse", payload)
            bridge = p.run(native, "pulse", payload)
            cursor = 0
            items = []
            for (tag, cfg, g, ref, delay), r in zip(jobs, frozen, strict=True):
                sl = slice(cursor, cursor + len(delay))
                cursor += len(delay)
                check(d.tag_of(r) == d.tag_of(tag), "Case order drift")
                for name, z in (("pulse", pulse), ("bridge", bridge)):
                    metrics = d.compare_case(z[sl], base[sl], tag, ref, delay)
                    check(
                        all(abs(v - r[name][k]) < 1e-8 for k, v in metrics.items()),
                        "Transfer changed",
                    )
                events = compare(p.tide.span.received(delay), pulse[sl], bridge[sl])
                items.append(dict(d.tag_of(r), events=events))
            result[key] = dict(rows=items, summary=summarize(items))
    return dict(
        series=result,
        sources={
            str(f.relative_to(ROOT).as_posix()): digest(f)
            for f in (Path(__file__), d.HEADER, d.REPORT, Path(d.__file__))
        },
        fields=[
            "tick",
            "axis_hip_knee_ankle",
            "installed_send_tick",
            "advanced_ticks",
            "transport",
            "pulse",
            "bridge",
        ],
        event_fields=["cause", "actual_change_nm", "minimum_required_change_nm"],
        unit="2 ms per tick. Packet advance >1 skips intermediate sends. Required distance uses that arm's own previous installed torque and current signed permit. No assumption that old packets were lost.",
        limits="Paired differences are associated with prior feedback adjustments. A required drop at installation cannot establish which earlier decision caused it.",
    )


if __name__ == "__main__":
    report = study()
    REPORT.write_bytes(
        (json.dumps(report, separators=(",", ":"), allow_nan=False) + "\n").encode()
    )
    for name, r in report["series"].items():
        print(name, r["summary"]["all"])
