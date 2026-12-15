"""Rebuild the published screening decision from portable evidence, without simulation binaries."""
import csv
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pytest

from tools import relay_review as viewer
from tools import report_relay as report

ROOT = Path(__file__).resolve().parents[1]/"review/g1-relay"


def read(name):
    return json.loads((ROOT/(name+".json")).read_bytes())


def scores():
    with (ROOT/"scores.csv").open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k in (*report.METRICS, "drop"):
            if r[k]:
                r[k] = viewer.truth(r[k])
        for k in ("ticks", "wall_ms", *report.EXTRA[2:]):
            r[k] = int(r[k]) if r[k] else None
        for k in ("saturated_joint_fraction", "peak_torque_request_over_limit"):
            r[k] = float(r[k])
    return rows


def test_published_pairs_and_decision():
    rows = scores()
    stats = report.summarize(rows[::-1])
    audit, replay, timing = read("summary"), read("replay"), read("timing")
    assert audit["stats"] == stats
    assert audit["screen"] == report.ev.SCREEN
    assert audit["audit"]["matrix_sha256"] == replay["matrix_sha256"] == report.MATRIX
    assert [(stats[k]["n"], stats[k]["pairs"]["guard_vs_horizon"]["identical"])
            for k in ("primary", "noise", "regression", "nongap")] == [(20,20), (10,10), (6,6), (12,12)]
    assert stats["primary"]["pairs"]["relay_vs_horizon"]["clean_pass"]["net"] == -2
    decision = report.decide(stats, replay, timing, read("relay_realtime"))
    assert all(audit[k] == value for k, value in decision.items())
    assert not audit["meets_screen"] and not audit["promote"]
    assert audit["checks"]["onnx"] and not audit["checks"]["coherent"]


def test_contact_partition_counts_each_tick_once():
    a = np.zeros((6, 11))
    a[:, 2] = [3, 1, 0, 1, 2, 4]
    a[2, 1] = 4
    assert report.wall_timing(a)["before_wall_clip_ms"] == 10
    a[1, 7:9] = 1
    a[4, 8] = 1
    assert report.wall_timing(a) == dict(first_wall_ms=4, peak_ms=6, before_wall_clip_ms=2,
                                         on_wall_clip_ms=4, after_wall_clip_ms=4)


def test_incomplete_unpaired_and_misaligned_trials_rejected():
    rows = scores()
    with pytest.raises(ValueError):
        report.summarize(rows[:-1]+[rows[0]])
    i = next(i for i, r in enumerate(rows) if r["scene"] == "gap")
    for alteration in (dict(common_ms=rows[i]["common_ms"]-2), dict(common_clip_ms=1),
                       dict(profile="unexpected"), dict(peak_torque_request_over_limit=float("nan")),
                       dict(wall_ms=3), dict(passed=True, fall=True)):
        bad = rows.copy()
        bad[i] = dict(rows[i], **alteration)
        with pytest.raises(ValueError):
            report.summarize(bad)


def test_policy_trace_and_measured_deadlines():
    replay, timing = read("replay"), read("timing")
    assert replay["overall"]["frames"] == 12820
    rows = scores()
    for r in replay["episodes"]:
        trial = next(x for x in rows if (x["actor"], x["case"]) == (r["actor"], r["case"]))
        trial["trace_sha256"] = r["trace_sha256"]
    report.verify_packets(rows, replay)
    for key in ("direct", "relay"):
        rt = read(key+"_realtime")
        report.verify_timing(ROOT/"timing.csv", timing, rt, key, replay["episodes"])
        rt["modes"]["host"]["adaptive"]["stop_episodes"] += 1
        with pytest.raises(ValueError, match="reconstruction"):
            report.verify_timing(ROOT/"timing.csv", timing, rt, key, replay["episodes"])
    replay["episodes"][0]["frames"] -= 1
    with pytest.raises(ValueError, match="policy trace"):
        report.verify_packets(rows, replay)


def test_portable_review_integrity():
    files = {name: (ROOT/name).read_bytes() for name in viewer.evidence(ROOT)}
    assert set(read("summary")["evidence"]) == set(files)-{"summary.json", "scores.csv"}
    data = viewer.payload(files)
    assert viewer.render(data, files) == (ROOT/"index.html").read_bytes()
    assert len(data["delays"]) == 4
    assert read("demo")["files"]["comparison.gif"] == sha256(files["comparison.gif"]).hexdigest()
    with pytest.raises(ValueError, match="Changed evidence"):
        viewer.payload(dict(files, **{"timing.csv": b"changed"}))
