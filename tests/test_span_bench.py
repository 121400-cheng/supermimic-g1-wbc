"""Span host timing strata, source integrity and budget semantics."""

from pathlib import Path
import hashlib
import json

import numpy as np
import pytest

from tools import span_bench as bench


def test_timer_and_budget_boundaries():
    v = np.array([75, 125, bench.BUDGET_NS, bench.BUDGET_NS + 1, 2 * bench.BUDGET_NS])
    s = bench.stats(v)
    assert s["n"] == 5 and s["p50_ns"] == bench.BUDGET_NS
    assert s["max_ns"] == 2 * bench.BUDGET_NS
    assert s["over_2ms"] == 2 and s["at_least_2ms"] == 3
    with pytest.raises(ValueError):
        bench.stats(np.array([]))
    with pytest.raises(ValueError):
        bench.stats(np.array([-1]))


def test_trigger_disposition_and_mask_drift():
    data = np.zeros((2, 6, 11), dtype=np.uint64)
    data[:, :, 6] = 1
    data[:, :, 7] = [0, 1, 2, 2, 0, 0]
    data[:, :, 8] = [0, 1, 0, 1, 0, 2]
    data[:, :, 9] = [0, 1, 0, 1, 0, 0]
    data[:, :, 10] = [0, 0, 0, 4, 0, 5]
    permit = np.ones(6, bool)
    result = bench.summarize(data, permit, [(6, 3, 2)])
    assert result["unique_ticks"] == dict(
        all=6, plan=1, blocked=1, ordinary=3, other_refused=1, motion=1, idle=2
    )
    with pytest.raises(ValueError, match="trace changed"):
        bench.summarize(data, permit, [(6, 3, 3)])
    data[1, 5, 10] = 0
    with pytest.raises(ValueError, match="drift"):
        bench.summarize(data, permit, [(6, 3, 2)])
    data[:, 5, 10] = 5
    data[:, 5, 7] = 2
    with pytest.raises(ValueError, match="disposition"):
        bench.summarize(data, permit, [(6, 3, 2)])


def test_saved_timing_and_history():
    doc = json.loads(bench.REPORT.read_bytes())
    assert doc["source_sha256"] == bench.digest(Path(bench.__file__))
    assert (
        doc["probe_sha256"] == hashlib.sha256(bench.SOURCE.encode("ascii")).hexdigest()
    )
    assert doc["fit_sha256"] == bench.digest(bench.fit.REPORT)
    assert doc["arc_bench_sha256"] == bench.digest(Path(bench.previous.__file__))
    assert doc["capture_sha256"] == bench.fit.INDEX
    for file, digest in doc["headers"].items():
        assert bench.digest(Path(file)) == digest
    original = json.loads(bench.fit.REPORT.read_bytes())
    history = [r for r in original["episodes"] if r["actor"].startswith("relay_")]
    counts = doc["unique_ticks"]
    assert len(history) == doc["episodes"] == 82
    assert sum(r["ticks"] for r in history) == counts["all"]
    assert (
        sum(r["adaptive"]["alarms"] for r in history)
        == counts["plan"] + counts["blocked"] + counts["other_refused"]
    )
    assert counts["ordinary"] == counts["motion"] + counts["idle"]
    assert (
        counts["all"]
        == counts["ordinary"]
        + counts["blocked"]
        + counts["plan"]
        + counts["other_refused"]
    )
    assert doc["refusals"]["5"] == counts["blocked"]
    assert len(doc["host"]["rounds"]) == doc["repeats"] + doc["warmup"]
    for kind, stats in doc["pooled"].items():
        for label, entry in stats.items():
            assert entry["n"] == counts[kind] * doc["repeats"]
            assert 0 <= entry["p50_ns"] <= entry["p99_ns"] <= entry["max_ns"]
            assert entry["max_ns"] == max(
                r[kind][label]["max_ns"] for r in doc["rounds"]
            )
            assert entry["over_2ms"] == sum(
                r[kind][label]["over_2ms"] for r in doc["rounds"]
            )
            assert 0 <= entry["over_2ms"] <= entry["at_least_2ms"] <= entry["n"]
        for key in ("p50_ns", "p99_ns", "max_ns"):
            assert (
                stats["chain"][key]
                >= stats["adaptive_chain"][key]
                >= stats["planner_drive"][key]
            )
