"""Tide paired host timing and immutable masks."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
from tools import tide_bench as bench


def trace():
    data = np.zeros((4, 6, 2, 12), dtype=np.uint64)
    data[:, :, :, 1] = 100
    data[:, :, 1, 2] = 35
    data[:, :, :, 3] = 20
    data[:, :, 0, 4] = 50
    data[:, :, 1, 4] = 5
    data[:, :, :, 5] = data[:, :, :, 2:5].sum(-1)
    data[:, :, :, 6] = data[:, :, :, 1] + data[:, :, :, 5]
    data[:, :, :, 7] = 1
    data[:, 0:4, :, 8] = 1
    data[:, 0, :, 9] = 2
    data[:, 0, :, 10] = 1
    data[:, 1, 0, 10] = 1
    data[:, 1, 1, 11] = 5
    data[:, 2, 1, 10] = 1
    data[:, 2, 0, 11] = 3
    data[:, 3, :, 11] = 1
    data[:, 4, :, 10] = 2
    return data, np.ones(6, bool), [(6, 4, 1)]


def test_masks_signed_paired_changes_and_chain_overheads():
    report = bench.summarize(*trace())
    assert report["unique_ticks"] == dict(
        all=6,
        ordinary=2,
        alarm=4,
        both_accepted=1,
        only_span=1,
        only_tide=1,
        neither=1,
        both_moving=1,
        both_idle=1,
    )
    for mask, row in report["pooled"].items():
        assert row["paired_change_ns"]["p50"] == -10
        assert (
            row["paired_change_ns"]["tide_faster"] == report["unique_ticks"][mask] * 4
        )
        assert row["span"]["chain"]["p95_ns"] == 170
        assert row["tide"]["chain"]["p95_ns"] == 160
        assert row["span"]["vertical"]["max_ns"] == 0


def test_packet_integrity_and_order():
    d, p, e = trace()
    with pytest.raises(ValueError, match="alerts"):
        bench.classify(d, p, [(6, 4, 0)])
    for idx, message in (
        ((1, 1, 1, 8), "Nonrepeatable"),
        ((slice(None), 0, 1, 8), "Mismatched"),
        ((0, 2, 0, 5), "clock intervals"),
        ((slice(None), 0, 0, 10), "plan state"),
    ):
        bad = d.copy()
        bad[idx] = 0
        with pytest.raises(ValueError, match=message):
            bench.classify(bad, p, e)


def test_archived_matched_timings():
    d = json.loads(bench.REPORT.read_bytes())
    assert d["probe_sha256"] == hashlib.sha256(bench.SOURCE.encode("ascii")).hexdigest()
    assert all(bench.digest(Path(k)) == v for k, v in d["sources"].items())
    assert d["capture_sha256"] == bench.fit.INDEX
    assert d["fit_sha256"] == bench.digest(bench.fit.REPORT)
    assert d["budget_ns"] == bench.BUDGET_NS == 2000000
    assert d["first_arm"] == list(bench.ORDER) == ["span", "tide", "tide", "span"]
    assert len(d["host"]["rounds"]) == 5 and len(d["by_round"]) == 4
    assert [r["round"] for r in d["host"]["rounds"]] == [-1, 0, 1, 2, 3]
    ref = json.loads(bench.span.REPORT.read_bytes())
    c = d["unique_ticks"]
    assert d["episodes"] == ref["episodes"] == 82
    assert c["all"] == ref["unique_ticks"]["all"] == c["ordinary"] + c["alarm"]
    assert c["both_accepted"] + c["only_span"] == ref["unique_ticks"]["plan"]
    assert (
        c["both_accepted"] + c["only_span"] + c["only_tide"] + c["neither"]
        == c["alarm"]
    )
    for k, entry in d["pooled"].items():
        assert entry["span"]["vertical"]["max_ns"] == 0
        for arm in bench.ARMS:
            for field, v in entry[arm].items():
                assert 0 <= v["p50_ns"] <= v["p95_ns"] <= v["p99_ns"] <= v["max_ns"]
                assert 0 <= v["over_2ms"] <= v["at_least_2ms"] <= v["n"] == 4 * c[k]
                if k in ("all", "both_accepted"):
                    phases = [r[k][arm][field] for r in d["by_round"]]
                    assert all(p["n"] == c[k] for p in phases)
                    assert v["max_ns"] == max(p["max_ns"] for p in phases)
                    assert v["over_2ms"] == sum(p["over_2ms"] for p in phases)
            for q in ("p50_ns", "p99_ns", "max_ns"):
                assert (
                    entry[arm]["chain"][q]
                    >= entry[arm]["post_horizons"][q]
                    >= entry[arm]["planner"][q]
                )
        delta = entry["paired_change_ns"]
        assert delta["p50"] <= delta["p95"] <= delta["p99"]
        assert delta["tide_slower"] + delta["tide_faster"] <= 4 * c[k]
