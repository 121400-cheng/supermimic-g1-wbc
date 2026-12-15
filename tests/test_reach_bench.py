"""Paired whole-step benchmark invariants, independent of WSL scheduling noise."""

import hashlib
import json
from pathlib import Path
import numpy as np
import pytest
from tools import reach_bench as bench


def test_matching_acceptance_and_refusals():
    frame = np.zeros((4, 8), dtype=np.uint64)
    frame[1, 4:6] = 1 + 4 + 512 + 8192  # adaptive left, both rise
    frame[2, 4] = 256 + 8192
    frame[2, 5] = 2 + 4 + 256 + 2048 + 8192  # early right, Reach rise
    frame[3, 4] = 1 + 4 + 512 + 8192
    frame[3, 5] = 1 + 4 + 4 * 16 + 512 + 8192  # plan busy
    masks = bench.masks(frame)
    assert masks["both_accepted"].tolist() == [False, True, False, False]
    assert masks["reach_accepted"].tolist() == [False, True, True, False]
    assert masks["tide_accepted"].tolist() == [False, True, False, True]
    assert masks["early_only"].tolist() == [False, False, True, False]
    assert np.array_equal(masks["early_only"], masks["stance_or_waist"])
    assert masks["quiet"].tolist() == [True, False, False, False]
    for column, bit in ((4, 8192), (5, 128), (5, 2), (4, 65536)):
        bad = frame.copy()
        bad[2, column] ^= bit
        with pytest.raises(ValueError):
            bench.masks(bad)
    with pytest.raises(ValueError):
        bench.masks(frame[:, :7])


def test_abba_signed_differences_and_deadline():
    x = np.array([[2_000_000, 1_900_000, 1_000_000, 2_000_001]], dtype=np.uint64)
    result = bench.timing(x)
    assert result["tide"]["at_least_2ms"] == 2
    assert result["tide"]["over_2ms"] == 1 and result["reach"]["over_2ms"] == 0
    assert bench.timing(x, False)["paired_change_ns"]["p50"] == -100_000
    assert bench.timing(x, True)["paired_change_ns"]["p50"] == -1_000_001
    assert bench.timing(x[:0]) is None


def test_frozen_report_has_matching_inputs_and_counts():
    doc = json.loads(bench.REPORT.read_bytes())
    assert doc["order"] == ["tide", "reach", "reach", "tide"]
    assert doc["budget_ns"] == 2_000_000
    assert (
        doc["probe_sha256"] == hashlib.sha256(bench.WRAPPER.encode("ascii")).hexdigest()
    )
    for path, h in doc["sources"].items():
        assert bench.sha(Path(path)) == h, path
    assert len(doc["trials"]) == 2
    a, b = doc["trials"]
    assert (
        a["events_sha256"] == b["events_sha256"]
        and a["unique_ticks"] == b["unique_ticks"]
    )
    assert a["cmake_sha256"] == b["cmake_sha256"]
    for r in (a, b):
        eps = r["episodes"]
        assert len(eps) == len({(e["actor"], e["case"]) for e in eps}) == 20
        assert all(e["sha256"].keys() == set(bench.ev.HASHES.values()) for e in eps)
        counts = r["unique_ticks"]
        assert counts["all"] == sum(e["ticks"] for e in eps) == 57_668
        assert counts["reach_accepted"] == 32 and counts["both_accepted"] == 1
        assert sum(row["ticks"] for row in r["by_group"].values()) == counts["all"]
        for key, row in r["pooled"].items():
            assert row["ticks"] == counts[key]
            for arm in bench.ARMS:
                p = row[arm]
                assert p["n"] == row["ticks"] * 2
                assert 0 <= p["p50_ns"] <= p["p95_ns"] <= p["p99_ns"] <= p["max_ns"]
                assert 0 <= p["over_2ms"] <= p["at_least_2ms"] <= p["n"]
                if key in r["by_order"]["tide_first"]:
                    assert (
                        sum(
                            trial[key][arm]["over_2ms"]
                            for trial in r["by_order"].values()
                        )
                        == p["over_2ms"]
                    )
    for u, v in zip(a["episodes"], b["episodes"], strict=True):
        assert all(u[k] == v[k] for k in ("actor", "case", "ticks", "sha256"))
    frozen = bench.ev.ROOT / "summary.json"
    if frozen.is_file():
        assert doc["summary_sha256"] == bench.sha(frozen)
        assert doc["matrix_sha256"] == bench.sha(frozen.with_name("matrix.json"))
        lookup = {
            (e["actor"], e["case"]): e
            for e in json.loads(frozen.read_bytes())["episodes"]
        }
        for r in a["episodes"]:
            episode = lookup[r["actor"], r["case"]]
            assert all(episode[k] == h for k, h in r["sha256"].items())
