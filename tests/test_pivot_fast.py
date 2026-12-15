"""Pivot native 500 Hz observer and frozen Python reference, independent of training files."""

import json
import os
from pathlib import Path
import shutil
import sys

import numpy as np
import pytest

from tools import pivot_fast as fast
from tools import rebound_fast as baseline


def test_export_and_historical_parity():
    report = json.loads(fast.REPORT.read_bytes())
    old = json.loads((fast.OLD / "fast.json").read_bytes())
    assert fast.header(fast.load()) == (fast.RT / "fast_weights.hpp").read_bytes()
    assert report["observer_sha256"] == fast.sha(fast.RT / "fast.hpp")
    assert report["header_sha256"] == fast.sha(fast.RT / "fast_weights.hpp")
    assert report["source_sha256"] == fast.sha(Path(fast.__file__))
    assert report["original_code_sha256"] == fast.sha(Path(baseline.__file__))
    assert report["summary_sha256"] == baseline.SOURCE
    assert report["totals"] == old["totals"]
    assert (
        report["trigger_exact"] and report["reset_exact"] and report["max_error"] < 2e-5
    )
    assert len(report["episodes"]) == 48
    assert (
        sum(r["ticks"] - 1 for r in report["episodes"])
        == report["scored_ticks"]
        == 128065
    )
    assert report["threshold"] == 0.65
    assert old["totals"]["gap"]["hz500"]["hit"] == 27
    entry = report["candidate"]
    assert entry["threshold"] == 0.8 and entry["margin_exclusive"] == 0.2
    assert (
        entry["candidate_exact"]
        and entry["threshold_exact"]
        and entry["release_below_0_40_exact"]
    )
    for group, metrics in entry["totals"].items():
        rows = [r for r in report["episodes"] if r["group"] == group]
        for rate, stats in metrics.items():
            assert baseline.pool([r["candidate"][rate] for r in rows]) == stats
    gap = entry["totals"]["gap"]
    assert gap["hz500"]["events"] == gap["hz50"]["events"] == 52
    assert gap["hz500"]["hit"] == 25 and gap["hz50"]["hit"] == 18


def test_instantaneous_candidate_suppresses_bilateral_and_ambiguous_scores():
    x = np.array(
        [[0.8, 0], [0, 0.8], [0.79999, 0], [0.8, 0.6], [0.90, 0.85], [0.7, 0.99]],
        np.float32,
    )
    expected = [[1, 0], [0, 1], [0, 0], [0, 0], [0, 0], [0, 1]]
    np.testing.assert_array_equal(fast.candidate(x), expected)
    np.testing.assert_array_equal(
        fast.candidate(x[:, ::-1]), np.asarray(expected)[:, ::-1]
    )
    with pytest.raises(ValueError):
        fast.candidate(np.full((1, 2), np.nan))


def packets():
    from cpp_deploy.run_sil import TRACE

    x = np.zeros(97, dtype=TRACE)
    rnd = np.random.default_rng(613)
    for field in ("q", "dq", "imu_ang_vel", "projected_gravity", "q_des"):
        x[field] = rnd.normal(0, 0.17, x[field].shape)
    x["projected_gravity"][:, 2] = -1
    return x


def test_reference_is_causal_and_uses_previous_sent_target_only():
    original = packets()
    x = original.copy()
    x["q_des"][31, 0] += 0.123
    changes = baseline.features(x) - baseline.features(original)
    tick, side, k = np.nonzero(changes)
    assert (tick.tolist(), side.tolist(), k.tolist()) == ([31], [0], [12])
    packed = fast.pack(original)
    assert packed.shape == (97, 43) and packed[0, 0] == 1 and not packed[1:, 0].any()
    np.testing.assert_array_equal(packed[:, -12:], original["q_des"][:, :12])
    with pytest.raises(ValueError):
        fast.pack(original[:0])


def test_native_history_wrap_reset_and_nonfinite_input():
    wsl = sys.platform == "win32" and os.environ.get("PIVOT_TEST_WSL") == "1"
    if not wsl and (sys.platform == "win32" or not shutil.which("g++")):
        pytest.skip("Linux C++20 or PIVOT_TEST_WSL=1")
    x = packets()
    malformed = x.copy()
    malformed["dq"][18, 7] = np.nan
    changed = x.copy()
    changed["q_des"][28:, :6] += 0.08
    changed["dq"][29:, :6] *= -1
    y, broken, y2, again, after = fast.cpp_predict(
        [x, malformed, changed, x, x[19:]], wsl=wsl
    )
    np.testing.assert_array_equal(again, y)
    np.testing.assert_array_equal(y[:29], y2[:29])
    assert not np.array_equal(y[29:], y2[29:])
    np.testing.assert_array_equal(y[:18], broken[:18])
    assert not broken[18:20].any()
    np.testing.assert_array_equal(broken[19:], after)
    for packet, got in ((x, y), (changed, y2)):
        ref = fast.reference(fast.load(), baseline.features(packet))
        np.testing.assert_allclose(got[1:], ref, atol=2e-5, rtol=0)
        np.testing.assert_array_equal(fast.candidate(got[1:]), fast.candidate(ref))
