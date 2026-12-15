"""Synthetic clocks and observations only. No host performance thresholds in CI."""

import numpy as np
import pytest

from fusion_policy import UNAVAILABLE, filter_history
from tools import fusion_latency as latency


def gap_obs(n):
    obs = np.zeros((n, 997), np.float32)
    obs[:, 930] = .8
    obs[:, 934:].reshape(n, 7, 9)[:, :, 3:5] = -.6
    return obs


def test_inputs_preserve_archive_and_restart_edge_history():
    obs = gap_obs(2)
    packet = latency.inputs(obs, np.array([10, 20]))
    assert packet.shape == (2, 999) and packet.dtype == np.float32 and packet.flags.c_contiguous
    np.testing.assert_array_equal(packet[:, :997], obs)
    np.testing.assert_allclose(packet[:, 997:], [[.1375, .4875], [.1295, .4795]], atol=1e-6)
    reset = latency.inputs(obs[1:], np.array([10]))
    np.testing.assert_array_equal(reset, packet[:1])
    with pytest.raises(ValueError, match="clock"):
        latency.inputs(obs, np.array([10, 30]))


def test_held_stamp_does_not_add_votes_or_replace_acquisition_velocity():
    obs = gap_obs(4)
    obs[1:3, 930] = [.45, 1.]
    scan = obs[:, 934:]
    scan[-1] = np.roll(scan[-1].reshape(7, 9), -1, axis=1).ravel()
    now = np.array([0, 10_000, 20_000, 40_000])
    stamps = np.array([0, 0, 0, 40_000])
    result = filter_history(scan, obs[:, 930], now, stamps)
    # At 40 ms the old edge has moved 32 mm. Average it with exactly one fresh observation.
    np.testing.assert_allclose(result, [[.1375, .4875], [.1295, .4795], [.1215, .4715],
                                       [.034, .384]], atol=1e-6)
    stamps[-1] = 0
    conflict = filter_history(scan, obs[:, 930], now, stamps)
    assert (conflict[-1] == UNAVAILABLE).all()


def test_interleaved_identical_inputs_balanced_per_frame_and_warmup_excluded(monkeypatch):
    calls = []
    now = 0

    class Model:
        def run(self, outputs, feed):
            nonlocal now
            obs = feed["obs"]
            calls.append(obs)
            now += obs.shape[1] + (1_000_000 if len(calls) <= 4 else 0)
            return [np.zeros((1, 29), np.float32)]

    monkeypatch.setattr(latency, "WARMUP", 2)
    frames = [("gap", i, x) for i, x in enumerate(latency.inputs(gap_obs(3), np.array([10, 20, 30])))]
    rows = latency.measure(Model(), Model(), frames, clock=lambda: now)
    assert len(calls) == 16 and len(rows) == 6
    assert [r["first"] for r in rows] == ["step", "fusion", "step", "fusion", "step", "fusion"]
    for i, row in enumerate(rows):
        assert (row["step_ns"], row["fusion_ns"]) == (997, 999)
        pair = calls[4 + 2 * i:6 + 2 * i]
        assert pair[0].shape == ((1, 997) if row["first"] == "step" else (1, 999))
        for feed in pair:
            np.testing.assert_array_equal(feed, frames[i % 3][2][None, :feed.shape[1]])


def test_strict_budget_nearest_rank_and_signed_paired_delta():
    rows = [dict(step_ns=20_000_000, fusion_ns=19_000_000),
            dict(step_ns=19_000_001, fusion_ns=20_000_001)]
    report = latency.summarize(rows)
    assert report["step"]["over_20ms"] == 0
    assert report["fusion"]["over_20ms_fraction"] == .5
    assert report["fusion"]["p50_ms"] == 19.
    assert report["fusion"]["p95_ms"] == report["fusion"]["p99_ms"] == report["fusion"]["max_ms"]
    assert report["paired_fusion_minus_step"]["p50_ms"] == -1.
    assert report["paired_fusion_minus_step"]["mean_ms"] == 0.
    with pytest.raises(ValueError, match="Negative"):
        latency.summarize([dict(step_ns=-1, fusion_ns=1)])
