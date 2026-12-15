"""Synthetic clocks only. No wall-clock thresholds or busy CPU processes in CI."""

import numpy as np
import pytest

from tools import horizon_timing as timing
from tools.fusion_latency import inputs


def recording(n):
    obs = np.zeros((n, 997), dtype=np.float32)
    obs[:, 930] = .8
    obs[:, 934:].reshape(n, 7, 9)[:, :, 3:5] = -.6
    ticks = np.arange(1, n+1)*10
    return [(tick, packet) for tick, packet in zip(ticks, inputs(obs, ticks), strict=True)]


def test_reference_matches_full_history_and_resets_between_episodes():
    frames = [(case, t, x) for case in ("a", "b") for t, x in recording(8)]
    windows = list(timing.reference_windows(frames))
    assert [len(w[0]) for w in windows] == [1, 2, 3, 4, 5, 5, 5, 5]*2
    for (_, _, packet), args in zip(frames, windows, strict=True):
        np.testing.assert_array_equal(timing.filter_history(*args)[-1], packet[997:])


def test_balanced_order_identical_packets_and_separate_filter_measurement(monkeypatch):
    now = 0
    feeds = []
    reference = timing.filter_history

    def frontend(*args):
        nonlocal now
        now += 8_000_000
        return reference(*args)

    class Model:
        def __init__(self, ns):
            self.ns = ns

        def run(self, outputs, feed):
            nonlocal now
            feeds.append(feed["obs"])
            now += self.ns
            return [np.zeros((1, 29), np.float32)]

    frames = [("a", t, x) for t, x in recording(2)]
    monkeypatch.setattr(timing, "WARMUP", 1)
    monkeypatch.setattr(timing, "filter_history", frontend)
    models = dict(lead=Model(1_000_000), horizon=Model(3_000_000))
    rows = timing.measure(models, frames, clock=lambda: now)
    assert len(feeds) == 10
    for i in range(0, len(feeds), 2):
        assert feeds[i] is feeds[i+1] and feeds[i].shape == (1, 999)
    assert [r["first"] for r in rows] == ["lead", "horizon", "horizon", "lead"]
    result = timing.summarize([dict(seed="s1", **r) for r in rows])
    assert result["lead"]["n"] == 4
    assert result["lead"]["p50_ms"] == 1 and result["horizon"]["p99_ms"] == 3
    assert result["paired_horizon_minus_lead"]["mean_ms"] == 2
    assert result["numpy_reference"]["n"] == 2 and result["numpy_reference"]["mean_ms"] == 8


def test_late_calls_are_not_rescued_and_recovery_requires_consecutive_timely_calls():
    budget = timing.BUDGET_NS

    def call(lead, horizon, case="gap"):
        return dict(case=case, repeat=0, seed="s1", lead_ns=lead, horizon_ns=horizon)

    rows = [call(1, budget), call(1, budget+1), call(3, 1), call(budget+2, 1),
            call(4, 1), call(5, 1), call(1, budget+1), call(1, budget+1, "stairs")]
    result = timing.replay(rows, recovery=2)
    assert result["lead_calls"] == 4 and result["recovery_completed"] == 1
    assert result["horizon_overruns"] == 3 and result["over_20ms"] == 4
    assert result["over_20ms_fraction"] == .5 and result["max_ms"] == (budget+2)/1.e6
    with pytest.raises(ValueError):
        timing.distribution([-1, 0])


def test_bypass_requires_exact_base_and_positive_control():
    class Model:
        def __init__(self, wrong=False):
            self.wrong = wrong

        def run(self, outputs, feed):
            x = feed["obs"]
            active = x.shape[-1] == 999 and x[0, 997] != timing.UNAVAILABLE
            return [np.full((1, 29), float(active or self.wrong), dtype=np.float32)]

    frames = [("a", t, x) for t, x in recording(15)]
    nets = dict(base=Model(), lead=Model(), horizon=Model())
    assert timing.bypass(nets, frames)["tested_per_model"] == 2
    with pytest.raises(ValueError, match="fallback"):
        timing.bypass(dict(nets, horizon=Model(True)), frames)


def test_affinity_restored_after_failure(monkeypatch):
    calls = []
    monkeypatch.setattr(timing.os, "sched_getaffinity", lambda pid: {2, 4}, raising=False)
    monkeypatch.setattr(timing.os, "sched_setaffinity", lambda pid, mask: calls.append(mask), raising=False)
    with pytest.raises(RuntimeError):
        with timing.affinity(True) as cpu:
            assert cpu == 4
            raise RuntimeError("interrupted")
    assert calls == [{4}, {2, 4}]
