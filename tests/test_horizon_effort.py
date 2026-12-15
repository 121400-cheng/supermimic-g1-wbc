"""Separate pre-impact actuator demand from full episodes of different durations."""
import numpy as np
import pytest

from tools.horizon_effort import intact, pair, summarize


def episode(ticks):
    a = np.zeros((ticks, 11))
    a[:, 0] = .002*np.arange(1, ticks+1)
    a[:, 1] = .25
    a[:, 3] = 80.
    a[:, 4] = 1.
    return a


def test_equal_prefix_excludes_event_tick_and_counts_time_once():
    lead = episode(9)
    new = episode(12)
    lead[5, 9] = 1
    lead[5:, 1:3] = [6, 15]
    new[0, 1:3] = [1.2, 4]
    new[7:, 4] = 0
    meta = dict(actor="horizon_s2", case="route", split="holdout", stress=True)
    row = pair(meta, "horizon", lead, new)
    assert row["prefix_ms"] == 10 and row["stratum"] == "noise"
    assert row["prefix_lead_peak"] == .25 and row["full_lead_peak"] == 6
    assert row["prefix_candidate_saturated_ms"] == 2 and row["prefix_candidate_clipped_joint_ticks"] == 4
    assert row["prefix_lead_work_j"] == row["prefix_candidate_work_j"] == .8
    assert summarize([row])["paired_prefix_work_j"]["median_delta"] == 0


@pytest.mark.parametrize("event", range(4, 11))
def test_each_boundary_truncates(event):
    a = episode(6)
    assert intact(a) == 6
    a[3, event] = int(event != 4)
    assert intact(a) == 3
