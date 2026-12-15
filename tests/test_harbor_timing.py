"""Kinematic divergence on matched wall traces, with no simulator dependencies."""

import xml.etree.ElementTree as et

import numpy as np
import pytest

from tools.harbor_handoff.protocol import raw
from tools.harbor_timing import chart, plan, review


@pytest.fixture(scope="module")
def report():
    return review.report()


def test_complete_and_reproducible(report):
    diagram = chart.draw()
    assert diagram == (plan.OUT / "timeline.svg").read_bytes()
    assert "2052" in "".join(et.fromstring(diagram).itertext())
    result, starts, frames = report
    assert raw(plan.OUT / "summary.json") == result and not result["policy_changed"]
    assert (
        len(starts) == 114
        and plan.csv_bytes(starts) == (plan.OUT / "onsets.csv").read_bytes()
    )
    assert (
        len(frames) == 54
        and plan.csv_bytes(frames) == (plan.OUT / "aligned.csv").read_bytes()
    )
    assert sum(1 for _ in (plan.OUT / "events.csv").open()) == 13


def test_request_not_admission():
    row = raw(plan.wall.OUT / "271.json")["rows"]["hexpire"]
    events = plan.clocks("271", "hexpire", row)
    assert events["request2_ms"] == 4234 and events["read2_reason"] == 3
    assert events["admit2_ms"] is events["post_for_admit2_ms"] is None
    row["events"][1]["age"] += 2
    with pytest.raises(ValueError, match="Readback"):
        plan.clocks("271", "hexpire", row)


def test_post_step_stamp_and_contact_censoring():
    ms = np.arange(10, 24, 2)
    mask = np.array([0, 1, 0, 1, 1, 1, 1], bool)
    assert review.onset(ms, mask, 1, 22) == 12
    assert review.onset(ms, mask, 3, 22) == 16
    assert review.onset(ms, mask, 3, 20) is None


def test_phase_drift_and_invalid_timestamps():
    records = [
        dict(
            ms=2 * i,
            L_fz=61,
            R_fz=60,
            L_wall=0,
            R_wall=0,
            L_x=0,
            L_pitch=0,
            R_x=0,
            R_pitch=0,
            support="L",
        )
        for i in range(8)
    ]
    g = dict(from_ms=0, to_ms=14)
    event = dict(wall_ms=None, side=None)
    review.validate(records, g, event)
    records[-1]["support"] = "LR"
    with pytest.raises(ValueError, match="phase"):
        review.validate(records, g, event)
    with pytest.raises(ValueError, match="clock"):
        review.validate(records[:-1], g, event)


def test_relative_clocks_and_counterexample(report):
    _, starts, frames = report
    x = {(r["width"], r["arm"], r["metric"], r["cut"]): r for r in starts}
    f = {(r["width"], r["arm"], r["event"]): r for r in frames}
    root = ("267", "hexpire")
    assert x[(*root, "R_x", 1)]["sustained_ms"] == 2052
    assert x[(*root, "support", 0)]["first_ms"] == 2546
    assert x[(*root, "support", 0)]["sustained_ms"] == 2554
    assert x["267", "hlegoff", "support", 0]["sustained_ms"] is None
    assert f[(*root, "same_admit2_ms")]["delta_R_x"] > 6
    assert 0 < f[(*root, "aligned_admit2_ms")]["delta_R_x"] < 1
    counter = ("262", "hexpire")
    assert f[(*counter, "same_admit2_ms")]["delta_L_x"] < 0
    assert f[(*counter, "aligned_admit2_ms")]["delta_L_x"] > 0
    assert f[(*counter, "pair_last_pre")]["trial_ms"] == 4660
    assert not f[(*counter, "trial_wall_before")]["pre_contact"]
    assert x[(*counter, "L_pitch", 0.1)]["sustained_ms"] == 2732
