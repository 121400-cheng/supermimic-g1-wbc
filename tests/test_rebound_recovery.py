"""Controller boundaries, leakage checks, timed slot integrity and recovery definition."""

import shutil
import subprocess
import sys

import numpy as np
import pytest

from tools import eval_rebound as ev
from tools import rebound_fast as fast
from tools import report_rebound as rr


@pytest.mark.skipif(not shutil.which("g++") or sys.platform == "win32", reason="Requires Linux C++20")
def test_native_recovery_and_slew(tmp_path):
    exe = tmp_path / "recovery"
    subprocess.run(
        [
            "g++",
            "-std=c++20",
            "-ffp-contract=off",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-O2",
            "-Icpp_deploy/include",
            "tools/rebound_rt/recovery_test.cpp",
            "-o",
            exe,
        ],
        check=True,
    )
    subprocess.run([exe], cwd=tmp_path, check=True)


def test_fast_history_is_causal():
    from cpp_deploy.run_sil import TRACE

    frames = np.zeros(91, dtype=TRACE)
    original = fast.features(frames)
    frames["q_des"][50:] = 3
    frames["dq"][51:] = 5
    modified = fast.features(frames)
    np.testing.assert_array_equal(original[:50], modified[:50])
    assert (original[50] != modified[50]).any()
    wall = np.zeros((31, 2), bool)
    wall[[3, 4, 30], 0] = True
    alarm = wall[:-1].copy()
    assert fast.counts(wall, alarm, 1)["hit"] == 1
    assert fast.counts(wall, alarm, 10)["hit"] == 0
    assert fast.counts(wall, alarm, 1)["events"] == 2


def test_schedule_preserves_outliers_and_seed():
    groups = ev.timings()
    cases = ev.matrix()
    assert len(cases) == 24
    assert {r["course"] for r in cases if r["split"] == "holdout"}.isdisjoint((*fast.TRAIN, *fast.HOLD))
    for mode in ("timed", "stress"):
        for seed in ("s1", "s2"):
            for r in cases:
                t = ev.schedule(groups, mode, seed, r)
                ref = groups[ev.clock_for(mode), seed, r["timing_case"]]
                assert len(t) == round(r["duration_s"] * 50)
                assert t == ev.schedule(groups, mode + "_relay", seed, r)
                assert t[40 : 40 + len(ref)] == ref
    assert max(p[0] for g in groups.values() for p in g) > 20_000_000


def test_impact_dwell_counts_truncated_records_and_recontact():
    wall = np.zeros(180, bool)
    bad = wall.copy()
    valid = ~bad
    tilt = np.zeros_like(wall, float)
    assert rr.impact(wall, bad, valid, tilt, valid)["first_wall_ms"] is None
    wall[3] = wall[14] = True
    a = rr.impact(wall, bad, valid, tilt, valid)
    assert a["restored"] and a["repeat_wall"] and a["restore_ms"] == 72
    tilt[15:] = 18
    assert not rr.impact(wall, bad, valid, tilt, valid)["restored"]
    a = rr.impact(*(x[:18] for x in (wall, bad, valid, tilt, valid)))
    assert not a["restored"] and not a["window_full"]
    assert a["wall300_ms"] == 4


def test_reject_partial_panel():
    with pytest.raises(ValueError, match="Incomplete"):
        rr.aggregate([])
