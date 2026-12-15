"""Review the archive without launching a worker or creating a simulator."""

import numpy as np
import pytest
from tools.harbor_handoff.protocol import raw
from tools.bridge_review import digest
from tools.harbor_response import loop, records, cross
from tools.harbor_timing.plan import csv_bytes


def test_closed_feedback_and_unchanged_commands():
    scores, steps = loop.report()
    assert len(scores) == 4 and len(steps) == 160
    assert csv_bytes(scores) == (loop.OUT / "comparison.csv").read_bytes()
    assert csv_bytes(steps) == (loop.OUT / "steps.csv").read_bytes()
    assert all(
        row["post"] == 2
        and row["input"] == 10
        and row["policy"] == 16
        and row["post_policy_rx"] > 16
        for row in scores
    )
    assert all(not r["stops"] and not r["unstable"] for r in scores)
    assert scores[-1]["peak_closed_rad_s"] == pytest.approx(0.69796705798)
    assert scores[-1]["above_001_closed"] == 21
    assert scores[-1]["support_diff"] == 1 and scores[-1]["wall_diff"] == 0
    assert all(r["peak_open_rad_s"] < 0.01 for r in scores)
    assert not raw(loop.OUT / "summary.json")["full_route_scored"]
    assert "Unexpected termination" in raw(loop.OUT / "attempt-01.json")["failure"]


@pytest.mark.parametrize("field", ["ctrl", "passive", "force", "count"])
def test_wrong_load_or_buffer(field):
    with np.load(loop.OUT / "267-half.npz") as z:
        branch = z["child_closed"].copy()
        matrix = z["child"][-40:]
        branch[0, {"ctrl": 71, "passive": 100, "force": 135, "count": 164}[field]] += (
            256
        )
        with pytest.raises(ValueError, match="Warp inputs"):
            loop.check_backend(branch, matrix)


def test_premature_policy_and_future_packet_rejected():
    a = raw(records.DRIVE / "262-half.json")["audit"]["child"]
    b = raw(loop.OUT / "262-half.json")["audit"]["child"]
    b["rows"][0]["policy"] = "0" * 64
    with pytest.raises(ValueError, match="Incomplete feedback"):
        loop.times(a, b, 2112)
    b["rows"][1]["sensor"] = "999999999"
    with pytest.raises(ValueError, match="Changed clocks"):
        loop.times(a, b, 2112)


def test_support_requires_six_earlier_loads():
    a = np.full((46, 2), 61.0)
    a[:3, 0] = 60
    assert list(loop.support(a)[:2]) == [2, 3]
    with pytest.raises(ValueError, match="pre-window"):
        loop.support(a[6:])


def test_same_input_cross_probe():
    table = cross.report()
    assert csv_bytes(table) == (loop.OUT / "cross.csv").read_bytes()
    worst = table[-1]
    assert worst["joint"] == "right_ankle_pitch_joint" and worst["peak_ms"] == 40
    assert (
        abs(worst["input_contrast"]) < 1e-6 and abs(worst["rounding_contrast"]) < 1e-7
    )
    assert abs(worst["matched_input_backend"]) > 0.69


def test_restart_at_ankle_outlier():
    d = raw(loop.OUT / "restart.json")
    assert digest(records.HERE / "isolate.py") == d["source"]
    assert digest(loop.OUT / "267-half.json") == d["parent"]
    assert len(d["probes"]) == 6
    for row in d["probes"]:
        if row["start"] == "closed":
            assert abs(row["delta_rad_s"]) > 0.69
            assert len(row["native_right"]) == 1
            assert len(row["warp_right"]) == 2
        else:
            assert abs(row["delta_rad_s"]) < 3e-6
        if row["start"] == row["inputs"]:
            assert row["warp_vs_continuation"] == 0
