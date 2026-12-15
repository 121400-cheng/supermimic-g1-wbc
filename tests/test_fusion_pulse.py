import numpy as np
import pytest

from tools.fusion_pulse import remove_reach, response, select, summarize


def test_eligibility():
    rows = [dict(foot="right", tick="10", loaded="True", correction_rad=".055"),
            dict(foot="right", tick="20", loaded="False", correction_rad=".005"),
            dict(foot="left", tick="30", loaded="False", correction_rad=".018"),
            dict(foot="right", tick="30", loaded="False", correction_rad="-.020"),
            dict(foot="left", tick="40", loaded="False", correction_rad=".040")]
    assert select(rows[:2]) is None
    assert select(rows) == rows[3]


@pytest.mark.parametrize("side,start", [("left", 0), ("right", 6)])
def test_only_two_requested_targets_change(side, start):
    action = np.linspace(-1., 1., 29, dtype=np.float32)
    scale = np.linspace(.1, .5, 29, dtype=np.float32)
    result = remove_reach(action, scale, side, -.02)
    expected = np.zeros(29)
    expected[[start, start+4]] = [.02, -.02]
    np.testing.assert_allclose((action-result)*scale, expected, rtol=0, atol=1.e-7)


def test_signed_physical_response_and_right_censoring():
    names = ("left_ankle_x", "left_support_fz", "left_wall", "right_wall", "left_pit", "right_pit")
    a = np.zeros(100, dtype=[(k, "f8") for k in names])
    b = a.copy()
    a["left_ankle_x"][10:] = -.001*np.arange(1, 91)
    a["left_support_fz"][39] = 20
    r = response(a, b, 10, "left", -1.)
    assert r["load_ms"] == 60 and r["at_load_mm"] == pytest.approx(30.)
    assert r["at_100_mm"] == pytest.approx(50.) and r["peak_at_limit"]
    short = response(a, b[:20], 10, "left", -1.)
    assert short["at_load_mm"] is None and short["at_60_mm"] is None
    s = summarize([dict(r, eligible=True), dict(short, eligible=True), dict(eligible=False)])
    assert s["complete"] == 1 and s["eligible"] == 2 and s["at_limit"] == 1
    b["left_ankle_x"][7] = .01
    with pytest.raises(ValueError):
        response(a, b, 10, "left", -1.)
