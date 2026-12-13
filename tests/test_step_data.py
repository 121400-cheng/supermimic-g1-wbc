"""Policy clock, term ordering and future target checks on synthetic data."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

from tools import step_data as sd


def sample(n=70):
    fields = ["t", "x", "survived", "stop", "fail_drop", "z_stance", "torso_tilt_deg", "pelvis_tilt_deg"]
    fields += [s + "_" + k for s in sd.SIDES for k in ("ankle_x", "sole_z", "wall", "support_fz")]
    d = np.zeros(n, dtype=[(k, "f8") for k in fields])
    ticks = np.arange(1, n + 1)
    d["t"] = ticks * 0.002
    d["x"] = ticks * 2.0
    d["survived"] = 1
    for j, s in enumerate(sd.SIDES):
        d[s + "_ankle_x"] = ticks * 3.0 + j * 1000.0
        d[s + "_sole_z"] = ticks * 0.001 + j
        d[s + "_support_fz"] = ticks * 10 + j
    frames = (n + 9) // 10
    obs = np.repeat(np.arange(frames)[:, None], 997, axis=1)
    raw = np.repeat(np.arange(frames)[:, None], 29, axis=1)
    return d, obs, raw


def test_term_major_oldest_first_and_raw_command_scan():
    h = np.arange(2 * 10 * 93).reshape(2, 10, 93)
    command = np.arange(8).reshape(2, 4) + 2000
    scan = np.arange(2 * 63).reshape(2, 63) + 3000
    obs = sd.pack(h, command, scan)
    assert obs.shape == (2, 997) and obs.dtype == np.float32 and obs.flags.c_contiguous
    expected = []
    for start, end in ((0, 3), (3, 6), (6, 35), (35, 64), (64, 93)):
        for t in range(10):
            expected.extend(h[1, t, start:end])
    np.testing.assert_array_equal(obs[1], np.r_[expected, command[1], scan[1]])


def test_clock_and_future_position_use_current_pelvis():
    labels = sd.examples(*sample())
    np.testing.assert_array_equal(labels["tick"], [10, 20])
    np.testing.assert_array_equal(labels["obs"][:, 0], [1.0, 2.0])
    np.testing.assert_array_equal(labels["raw_action"][:, 0], [1.0, 2.0])
    np.testing.assert_allclose(labels["foot"][0], [[10.0, 0.01], [1010.0, 1.01]])
    np.testing.assert_allclose(labels["future"][0], [[160.0, 0.06], [1160.0, 1.06]])
    np.testing.assert_array_equal(labels["load"], [[100, 101], [200, 201]])
    np.testing.assert_array_equal(labels["future_load"], [[600, 601], [700, 701]])
    assert labels["valid"].dtype == np.bool_ and labels["valid"].all()
    assert sd.examples(*sample(69))["tick"].tolist() == [10]
    with pytest.raises(ValueError, match="complete"):
        sd.examples(*sample(59))


@pytest.mark.parametrize(
    ("field", "bad"),
    [
        ("stop", 1),
        ("survived", 0),
        ("fail_drop", 1),
        ("z_stance", -0.36),
        ("torso_tilt_deg", 25.01),
        ("pelvis_tilt_deg", 27.0),
    ],
)
def test_inclusive_future_validity_excludes_falls_not_wall(field, bad):
    d, obs, raw = sample()
    d["left_wall"][9:61] = 1
    d["pelvis_tilt_deg"] = 25.0
    assert sd.examples(d, obs, raw)["valid"].all()
    d[field][9] = bad
    np.testing.assert_array_equal(sd.examples(d, obs, raw)["valid"], [False, True])
    d[field][59] = bad
    np.testing.assert_array_equal(sd.examples(d, obs, raw)["valid"], [False, False])
    d, obs, raw = sample()
    d[field][60] = bad
    np.testing.assert_array_equal(sd.examples(d, obs, raw)["valid"], [True, False])


def test_reject_damaged_raw_clock_or_observations():
    d, obs, raw = sample()
    d["t"][4] = d["t"][5]
    with pytest.raises(ValueError, match="500 Hz"):
        sd.examples(d, obs, raw)
    with pytest.raises(ValueError, match="policy"):
        sd.examples(sample()[0], obs[1:], raw)
    with pytest.raises(ValueError, match="layout"):
        sd.pack(np.zeros((2, 93, 10)), np.zeros((2, 4)), np.zeros((2, 63)))


def test_course_boundaries_do_not_split_across_models():
    one = dict(
        actor="plan_s1", case="gap_a", scene="gap", profile="combined", course="a", split="regression"
    )
    rows = [
        one,
        dict(one, actor="route_s2", profile="clean"),
        dict(one, case="fixed", profile="fixed"),
        dict(one, case="flat", scene="flat"),
        dict(one, case="stairs", actor="default_s1", scene="stairs", course="b"),
    ]
    assert sd.select(rows) == [rows[0], rows[1], rows[4]]
    with pytest.raises(ValueError, match="boundary"):
        sd.select([one, dict(one, actor="route_s1", split="holdout")])
    with pytest.raises(ValueError, match="Duplicate"):
        sd.select([one, one])


def test_action_reproduction_rejects_single_bad_tick():
    obs = np.zeros((5, 997), np.float32)
    s = SimpleNamespace(
        get_inputs=lambda: [SimpleNamespace(name="x")], run=lambda _, d: [d["x"][:, :29]]
    )
    action = np.zeros((5, 29), np.float32)
    assert sd.check_actions(s, obs, action) == 0.0
    action[-1, -1] = 0.001
    with pytest.raises(ValueError, match="reproduce"):
        sd.check_actions(s, obs, action)


def test_partial_then_complete_index(tmp_path):
    item = dict(valid=7, frames=9, max_action_error=0.00001)
    meta = dict(valid_rule="test")
    sd.save_index(tmp_path, meta, [item], False)
    sd.save_index(tmp_path, meta, [item, item], False)
    partial = json.loads((tmp_path / "partial.json").read_text())
    assert not partial["complete"] and partial["valid"] == 14
    sd.save_index(tmp_path, meta, [item, item], True)
    final = json.loads((tmp_path / "index.json").read_text())
    assert final["complete"] and final["frames"] == 18 and final["valid_rule"] == "test"
