"""Check constrained Span drive timing, provenance, limitations and C++ replay."""

import json
import shutil
import sys
from importlib.util import find_spec

import numpy as np
import pytest

from tools import span_drive as s


def report():
    return json.loads(s.REPORT.read_bytes())


def test_causal_delivery_does_not_replay_stale_packets():
    delay = np.array([0, 4, 1, 0, 0, 3, 1, 2, 2])
    np.testing.assert_array_equal(s.received(delay), [0, 0, 0, 3, 4, 4, 4, 6, 6])
    for profile in ("step_up", "step_down", "jitter"):
        lag = s.schedule(profile, 210, 68)
        received = s.received(lag)
        assert (received <= np.arange(210)).all()
        assert np.all(np.diff(received) >= 0)
        assert (np.diff(received) == 0).any()
        # Rising transport latency extends a hold without skipping sends.
        if profile == "step_up":
            assert received[41] == received[46] == 39
            assert np.diff(received).max() == 1
        else:
            assert (np.diff(received) > 1).any()


def test_profiles_and_return_timing():
    for name, shape in (s.SHAPES | s.EXTRA_SHAPES).items():
        rise = 72
        ref = s.trajectory(rise, name)
        np.testing.assert_allclose(
            ref[36:49, :, 0], np.tile(shape, (13, 1)), atol=1e-12
        )
        np.testing.assert_allclose(ref[36:49, :, 1:], 0, atol=1e-12)
        np.testing.assert_allclose(ref[110:], 0, atol=1e-12)
        assert np.all(np.abs(ref[:, :, 0]) <= [0.035, 0.055, 0.043])
    with pytest.raises(ValueError):
        s.trajectory(49, "tip")
    bad = np.zeros((len(ref), 12))
    bad[110, 1] = 1.0e-4
    with pytest.raises(ValueError, match="reset"):
        s.evaluate(bad, ref, 72, np.ones(3))


def test_frozen_report():
    doc = report()
    for key, h in doc["sources"].items():
        if not key.startswith("runs/"):
            assert s.digest(s.ROOT / key) == h
    rows = doc["rows"]
    assert (
        len({(r["profile"], r["shape"], r["rise_ms"], r["knee_rad"]) for r in rows})
        == len(rows)
        == 132
    )
    summary = s.summarize(rows)
    assert summary == doc["summary"]
    assert summary["development"]["n"] == 60
    valid = summary["holdout"]
    assert valid["n"] == valid["drive_vs_position"]["tracking_rmse_mrad"]["lower"] == 72
    assert valid["drive"]["high_joint_ticks"] < valid["inverse"]["high_joint_ticks"]
    assert (
        valid["drive"]["at_speed_cap_joint_ticks"]
        > valid["inverse"]["at_speed_cap_joint_ticks"]
    )
    assert valid["drive_vs_inverse"]["tracking_rmse_mrad"]["higher"] > 0
    assert valid["drive_vs_inverse"]["after_rmse_mrad"]["higher"] > 0
    assert not set(doc["geometry"]["test_knees"]) & {p[1] for p in s.HELD_POSES}
    for row in rows:
        independent = row["split"] == "holdout"
        assert (row["profile"] in s.EXTRA) == independent
        assert (row["shape"] in s.EXTRA_SHAPES) == independent
        assert (row["rise_ms"] in s.HELD_RISES) == independent
        for mode in s.MODES:
            trial = row[mode]
            assert trial["max_step_nm"] <= 0.600001
            assert trial["reset_step_nm"] <= 0.600001
            assert all(
                v <= limit
                for v, limit in zip(
                    trial["feedforward_peak_nm"], doc["caps_nm"], strict=True
                )
            )
            assert trial["motor_clipped"] == trial["pd_clipped"] == 0


@pytest.mark.skipif(
    sys.platform != "linux" or not shutil.which("g++"), reason="Linux C++20"
)
def test_native_reproduction():
    doc = report()
    reproduced = s.native(doc["geometry"])
    for a, b in zip(reproduced, doc["rows"], strict=True):
        for mode in s.MODES:
            for key, value in a[mode].items():
                assert value == pytest.approx(b[mode][key], abs=1e-9, rel=0)


@pytest.mark.skipif(
    not find_spec("mujoco") or not s.arc.SCENE.exists() or not s.arc.META.exists(),
    reason="Historical G1 model",
)
def test_right_leg_mass():
    model = report()["geometry"]
    if __import__("mujoco").__version__ != model["mujoco"]:
        pytest.skip("Pinned historical MuJoCo required")
    np.testing.assert_allclose(
        s.held_geometry(), model["right_leg"], atol=1.0e-8, rtol=0
    )
