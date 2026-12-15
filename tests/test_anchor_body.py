"""Regression checks for causal pelvis-frame and support estimates."""

import json
from pathlib import Path

import numpy as np
import pytest

from tools import anchor_body as g


def test_load_window_requires_five_samples_and_final_load():
    x = np.zeros((10, 5))
    x[:, 1] = 1.0
    x[:, 2] = 61.0
    x[1, 2] = 60.0
    x[6, 2] = 0.0
    x[7, 1] = 0.0
    x[:, 4] = 200.0
    v = g.bearing(x)
    assert v.shape == (11, 2) and not v[:, 1].any()
    assert not v[:6, 0].any()
    assert v[6, 0] and not v[7, 0] and not v[8, 0]
    assert v[9, 0]


def test_quaternion_world_up_and_local_gyroscope_sign():
    q = np.array(
        [
            [1.0, 0.0, 0.0, 0.0],
            [1.0, 1.0, 0.0, 0.0],
            [1.0, 0.0, 1.0, 0.0],
            [1.0, 0.0, 0.0, 1.0],
        ]
    )
    directions = g.orientation(q)
    assert np.allclose(g.orientation(-q), directions)
    assert np.allclose(directions, [[0, 0, 1], [0, 1, 0], [-1, 0, 0], [0, 0, 1]])
    gyro = g.rate_up(np.tile([0.0, 0.0, 1.0], (4, 1)), q[:, 1:], np.full(4, np.pi / 2))
    assert np.allclose(gyro, directions)


def test_pose_labels_use_sender_time_and_censor_incomplete_horizons():
    n = 100
    stream = np.zeros((n, 116))
    stream[:, 41] = -1.0
    pose = np.tile([0.0, 0.0, 1.0], (n + 1, 1))
    pose[:, 0] = np.arange(n + 1) * 0.001
    support = np.zeros((n + 1, 2))
    support[100, 0] = 1.0
    s = dict(orientation=pose, support=support, x=stream)
    y = g.labels(s, np.array([0, 88, 89]))
    assert y[0, 0, 0] == pytest.approx(0.5)
    assert y[1, 0, 3] == 1 and not np.isnan(y[1, 0]).any()
    assert np.isnan(y[1, 1:]).all() and np.isnan(y[2]).all()


def test_alarm_uses_opposite_foot_and_nearest_tick():
    x = np.zeros((100, 116))
    x[:, 41] = -1.0
    up = np.tile([0.0, 0.0, 1.0], (101, 1))
    support = np.zeros((101, 2))
    support[30, 1] = 1.0
    rows = np.zeros((2, 53))
    rows[:, 42] = 1.0
    rows[0, [43, 44, 45, 46, 51, 52]] = [0.1, 0.85, 0, 1, 0, 39.0]
    rows[1, 52] = 80.0
    s = dict(
        x=x,
        orientation=up,
        support=support,
        alarm=np.array([10, 90]),
        estimate=dict(alarm=rows),
    )
    angles, st, censored = g.measure(s, "alarm", 8)
    assert censored == 1 and angles.shape == (1, 3)
    assert np.allclose(st, [[0.0, 1.0, 1.0, 0.85]])
    assert not angles.any()


def test_causal_prefix_and_interpolation(monkeypatch):
    q = np.zeros((150, 116))
    q[:, 41] = -1.0
    q[20:, 3] = 0.7
    prefix = g.tide.features(q[:66])
    q[66:] = 1.0
    assert np.array_equal(prefix, g.tide.features(q)[:66])

    def fake(f, m):
        y = np.zeros((len(f), len(g.MS), 5))
        y[:, :, 0] = 1.0
        y[:, 1, 3] = 60.0
        return y

    monkeypatch.setattr(g, "raw", fake)
    pred = g.predict(
        q[:3], dict(gain=1.0, temperature=1.0), np.array([0.0, 32.0, 300.0])
    )
    assert np.allclose(np.linalg.norm(pred[:, :, :3], axis=2), 1.0)
    assert pred[0, -1, 0] == 0.0 and pred[0, -1, 4] == 0.5
    assert pred[1, -1, 3] == pytest.approx(0.75)
    assert np.allclose(pred[2, -1], pred[2, -2])


def test_support_confidence_counts_and_empty_group():
    report = g.reliability(
        np.array([0.0, 1.0, 1.0, 0.0]), np.array([0.1, 0.9, 0.4, 0.8])
    )
    assert report["threshold_70"] == dict(
        selected=2, true=1, false=1, precision=0.5, recall=0.5
    )
    assert sum(x["n"] for x in report["bins"]) == 4
    assert g.reliability(np.array([]), np.array([])) == dict(samples=0)


def test_historical_report():
    r = json.loads(g.REPORT.read_bytes())
    assert r["episodes"] == dict(train=144, calibrate=36, holdout=66)
    assert r["splits"]["calibrate"] == ["gap217_offset-117"]
    for k, path in (
        ("source", Path(g.__file__)),
        ("weights", g.WEIGHTS),
        ("header", g.RT / "body.hpp"),
    ):
        g.check(path, r[k + "_sha256"])
    assert r["cpp"]["ticks"] == 693887 and r["cpp"]["reset_exact"]
    assert max(r["cpp"]["peak_up_error"], r["cpp"]["peak_support_error"]) < 1e-10
    for v in r["scores"].values():
        for field in ("ticks", "censored", "foot_labels"):
            assert v["alarm"][field] == v["first"][field] + v["later"][field]
        assert v["near"]["80"]["foot_labels"] == v["near"]["80"]["ticks"] * 2
        assert v["alarm"]["foot_labels"] == v["alarm"]["ticks"]
    assert set(r["holdout_courses"]) == set(r["splits"]["holdout"])
