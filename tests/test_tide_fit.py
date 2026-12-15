"""Causality, timing, interpolation and native audit checks for Tide."""

import json
from pathlib import Path

import numpy as np
import pytest

from tools import tide_fit as f


def test_prefix_causality_missing_scans_and_history():
    rng = np.random.default_rng(134)
    x = rng.normal(size=(130, 116)).astype(np.float32)
    x[:, 46:109] = -0.8
    x[0, 46:58] = np.linspace(-0.05, 0.06, 12)
    x[1, 46:57] = 0.12
    x[10, 46:54] = 0.15
    x[20, 46:55] = -0.07
    y = f.features(x)
    assert y.shape == (130, f.WIDTH)
    assert y[0, 45] == x[0, 52]
    assert y[9, 45] == y[0, 45] and y[10, 45] == 0.0
    assert y[20, 45] == x[20, 46]
    assert not y[0, 46:].any()
    for j, lag in enumerate(f.LAGS):
        assert y[93, 46 + 26 * j] == float(x[93, 0]) - float(x[93 - lag, 0])
        assert y[4, 46 + 26 * j] == float(x[4, 0]) - float(x[0, 0])
    assert np.array_equal(f.features(x[:72]), y[:72])
    x[72:] = np.nan
    x[:72, 113:115] = 13.0
    assert np.array_equal(f.features(x)[:72], y[:72])


def test_near_gate_matches_span_cadence_and_visibility():
    x = np.zeros((140, 116), np.float32)
    x[:, 112] = 1
    x[4, 109:111] = [0.01, 0.17]
    x[8, 115] = 50
    x[12, 115] = 51
    x[16, 111] = 21
    x[24, 112] = 0
    t = np.flatnonzero(f.nearby(x))
    assert 0 not in t and 8 in t and 12 not in t and 16 not in t and 24 not in t
    assert t[-1] == 104 and (t % 4 == 0).all()
    pose = np.zeros((141, 37))
    pose[:, 3] = np.arange(141) ** 2
    for h in (40, 80, 120):
        _, ref = f.prior.select(x, pose, h // 2)
        vals = f.labels(pose[:, 3], t, np.array([h]))[:, 0]
        assert np.array_equal(vals[np.isfinite(vals)], ref[:, 12])


def test_clock_at_current_sender_and_censored_knots():
    z = np.arange(61) * -0.001
    labels = f.labels(z, np.array([0, 1, 48, 49]))
    assert labels[0, 1] == pytest.approx(-0.020)
    assert labels[0, -2] == pytest.approx(-0.060)
    assert labels[1, -3] == pytest.approx(-0.050)
    assert np.isnan(labels[0, -1]) and np.isnan(labels[1, -2])
    assert labels[2, 0] == pytest.approx(-0.012) and np.isnan(labels[3]).all()


def test_bounds_and_read_only_interpolation():
    y = np.tile(np.linspace(-0.05, 0.04, 7), (8, 1))
    original = y.copy()
    z = f.interpolate(y, [-1.0, 12.0, 24.0, 32.0, 136.0, 200.0, np.inf, np.nan])
    assert z == pytest.approx([0.0, -0.025, -0.05, -0.0425, 0.04, 0.04, 0.0, 0.0])
    assert np.array_equal(y, original)


def test_mask_and_error_sign():
    y = np.array([np.nan, -0.03, 0.02])
    est = np.array([0.0, -0.03, 0.03])
    result = f.quality(y, [np.zeros_like(y), est, est])
    assert result["samples"] == 2 and result["censored"] == 1
    assert result["static"]["sign_miss_10mm"] == result["descending_10mm"] == 1
    assert result["tide"]["bias_mm"] == pytest.approx(5.0)
    assert result["tide"]["mae_mm"] == pytest.approx(5.0)
    assert result["tide"]["sign_miss_10mm"] == 0
    assert f.quality(y[:1], [est[:1]] * 3) == dict(samples=0, censored=1)


def test_calibration_is_bounded_and_deterministic(monkeypatch):
    monkeypatch.setattr(f, "raw", lambda a, b: np.full((2, len(f.MS)), 100.0))
    y = np.full((2, len(f.MS)), 0.06)
    y[1, -2:] = np.nan
    model = {}
    curve = f.calibrate(model, None, y)
    assert len(curve) == len(f.LIMITS) * len(f.GAINS)
    assert model == dict(gain=f.GAINS[0], limit=60.0)
    assert f.offsets(None, model) == pytest.approx(np.full_like(y, 0.06))


def test_frozen_history_and_native_audit():
    r = json.loads(f.REPORT.read_bytes())
    base = json.loads(f.prior.OUT.read_bytes())
    assert (
        r["episodes"] == base["episodes"] == dict(train=144, calibrate=36, holdout=66)
    )
    assert r["splits"] == base["splits"] and r["splits"]["calibrate"] == [
        "gap217_offset-117"
    ]
    all_courses = [k for group in r["splits"].values() for k in group]
    assert len(set(all_courses)) == len(all_courses)
    assert r["capture_sha256"] == base["capture_sha256"]
    assert r["historical_sha256"] == base["historical_sha256"]
    for file, field in (
        (f.RT / "vertical.hpp", "header_sha256"),
        (f.WEIGHTS, "weights_sha256"),
        (Path(f.__file__), "source_sha256"),
        (f.ARC, "arc_fit_sha256"),
        (f.prior.OUT, "span_fit_sha256"),
    ):
        f.check(file, r[field])
    c = r["cpp"]
    assert (
        c["episodes"] == 246 and c["ticks"] == 693887 and c["max_abs_error_m"] < 1.0e-10
    )
    assert c["reset_exact"] and c["bounds_checked"]
    assert sum(v["warning"]["ticks"] for v in r["scores"].values()) == c["alerts"]
    for split, rows in r["scores"].items():
        assert rows["first_warning"]["ticks"] == rows["warning"]["active_episodes"]
        for horizon in f.prior.HORIZONS:
            a = rows["near"][str(horizon)]
            b = base["scores"][str(horizon)][split]
            assert a["samples"] == b["samples"]
            assert a["span"]["rmse_mm"] == pytest.approx(b["fit_height_mm"])
    assert set(r["holdout_courses"]) == set(r["splits"]["holdout"])
    assert (
        sum(k["warning"]["ticks"] for k in r["holdout_courses"].values())
        == r["scores"]["holdout"]["warning"]["ticks"]
    )
