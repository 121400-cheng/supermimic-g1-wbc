"""Causal windows, true load timing, incomplete runs and frozen model evidence."""

import json
from pathlib import Path
import numpy as np
import pytest
from tools import landing_pred as p


def trace(n=12):
    pose = np.zeros((n + 1, 37))
    pose[:, 4] = 1.0
    return dict(**p.geometry(pose), fall=False)


def test_local_heading_and_relative_height():
    pose = np.zeros((12, 37))
    pose[:, 4] = 1.0
    pose[3, [4, 7]] = np.sqrt(0.5)
    pose[3, 1:4] = [2.0, 1.0, 0.75]
    pose[6, 1:4] = [2.08, 3.0, 0.77]
    record = dict(**p.geometry(pose), fall=False)
    y = p.labels(record, [3], [6.0])
    assert y[0, 0, :3] == pytest.approx([-0.08, 0.02, 0.0])


def test_cumulative_excursion_and_right_censoring():
    s = trace()
    s["pos"][3, 1] = 0.12
    s["pos"][4, 2] = -0.10
    s["tilt"][5] = 0.43
    s["tilt"][7] = 0.431
    y = p.labels(s, [0, 8], [12, 16, 26])
    assert np.array_equal(y[0, :, 3], [0.0, 1.0, 1.0])
    assert np.isnan(y[0, 2, :3]).all() and np.isnan(y[1]).all()
    s["fall"] = True
    y = p.labels(s, [8], [6, 8, 10])
    assert np.array_equal(y[0, :, 3], [0.0, 1.0, 1.0])
    assert not np.isnan(y[0, 1]).any() and np.isnan(y[0, 2, 0])


@pytest.mark.parametrize("axis,delta", [(1, -0.121), (1, 0.121), (2, -0.101)])
def test_short_event_not_lost_between_knots(axis, delta):
    s = trace()
    s["pos"][2, axis] = delta
    y = p.labels(s, [0], [8, 10])
    assert np.array_equal(y[0, :, 3], [1.0, 1.0])
    assert np.all(y[0, :, :3] == 0.0)


def test_touchdown_transition_and_clock():
    a = np.zeros(300, dtype=bool)
    a[4:13] = True
    a[20:24] = True
    a[29:34] = True
    assert p.touchdown(a, 3) == 5
    assert p.touchdown(a, 9) == 30
    a[29:] = False
    a[208:213] = True
    assert p.touchdown(a, 9) == 209
    assert p.touchdown(a, 8) is None
    assert p.touchdown(a[:-89], 9) is None


def test_causal_history_and_clamped_interpolation(monkeypatch):
    x = np.random.default_rng(177).normal(size=(90, 116)).astype(np.float32)
    prefix = p.features(x[:63])
    x[63:] = 300.0
    assert np.array_equal(prefix, p.features(x)[:63])
    assert prefix.shape[1] == p.WIDTH

    def fake(f, model):
        out = np.zeros((len(f), 9, 4))
        out[:, 1, 3] = 60.0
        out[:, :, 0] = np.arange(9)
        out[:, :, 1] = -99.0
        out[:, :, 2] = 99.0
        return out

    monkeypatch.setattr(p, "raw", fake)
    y = p.predict(x[:3], dict(temperature=1.0), np.array([70.0, 0.0, 500.0]))
    assert y[0, 9] == pytest.approx([0.03, -0.5, 1.6, 0.75])
    assert np.all(np.diff(y[:, :9, 3], axis=1) >= 0.0)
    assert np.array_equal(y[1, 9], y[1, 0]) and np.array_equal(y[2, -1], y[2, 8])


def test_deaths_retained_only_for_risk():
    y = np.array([[np.nan, np.nan, np.nan, 1.0], [0.0, 0.0, 0.0, 0.0]])
    result = p.summarize(np.zeros_like(y), y, np.zeros(2), 0.5)
    assert result["tilt_deg"]["samples"] == 1
    assert result["risk"]["samples"] == 2
    assert result["risk"]["train_brier"] == 0.25
    assert result["risk"]["brier"] == 0.5


def test_frozen_report():
    r = json.loads(p.REPORT.read_bytes())
    assert r["episodes"] == dict(train=144, calibrate=36, holdout=66)
    assert r["splits"]["calibrate"] == ["gap217_offset-117"]
    groups = [set(g) for g in r["splits"].values()]
    assert len(set.union(*groups)) == sum(map(len, groups))
    for k, path in (
        ("source", Path(p.__file__)),
        ("weights", p.WEIGHTS),
        ("header", p.RT / "landing.hpp"),
    ):
        p.check(path, r[k + "_sha256"])
    assert r["cpp"]["ticks"] == 693887 and r["cpp"]["reset_exact"]
    assert max(v for k, v in r["cpp"].items() if k.startswith("peak_")) < 1e-10
    for v in r["scores"].values():
        for h in ("120", "300", "600"):
            assert (
                v["alarm"][h]["issued"]
                == v["first"][h]["issued"] + v["later"][h]["issued"]
            )
            assert (
                v["paired_eta"][h]["issued"]
                == v["load"][h]["issued"]
                == v["matching"]["loaded"]
            )
            assert v["load"][h]["issued"] <= v["adaptive_first"][h]["issued"]
            for key in ("dy_mm", "dz_mm", "tilt_deg", "risk"):
                values = v["alarm"][h][key]
                assert values["censored"] + values["samples"] == v["alarm"][h]["issued"]
    assert set(r["holdout_courses"]) == set(r["splits"]["holdout"])
