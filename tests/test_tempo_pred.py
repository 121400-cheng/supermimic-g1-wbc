"""Causal progress, load renewal, truncation, interpolation and historic parity."""

from pathlib import Path
import json

import numpy as np
import pytest

from tools import tempo_pred as p


def trace(n=800):
    x = np.zeros((n, 116), dtype=float)
    x[:, 42] = 0.8
    pose = np.zeros((n + 1, 37))
    pose[:, 4] = 1.0
    return dict(
        **p.previous.geometry(pose),
        x=x,
        fall=False,
        counts=p.load_counts(np.zeros((n, 2), dtype=bool)),
    )


def test_relative_progress_and_end_speed():
    r = trace()
    r["pos"][:, 0] = np.arange(801) * 0.0014
    r["pos"][261:, 0] += 0.02
    y = p.labels(r, [10], [400, 600])
    assert y[0, 0, 0] == pytest.approx(0.28)
    assert y[0, 1, 0] == pytest.approx(0.44)
    assert y[0, 0, 1] == pytest.approx(0.7)
    assert y[0, 1, 1] == pytest.approx(0.9)
    assert not y[0, :, 2:].any()
    r["left"][10] = [-1.0, 0.0]
    rotated = p.labels(r, [10], [400])
    assert rotated[0, 0, 0] == pytest.approx(0.0)
    assert np.array_equal(rotated[0, 0, 2:], [1, 1, 0])


def test_renewed_load_excludes_held_and_short_contacts():
    x = np.zeros((800, 2), dtype=bool)
    x[5:70, 0] = True
    x[105:109, 0] = True
    x[155:160, 1] = True
    x[320:325, 0] = True
    r = trace()
    r["counts"] = p.load_counts(x)
    y = p.labels(r, [50], [340, 548, 550])
    assert np.array_equal(y[0, :, 4], [0.0, 0.0, 1.0])
    assert np.array_equal(r["counts"][-1], [2, 1])
    # A contact already starting at the sender cannot satisfy a later renewal.
    assert p.labels(r, [156], [400])[0, 0, 4] == 0.0


def test_early_termination_retains_known_binary_evidence():
    r = trace(n=220)
    r["pos"][:, 0] = np.arange(221) * 0.0016
    r["tilt"][175] = 0.5
    y = p.labels(r, [0], [340, 440, 460])
    assert np.array_equal(y[0, :, 2], [0.0, 1.0, 1.0])
    assert np.isnan(y[0, 2, [0, 1, 3, 4]]).all()
    r["fall"] = True
    y = p.labels(r, [0], [340, 440, 460])
    assert np.array_equal(y[0, :, 3], [0.0, 1.0, 1.0])
    assert np.array_equal(y[0, :, 4], [0.0, 0.0, 0.0])
    assert np.isnan(y[0, 2, :2]).all() and np.isfinite(y[0, 1, :2]).all()


def test_features_are_prefix_causal():
    x = np.random.default_rng(113).normal(size=(240, 116)).astype(np.float32)
    expected = p.features(x[:161])
    x[161:] = 321.0
    assert expected.shape == (161, p.WIDTH)
    assert np.array_equal(expected, p.features(x)[:161])
    assert np.array_equal(expected[:, 42], x[:161, 42])


def test_interpolates_displacements_and_keeps_slow_nonmonotone(monkeypatch):
    x = trace(10)["x"]

    def fake(f, model):
        z = np.zeros((len(f), len(p.MS), 5))
        z[:, 1, :] = [1.0, 1.0, 60.0, 60.0, 60.0]
        return z

    monkeypatch.setattr(p, "raw", fake)
    y = p.predict(x, dict(gain=np.ones(2), temps=np.ones(3)), np.full(len(x), 70.0))
    assert y[0, 12, 0] == pytest.approx((0.8 * 0.34 + 1.05 * 0.4) / 2)
    assert y[0, 12, 1] == pytest.approx(1.0)
    assert y[0, 12, 3] == pytest.approx(0.75)
    assert np.array_equal(y[0, 2, 2:], [1.0, 0.5, 1.0])


def test_forecast_reference_and_velocity_coverage():
    y = np.array([[np.nan, np.nan, 1.0, 1.0, 0.0], [0.28, 0.78, 0.0, 0.0, 1.0]])
    out = p.summarize(
        np.zeros_like(y),
        y,
        np.array([[0.3, 0.8], [0.3, 0.8]]),
        np.array([1.0, 0.0]),
        [0.5, 0.5, 0.5],
    )
    assert out["vx_mps"]["samples"] == 1 and out["risk"]["samples"] == 2
    assert out["dx_mm"]["command_mae"] == pytest.approx(20.0)
    assert out["support"]["train_brier"] == 0.25 and out["risk"]["landing_brier"] == 0.0


def test_verified_report():
    d = json.loads(p.REPORT.read_bytes())
    assert d["episodes"] == dict(train=144, calibrate=36, holdout=66)
    assert d["splits"]["calibrate"] == ["gap217_offset-117"]
    groups = [set(g) for g in d["splits"].values()]
    assert len(set.union(*groups)) == sum(map(len, groups))
    for k, path in (
        ("source", Path(p.__file__)),
        ("weights", p.WEIGHTS),
        ("header", p.RT / "forecast.hpp"),
    ):
        p.check(path, d[k + "_sha256"])
    assert d["cpp"]["ticks"] == 693887 and d["cpp"]["queries_per_tick"] == 15
    assert (
        d["cpp"]["reset_exact"]
        and max(v for k, v in d["cpp"].items() if k.startswith("peak_")) < 1e-10
    )
    for group in d["scores"].values():
        for key in ("alarm", "adaptive_first", "paired_eta", "load"):
            for ms, r in group[key].items():
                for channel in ("dx_mm", "vx_mps", "risk", "slow", "support"):
                    assert r[channel]["samples"] + r[channel]["censored"] == r["issued"]
                assert ("landing_brier" in r["risk"]) == (int(ms) <= 600)
                if key in ("paired_eta", "load"):
                    assert r["issued"] == group["matching"]["loaded"]
    h = d["scores"]["holdout"]
    assert h["adaptive_first"]["600"]["issued"] == 45 and h["matching"]["loaded"] == 36
