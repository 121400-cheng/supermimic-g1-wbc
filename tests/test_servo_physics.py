"""Synthetic, CPU-only tests for the joint-local closed-loop estimator."""

import json

import numpy as np
import pytest

from tools import servo_physics as servo
from tools.anchor_history import window
from tools.servo_identifiability import comparison, pool


def params(**kwargs):
    p = dict(natural_hz=3.0, damping_ratio=0.7, gain=1.0, delay_ms=0.0, play_rad=0.0, friction_rad=0.0)
    p.update(kwargs)
    return p


def trial():
    t = np.arange(1400, dtype=np.int64) * 2_000_000
    t[620:] += 300_000
    t[750:] += 32_000_000
    u = np.sin(t / 1e8) * 0.1
    return t, u, np.zeros((t < 1e9).sum())


def test_irregular_delayed_step_cannot_act_until_arrival():
    t, u, q = trial()
    u[:] = 0.0
    u[619:] = 1.0
    y = servo.predict(t, u, q, params(delay_ms=3.75))
    # t621 - (t619+3.75ms) = 0.55ms.
    h = (t[621] - t[619] - 3_750_000) * 1e-9
    omega = 2 * np.pi * 3.0
    expected = (h * omega) ** 2 / (1.0 + 2 * 0.7 * h * omega + (h * omega) ** 2)
    np.testing.assert_array_equal(y[:621], 0.0)
    assert y[621] == pytest.approx(expected, rel=1e-12)


def test_prefix_is_causal_and_freezes_at_one_second():
    t, u, q = trial()
    u[:] = 0.0
    q[:] = 0.031
    q[:100] = 0.52  # old transient outside [200,1000) ms
    y = servo.predict(t, u, q, params())
    np.testing.assert_allclose(y[100:], 0.031, rtol=1e-12)
    np.testing.assert_array_equal(y[:100], 0.0)
    q[400:] += 0.08
    z = servo.predict(t, u, q, params())
    np.testing.assert_array_equal(y[:400], z[:400])
    np.testing.assert_allclose(z[500:], 0.051)
    with pytest.raises(ValueError, match="exactly"):
        servo.predict(t, u, np.zeros(len(t)), params())


def test_future_commands_do_not_enter_response_even_across_gap():
    t, u, q = trial()
    p = params(delay_ms=7.4, play_rad=0.003, friction_rad=0.009)
    y = servo.predict(t, u, q, p)
    changed = u.copy()
    changed[750:] += 1.0
    z = servo.predict(t, changed, q, p)
    np.testing.assert_array_equal(y[:751], z[:751])
    assert len(y) == len(t) and np.max(abs(z - y)) > 0.1
    assert np.isfinite(z).all()


def test_static_friction_and_play_have_distinct_thresholds():
    t, u, q = trial()
    u[:] = 0
    u[600:] = 0.007
    for p in (
        params(play_rad=0.008),
        params(friction_rad=0.008),
        params(play_rad=0.004, friction_rad=0.004),
    ):
        np.testing.assert_array_equal(servo.predict(t, u, q, p), 0.0)
    assert servo.predict(t, u, q, params())[-1] == pytest.approx(0.007, abs=1.0e-7)
    u[800:] = 0.05
    u[1000:] = 0.046  # a reversal smaller than the play dead zone
    y = servo.predict(t, u, q, params(play_rad=0.01))
    assert y[-1] == pytest.approx(0.04, abs=1e-6)


def test_reject_bad_inputs_and_bad_coefficients():
    t, u, q = trial()
    with pytest.raises(ValueError, match="parameters"):
        servo.predict(t, u, q, params(friction_rad=-0.001))
    with pytest.raises(ValueError, match="parameters"):
        servo.predict(t, u, q, params(delay_ms=np.nan))
    t[300] = t[299]
    with pytest.raises(ValueError, match="clock"):
        servo.predict(t, u, q, params())


def test_only_a_bursts_enter_identification(monkeypatch):
    t = np.arange(0, 64_000_000_000, 10_000_000, dtype=np.int64)
    u = np.sin(t / 1e8) * 0.07
    cal = u[t < 1e9]
    linear = params()
    nonlinear = params(play_rad=0.002, friction_rad=0.008)
    a = servo.predict(t, u, cal, linear)
    b = servo.predict(t, u, cal, nonlinear)
    # Guard excluded measured data and commands from all later bursts.
    outside = ~window(t, "fit") & (t >= 1e9)
    a[outside] = b[outside] = np.nan
    u[t >= 62e9] = np.nan
    calls = []

    def identify(data, seeds, n):
        np.testing.assert_array_equal(data[-1], a[window(t, "fit")])
        calls.append(n)
        return servo._coefficients(linear if n == 4 else nonlinear)

    monkeypatch.setattr(servo, "_identify", identify)
    m = servo.fit(t, u, a, t, u, b)
    assert calls == [4, 6]
    assert m["selected"] == "nonlinear"
    assert m["a_samples"] == m["b_samples"] == int(window(t, "fit").sum())
    assert servo.fit(t, u, a, t, u, a)["selected"] == "linear"
    json.dumps(m, allow_nan=False)
    u[t >= 62e9] = 0.0
    p = servo.predict(t, u, b[t < 1e9], m)
    np.testing.assert_array_equal(p, servo.predict(t, u, b[t < 1e9], m["nonlinear"]))
    np.testing.assert_allclose(
        np.sqrt(np.mean((p - b)[window(t, "fit")] ** 2)), m["validation_rmse"]["nonlinear"]
    )


def test_real_optimizer_on_synthetic_data():
    pytest.importorskip("scipy.optimize")
    if not hasattr(servo._simulate, "py_func"):
        pytest.skip("Numba acceleration unavailable for the optimizer smoke test")
    t = np.arange(0, 63_000_000_000, 10_000_000, dtype=np.int64)
    u = np.sin(t / 1e8) * 0.1 + np.cos(t / 4e7) * 0.03
    u[t < 1e9] = 0.0
    q = servo.predict(
        t, u, u[t < 1e9], params(natural_hz=2.0, damping_ratio=0.75, gain=0.8, delay_ms=4.0)
    )
    m = servo.fit(t, u, q, t, u, q)
    assert m["fit_rmse"]["linear"] < 1.0e-8
    assert m["validation_rmse"]["linear"] < 1.0e-8
    assert m["linear"]["play_rad"] == m["linear"]["friction_rad"] == 0.0


def test_pooled_rmse_weights_counts_and_reports_both_signs():
    def row(n, rmse, delta):
        return dict(
            b_samples=n,
            full=dict(validation_rmse=rmse),
            refits={
                k: dict(validation=comparison(rmse + delta, rmse))
                for k in ("no_delay", "no_play", "neither")
            },
        )

    summary = pool([row(3, 0.02, 0.001), row(1, 0.04, -0.0001)])
    assert summary["full_rmse"] == pytest.approx(np.sqrt((3 * 0.02**2 + 0.04**2) / 4))
    assert summary["no_play"]["joints_within_one_pct"] == 1
