"""Regression-only pitch calibration on synthetic policy packets."""

import numpy as np
import pytest

from tools import lead_servo as servo


def episode(n=12):
    rng = np.random.default_rng(421)
    q, v, u = rng.normal(size=(3, n+10, 29))
    idx = np.arange(n)[:, None] + np.arange(10)[None, :]
    obs = np.zeros((n, 997))
    obs[:, 60:930] = np.stack((q[idx], v[idx], u[idx]), axis=1).reshape(n, -1)
    control = dict(indices=[0, 4, 6, 10], scale=[.5, .4, .5, .4], tau_s=.065)
    return obs, u[10:], np.arange(1, n+1)*10, np.ones(n, dtype=bool), control


def test_packet_indices_and_velocity_units_match_causal_deployment():
    obs, actions, tick, valid, control = episode()
    valid[1] = False
    rows = servo.samples(obs, actions, tick, valid, control)
    assert rows.shape == (len(obs)-3, 2, 3, 10)

    def y(i, start, target=False):
        return .5*(obs[i, start+4]*(.4 if target else 1.)-obs[i, start]*(.5 if target else 1.))

    q, last_q, v = y(0, 321), y(0, 292), y(0, 611)
    older, last = y(0, 872, True), y(0, 901, True)
    u, next_u = .5*(actions[:2, 4]*.4-actions[:2, 0]*.5)
    np.testing.assert_allclose(rows[0, 0, 0], [1., q, .020*v, q-last_q, older-q-.065*v,
                                               last-older, u-last, y(1, 321)-q, y(2, 321)-q, next_u-u])
    np.testing.assert_allclose(rows[:, :, 0, 1:], .5*(rows[:, :, 2, 1:]-rows[:, :, 1, 1:]))
    np.testing.assert_allclose(rows[1, 1, 2, 1], obs[2, 331])
    actions[0, 0] += .1
    with pytest.raises(ValueError, match="previous action"):
        servo.samples(obs, actions, tick, valid, control)


@pytest.mark.parametrize(("slope", "expected"), [(-.2, 0.), (.25, .25), (.75, .5)])
def test_recover_direct_horizons_and_bound_the_lead(slope, expected):
    rng = np.random.default_rng(123)
    rows = rng.normal(size=(300, 10))
    beta = rng.normal(size=(7, 2))
    rows[:, 7:9] = rows[:, :7] @ beta
    rows[:, 9] = slope * rows[:, 6]
    actual, fitted, alpha = servo.fit(rows)
    np.testing.assert_allclose(actual, beta)
    assert fitted == pytest.approx(slope) and alpha == pytest.approx(expected)
    with pytest.raises(ValueError, match="Unidentifiable"):
        servo.fit(np.ones((30, 10)))


def test_holdout_cannot_change_fit_or_grouped_cross_validation():
    rng = np.random.default_rng(3)
    train = [(key, rng.normal(size=(42, 2, 3, 10))) for key in ("a", "a", "b", "c")]
    test = [("d", rng.normal(size=(42, 2, 3, 10)))]
    first = servo.profile(train, test)
    assert first["cross_validation"]["folds"]["a"]["n"] == 168
    test[0][1][..., 7:] *= -3
    changed = servo.profile(train, test)
    for key in ("alpha", "beta_20ms", "beta_40ms", "cross_validation"):
        assert first[key] == changed[key]
    assert first["holdout"] != changed["holdout"]
    with pytest.raises(ValueError, match="leakage"):
        servo.profile(train, train[:1])
