"""Synthetic clocks and counterfactuals for the Horizon single-decision probe."""
import numpy as np
import pytest

from tools import horizon_pulse as p


def history(n=100):
    return np.zeros(n, dtype=[(f+"_"+k, "f8") for f in p.FEET
                             for k in ("ankle_x", "sole_z", "support_fz", "wall", "pit")])


def test_selection_is_causal_and_counts_an_exact_160ms_tail():
    data = history()
    cmd = np.zeros((10, 2, 2))
    cmd[1, :] = [[.009, 0], [.012, 0]]
    cmd[2, :] = [[0, -.010], [.010, 0]]
    data["right_support_fz"][9] = 20
    data["left_pit"][20] = 1  # First post-command tick must not suppress the intervention.
    assert p.select(data, cmd) == (20, 0)
    assert p.select(data[:-1], cmd) is None
    cmd[2, 1, 0] = .011
    assert p.select(data, cmd) == (20, 1)
    data["right_wall"][19] = 1
    assert p.select(data, cmd) is None


def test_decompose_and_withdraw_only_one_foot():
    base = np.full((1, 29), .42, dtype=np.float32)
    scale = np.linspace(.1, .6, 29, dtype=np.float32)
    action = base.copy()
    action[0, p.PITCH] += np.array([[-.03, .02, .01], [0., .10, -.10]])/scale[p.PITCH]
    assert np.allclose(p.doses(action, base, scale)[0], [[.02, .02], [.10, -.05]], atol=1.e-7)
    muted = p.withdraw(action[0], base[0], 1)
    assert np.array_equal(action[0, :6], muted[:6])
    assert np.array_equal(base[0, 6:], muted[6:])
    action[0, 20] += .1
    with pytest.raises(ValueError):
        p.doses(action, base, scale)


def test_shared_clock_sign_and_contact_in_either_branch():
    data = history()
    alt = data.copy()
    data["right_ankle_x"][29::10] = .001*np.arange(1, 9)
    alt["right_sole_z"][29::10] = .002
    data["right_support_fz"][69] = 20
    alt["right_wall"][59] = 1
    kernels = dict(lift=[[.05, 0]]*8, reach=[[0, .2]]*8)
    r = p.response(data, alt, 20, "right", kernels, [.020, -.010])
    assert r["first_contact_ms"] == 80 and r["original_load_ms"] == 100 and r["muted_load_ms"] is None
    assert np.allclose(r["predicted_mm"], [[1., -2.]]*8)
    assert np.allclose(r["observed_mm"], [[i, -2.] for i in range(1, 9)])
    rows = [dict(r, eligible=True), dict(eligible=False)]
    report = p.summarize(rows)
    assert report["uncovered"] == 1 and report["eligible"] == 1
    assert report["80ms"]["contact"]["points"] == 4
    assert report["80ms"]["before_contact"]["points"] == 3
    assert report["160ms"]["at_or_after_contact"]["points"] == 5
    assert report["160ms"]["free"]["sole_z"]["relative_mae"] is None
    assert report["160ms"]["all"]["ankle_x"]["model_mae_mm"] == pytest.approx(3.5)
    assert report["160ms"]["all"]["ankle_x"]["zero_mae_mm"] == pytest.approx(4.5)
    alt["right_ankle_x"][19] = 1
    with pytest.raises(ValueError):
        p.response(data, alt, 20, "right", kernels, [.020, -.010])


def test_sign_ties_and_zero_denominators_do_not_imply_success():
    score = p.score(np.array([[0, 0], [1, 1], [-1, 0]]), np.array([[1, 0], [1, 0], [1, 0]]))
    assert score["ankle_x"]["signed_points"] == 2
    assert score["ankle_x"]["agreement"] == .5
    assert score["sole_z"]["agreement"] is None and score["sole_z"]["relative_mae"] is None
    assert p.summarize([dict(eligible=False)])["80ms"]["all"]["points"] == 0
