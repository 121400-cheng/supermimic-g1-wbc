"""Small numerical checks for the offline MPC sensitivity experiment."""

import numpy as np
import pytest

from tools import horizon_precision as hp


def test_mask_precedes_minimum_and_scope_of_cost_bound():
    costs = np.array([[-1., 0., .5*hp.WIDTH, hp.WIDTH, 2*hp.WIDTH]])
    mask = np.array([[False, True, True, True, True]])
    winner, weights, regret = hp.weights(costs, mask)
    np.testing.assert_array_equal(winner, [1])
    np.testing.assert_allclose(weights, [[0., 2/3, 1/3, 0., 0.]])
    np.testing.assert_allclose(regret, [hp.WIDTH/6])
    assert regret[0] <= hp.WIDTH
    # Isolation outside the window and permutation symmetry at a feasible tie.
    _, w, _ = hp.weights(np.array([[1., 2., 3.], [2., 2., 2.]]), np.ones((2, 3), bool))
    np.testing.assert_allclose(w, [[1., 0., 0.], [1/3, 1/3, 1/3]])


@pytest.mark.parametrize("cost, mask, width", [
    ([[1., 2.]], [[False, False]], hp.WIDTH), ([[np.nan]], [[True]], hp.WIDTH),
    ([[1.]], [[1]], hp.WIDTH), ([[1.]], [[True]], 0.), ([[1.]], [[True]], np.inf),
    ([[1., 2.]], [[True]], hp.WIDTH),
])
def test_reject_invalid_tables(cost, mask, width):
    with pytest.raises(ValueError):
        hp.weights(cost, mask, width)


def test_one_ulp_flip_uses_real_foot_basis():
    from horizon_policy import FootMPC

    controller = FootMPC({axis: np.zeros((8, 2)) for axis in ("lift", "reach")})
    sample = hp.synthetic(controller)
    assert sample["original"] == 0 and sample["perturbed"] == 21
    assert sample["hard_max_rad"] == pytest.approx(.08)
    assert sample["blend_max_rad"] < .001
    assert sample["max_weighted_cost_gap"] < hp.WIDTH


def test_slew_bounds_and_change_of_mask():
    cost = np.zeros((1, 2), np.float32)
    plans = np.zeros((1, 2, 8, 3), np.float32)
    plans[0, 1, :2, 1] = [.08, .04]
    both, only_first = np.array([[True, True]]), np.array([[True, False]])
    previous = np.array([[.14, 0., 0.]], np.float32)  # A base jump above 0.10 must not grow.
    a = hp.select(cost, both, plans, previous)
    b = hp.select(cost, only_first, plans, previous)
    assert a["info"]["max_first_excess_rad"] == 0.
    assert a["info"]["max_inner_slew_rad"] == pytest.approx(.02)
    # A feasibility change can still move the blend discontinuously with unchanged costs.
    assert hp.compare(a, b, np.ones(3))["blend"]["max_rad"] == pytest.approx(.04)
    plans[0, 1, 0, 0] = .02
    with pytest.raises(ValueError, match="pitch bounds"):
        hp.select(cost, both, plans, previous)
    plans[0, 1, 0, 0] = 0.
    plans[0, 1, 4, 1] = .15
    with pytest.raises(ValueError, match="pitch bounds"):
        hp.select(cost, both, plans, previous)
