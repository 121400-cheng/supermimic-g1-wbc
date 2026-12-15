"""Synthetic same-history thresholds, post-integration clocks and MPC diagnostics."""

import numpy as np
import pytest

from tools import horizon_divergence as audit


def test_all_twelve_toggle_pairs_change_only_one_switch():
    count = 0
    for arm, flags in audit.FACTORS.items():
        for i, factor in enumerate(audit.FACTORS_BY_NAME):
            related = audit.without(arm, factor)
            if not flags[i]:
                assert related is None
                continue
            count += 1
            assert audit.FACTORS[related] == flags[:i]+(0,)+flags[i+1:]
    assert count == 12
    assert audit.without("horizon", "risk") == "dynmpc"
    assert audit.without("horizon", "resid") == "riskmpc"
    assert audit.without("horizon", "mpc") == "riskresid"


def test_effective_difference_is_in_radians_and_strictly_above_threshold():
    ref = np.zeros((8, 29))
    other = ref.copy()
    scale = np.full(29, .5)
    other[0, 0] = 1.e-9
    other[1, 3] = 2*audit.EPS_RAD
    other[5, 4] = -.0002
    when, gap = audit.divergence(other, ref, scale)
    assert audit.first(gap.max(1) > 0) == 0
    assert when == 5 and np.argmax(gap[when]) == 4
    assert gap[when, 4] == pytest.approx(.0001)
    other[6:] = 10
    assert audit.divergence(other, ref, scale)[0] == when
    other[7, 1] = np.nan
    with pytest.raises(ValueError, match="Nonfinite"):
        audit.divergence(other, ref, scale)


def test_first_csv_change_brackets_the_physics_step_and_truncation():
    a = np.zeros(20, dtype=[(name, "f8") for name in ("t", *audit.POSITIONS, "power")])
    a["t"] = (np.arange(len(a))+1)*.002
    b = a[:18].copy()
    assert audit.native_difference(a, b)["csv_start_ms"] is None
    b["power"][4] = 1.e-9
    b["x"][7] = .001
    b["right_sole_z"][14] = -.002
    result = audit.native_difference(a, b)
    assert result["common_ticks"] == 18 and result["unequal_lengths"]
    assert (result["csv_start_ms"], result["csv_end_ms"]) == (8, 10)
    assert result["first_fields"] == "power"
    assert result["position_1mm_ms"] == 30
    b["t"][9] += .001
    with pytest.raises(ValueError, match="clock"):
        audit.native_difference(a, b)


def test_blocked_candidate_does_not_always_change_the_first_command():
    bias = np.array([[0., 0., 0.], [-.02, 0., .02], [-.02, 0., .02]])
    feasible = np.array([True, True, False])
    result = audit.mpc_details(np.array([5., 2., 3.]), feasible, 1, bias)
    assert result["blocked"] == 1 and not result["optimum_excluded"]
    result = audit.mpc_details(np.array([5., 2., 1.]), feasible, 1, bias)
    assert result["optimum_excluded"] and not result["constraint_changed_first"]
    result = audit.mpc_details(np.array([2., 3., 1.]), feasible, 0, bias)
    assert result["constraint_changed_first"] and result["constraint_delta_mrad"] == 20.
    assert result["benefit_vs_zero"] == 0. and result["constraint_cost"] == 1.
    with pytest.raises(ValueError, match="MPC"):
        audit.mpc_details(np.array([2., 3., 1.]), feasible, 1, bias)


def test_native_subthreshold_changes_are_retained_without_imputing_an_event():
    record = dict(first_ms=None, csv_end_ms=80, csv_lag_ms=None, earlier_native=False,
                  passed=False, lead_passed=True, clean=False, lead_clean=False)
    summary = audit.summarize([record])
    assert summary["native_changed"] == summary["lost"] == 1
    assert summary["changed"] == 0
    assert summary["median_first_ms"] is None and summary["native_lag_ms"] is None
