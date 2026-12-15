"""Causal one-factor lag experiments, independent FIFO clocks and paired scores."""

from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest

from tools import lead_lag as lag


def test_matrix_controls_everything_except_the_intended_factor():
    cases = lag.bases()
    assert len(cases) == 5 and len(lag.ACTORS) == 8
    assert {c["width_mm"] for c in cases} == {202, 221, 239, 263, 277}
    for c in cases:
        original = deepcopy(c)
        for setting, flag, value in (("motor8", "--motor-tau-ms", "8"), ("actuator16", "--actuator-ms", "16")):
            expected = deepcopy(c)
            flags = expected["flags"]
            flags[flags.index(flag) + 1] = value
            assert lag.variant(c, setting) == expected
            assert "--noise" not in flags and flags[flags.index("--sensor-ms") + 1] == "8"
        assert c == original
    corrupted = deepcopy(cases[0])
    corrupted["flags"].append("--noise")
    with pytest.raises(ValueError):
        lag.variant(corrupted, "motor8")


def log(delay, n=100):
    k = np.arange(n)
    issued = k // 10 + 1
    applied = np.where(k >= delay, (k - delay) // 10 + 1, 0)

    def age(seq):
        sensor_at = np.maximum((seq - 1) * 10 - 4, 0)
        return np.where(seq, (k - sensor_at) * 2000, 0)

    fields = dict(t=(k + 1) * .002, policy_seq=issued, applied_seq=applied,
                  packet_seq=np.maximum(k + 1 - delay, 0), applied_age_us=age(applied),
                  sensor_age_us=np.minimum(k, 4) * 2000, send_age_us=np.minimum(k, delay) * 2000,
                  action_age_us=age(issued), scan_age_us=(k % 10) * 2000, survived=np.ones(n))
    extra = ("stop", "fail_drop", "fail_tilt", "fail_height", "dropped", "rejected", "rx_fault", "late_us")
    rows = np.zeros(n, dtype=[(name, "f8") for name in (*fields, *extra)])
    for key, values in fields.items():
        rows[key] = values
    return rows


@pytest.mark.parametrize("setting,ticks,maximum", [("combined", 4, 34), ("motor8", 4, 34), ("actuator16", 8, 42)])
def test_independent_sensor_and_command_clocks(setting, ticks, maximum):
    results = lag.clocks(log(ticks), setting)
    assert results["timing"]["first_effect_tick"] == ticks
    assert results["timing"]["applied_ms"]["max"] == maximum
    with pytest.raises(ValueError, match="applied_seq"):
        lag.clocks(log(12 - ticks), setting)
    for key in ("sensor_age_us", "action_age_us", "applied_age_us", "send_age_us", "packet_seq",
                "scan_age_us", "policy_seq", "rx_fault", "fail_drop"):
        bad = log(ticks)
        bad[key][25] += 1
        with pytest.raises(ValueError):
            lag.clocks(bad, setting)


def test_balanced_panel_counts_both_directions_and_rejects_duplicate():
    rows = [dict(setting=s, actor=a, case=c["case"], **dict.fromkeys(lag.METRICS, False))
            for s in lag.SETTINGS for a in lag.ACTORS for c in lag.bases()]
    cases = lag.bases()
    for r in rows:
        if r["setting"] == "motor8" and (r["actor"], r["case"]) in (
                ("lead_s2", cases[1]["case"]), ("plan_s2", cases[2]["case"])):
            r.update(passed=True, clean_pass=True)
    totals = lag.aggregate(rows)
    pair = totals["paired"]["motor8"]["lead_vs_plan"]["clean_pass"]
    assert pair["gained"] == pair["lost"] == 1
    assert pair["gained_cases"] == ["s2/" + cases[1]["case"]]
    assert pair["lost_cases"] == ["s2/" + cases[2]["case"]]
    assert totals["vs_combined"]["motor8"]["lead"]["passed"]["gained"] == 1
    assert totals["stats"]["actuator16"]["lead"]["count"] == 10
    with pytest.raises(ValueError, match="Missing"):
        lag.aggregate(rows[:-1] + [rows[0]])


def test_first_free_flight_response_when_native_panel_is_present():
    """Inspect the actual logged response independently of the flags in the JSON.

    These five scenes initialize in free flight. At the first active tick from
    rest, forward displacement scales with filtered torque. Mechanical power
    scales quadratically because both torque and joint speed scale by alpha.
    This invariant is specific to this deterministic startup, not general gait.
    """
    root = Path("runs/g1_lead/lag")
    if not (root / "summary.json").is_file():
        pytest.skip("Run python -m tools.lead_lag for the native integration panel")

    def first(path, tick):
        rows = np.genfromtxt(path, delimiter=",", names=True, max_rows=tick + 1)
        assert not rows["applied_seq"][:tick].any() and rows["applied_seq"][tick] == 1
        assert not rows["left_support_fz"].any() and not rows["right_support_fz"].any()
        assert rows["saturated"][tick] == 0 and rows["power_W"][tick] > 0
        return rows[tick]

    ratio = np.expm1(-2 / 8) / np.expm1(-2 / 4)
    for actor in lag.ACTORS:
        for case in lag.bases():
            file = Path(actor) / (case["case"] + ".csv")
            baseline = first(lag.SOURCE / file, 4)
            for name, tick, expected in (("motor8", 4, ratio), ("actuator16", 8, 1.)):
                changed = first(root / name / file, tick)
                np.testing.assert_allclose(changed["peak_ratio"], baseline["peak_ratio"], rtol=1e-8)
                np.testing.assert_allclose(changed["x"] / baseline["x"], expected, rtol=1e-8)
                np.testing.assert_allclose(changed["power_W"] / baseline["power_W"], expected**2, rtol=1e-8)
