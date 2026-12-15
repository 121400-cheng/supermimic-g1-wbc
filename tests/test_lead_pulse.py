"""Censoring, single-command interventions and within-seed pulse comparisons."""

import numpy as np
import pytest

from tools import lead_pulse as probe


def test_reach_and_assist_select_different_events_and_preserve_original_request():
    def event(tick, amount, loaded=False):
        return dict(tick=str(tick), foot="right", loaded=str(loaded), request_rad=".02",
                    assist_rad=str(amount), correction_rad=str(.02 + amount))

    events = [event(10, .009, True), event(20, .004), event(30, .005), event(40, .01)]
    assert probe.select(events, "reach") == events[1]
    assert probe.select(events, "assist") == events[2]
    assert probe.select(events[:2], "assist") is None
    rad = probe.amount(events[2], "assist")
    assert rad == .005 and probe.amount(events[2], "reach") == .025
    scale = np.linspace(.1, .5, 29)
    action = np.zeros(29)
    action[[6, 10]] = np.array([-.025, .025])/scale[[6, 10]]
    muted = probe.pulse.remove_reach(action, scale, "right", rad)
    np.testing.assert_allclose((muted*scale)[[6, 10]], [-.02, .02])
    for bad in (event(10, -.005), event(10, .011), dict(events[2], correction_rad=".03")):
        with pytest.raises(ValueError, match="decomposition"):
            probe.amount(bad, "assist")


def response(original_ms=None, muted_ms=None, n=80):
    names = ("left_ankle_x", "left_support_fz", "left_wall", "right_wall", "left_pit", "right_pit")
    actual = np.zeros(90, dtype=[(key, "f8") for key in names])
    muted = actual.copy()
    actual["left_ankle_x"][10:] = np.arange(1, 81)*.001
    for data, ms in ((actual, original_ms), (muted, muted_ms)):
        if ms:
            data["left_support_fz"][10+ms//2-1] = 20
    return probe.response(actual, muted[:10+n], 10, "left", 1.)


def test_load_on_muted_branch_ends_the_strict_preload_window():
    row = response(80, 60)
    assert row["load_order"] == "muted_first"
    assert row["first_load_ms"] == 60 and row["load_ms"] == 80
    assert row["before_load_mm"] == pytest.approx(29)
    assert row["at_first_load_mm"] == row["at_muted_load_mm"] == pytest.approx(30)
    assert row["at_load_mm"] == pytest.approx(40)
    assert row["pre_20_mm"] == pytest.approx(10) and row["pre_60_mm"] is None
    assert response(2, None)["before_load_mm"] is None
    assert response(20, 40)["early_load"]
    assert response(80, 80)["load_order"] == "same"


def test_no_load_or_censored_windows_do_not_create_contact_observations():
    rows = [dict(r, eligible=True, withdrawn="reach")
            for r in (response(80, 60), response(None, None), response(30, 120, n=30))]
    assert rows[1]["before_load_mm"] is None and rows[1]["pre_100_mm"] is not None
    assert rows[2]["truncated"] and rows[2]["load_order"] == "original_only"
    result = probe.summarize([*rows, dict(eligible=False, withdrawn="reach")])
    assert result["eligible"] == 3 and result["complete"] == 2 and result["truncated"] == 1
    assert result["by_time"]["at_first_load_mm"]["n"] == 1
    assert result["by_time"]["pre_100_mm"]["n"] == 1
    with pytest.raises(ValueError, match="Mixed"):
        probe.summarize([*rows, dict(eligible=False, withdrawn="assist")])


def test_wrong_or_repeated_trigger_and_later_mutations_are_rejected():
    baseline = np.arange(4*29).reshape(4, 29)
    actual = baseline.copy()
    actual[1, 4] += 2
    key, replacement = baseline[1], actual[1]
    probe.check_intervention(key, replacement, baseline, actual, 1)
    actual[3, 3] += 1
    with pytest.raises(ValueError, match="Other decisions"):
        probe.check_intervention(key, replacement, baseline, actual, 1)
    baseline[3] = key
    with pytest.raises(ValueError, match="repeated"):
        probe.check_intervention(key, replacement, baseline, actual, 1)


def test_pairs_report_timing_mismatches_and_do_not_mix_interventions():
    refs = [dict(response(80, 60), actor="servo_"+seed, case="gap", profile="combined", tick=20,
                 withdrawn_rad=.005, foot="right", withdrawn="assist", eligible=True) for seed in ("s1", "s2")]
    lead = [dict(refs[1], actor="lead_s2", tick=30), dict(refs[0], actor="lead_s1", before_load_mm=35.)]
    result = probe.paired(refs, lead)
    assert result["different_tick"] == result["matched_trigger"] == 1
    assert result["matched_delta"]["before_load_mm"]["median"] == pytest.approx(6.)
    assert result["delta"]["before_load_mm"]["median"] == pytest.approx(3.)
    with pytest.raises(ValueError, match="Mixed"):
        probe.paired([dict(refs[0], withdrawn="reach")], lead)
    with pytest.raises(ValueError, match="Unpaired"):
        probe.paired(refs, lead[:1])


def test_panel_includes_only_non_noise_holdout_gap_trials():
    rows = [dict(c, actor=actor) for actor in probe.study.ACTORS for c in probe.study.matrix()]
    panel = probe.panel(rows)
    assert len(panel) == 80
    assert all(r["split"] == "holdout" and not r.get("stress") and r["scene"] == "gap" for r in panel)
    with pytest.raises(ValueError, match="panel"):
        probe.panel(panel[1:]+[panel[-1]])
