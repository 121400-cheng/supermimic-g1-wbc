from __future__ import annotations

import numpy as np
import pytest

from tools import span_edge as s


def trial(n=180):
    z = np.zeros((n + 1, 37))
    z[:, 4] = 1.0
    d = {k: np.zeros(n) for k in s.DIAG}
    for k in ("adaptive", "trigger", "leg"):
        d[k][:] = -1
    for k in ("enabled", "near", "epoch"):
        d[k][:] = 1
    p = {k: np.zeros(n) for k in s.PLANT}
    return dict(
        poses=z,
        d=d,
        p=p,
        wall=(np.zeros(n, bool), np.zeros(n, bool)),
        good=np.arange(n),
        sent=np.arange(n),
    )


def start(a, t, side=1, span=2, skip=0):
    d = a["d"]
    d["adaptive"][t] = d["trigger"][t] = side
    d["skip"][t] = skip
    if skip:
        d["locked"][t] = skip == 5
        return
    d["leg"][t : t + span] = side
    d["stage"][t : t + span] = 1
    d["elapsed"][t : t + span] = np.arange(span) * 2
    d["bias"][t + 1 : t + span] = 0.0005


def test_post_window_includes_last_integration_only_once():
    a = trial()
    a["poses"][2:, 4] = -1
    a["poses"][151, 4:6] = [-np.sqrt(0.5), np.sqrt(0.5)]
    a["poses"][151, 1:3] = [0.1, -0.07]
    a["p"]["pelvis_tilt_deg"][[0, 1, 150, 151]] = [50, 7, 10, 60]
    a["p"]["saturated"][[0, 1, 150, 151]] = [1, 3, 2, 1]
    a["wall"][0][[0, 1, 150, 151]] = True
    a["wall"][1][150] = True
    r = s.gait(a, 1)
    assert r["pelvis_excursion_deg"] == pytest.approx(90)
    assert r["pelvis_peak_deg"] == 10
    assert r["forward_mm"] == 100 and r["lateral_excursion_mm"] == 70
    assert r["wall_ms"] == r["saturation_ms"] == 4
    assert r["saturated_joint_ticks"] == 5
    c = s.gait(a, 31)
    assert c == dict(start_ms=62, observed_ms=298, complete=False)
    summary = s.gait_pairs([(r, c), (r, r)])
    assert summary["paired"] == summary["censored"] == 1
    assert summary["wall_ms"]["total"] == [4, 4]
    a["poses"][151, 4:6] = 0
    with pytest.raises(ValueError, match="Nonunit"):
        s.gait(a, 1)


def test_overlap_rejection_and_late_receipt():
    a = trial()
    start(a, 4, skip=3)
    start(a, 6)
    start(a, 8)
    a["sent"][7:13] = [6, 6, 6, 7, 8, 9]
    a["d"]["ff"][9] = 1.0
    assert s.control(a, 4, 1)["first_rx_ms"] is None
    assert s.control(a, 6, 1)["first_rx_ms"] == 20
    assert s.control(a, 6, 1)["first_ff_ms"] is None
    a["sent"][10] = 8
    assert s.control(a, 6, 1)["first_rx_ms"] is None


def test_lock_requires_matched_history_and_a_previous_plan():
    trials = {k: trial(300) for k in ("free", "lock")}
    t = 123
    for a in trials.values():
        start(a, 10, 0)
    start(trials["free"], t)
    start(trials["lock"], t, skip=5)
    trials["free"]["poses"][t + 1, 2] = 0.3
    r = s.first_block(trials)
    assert r["pulse_ms"] == 246 and r["previous_start_ms"] == 20
    assert r["free_control"]["first_rx_ms"] == 248
    assert r["free"]["lateral_excursion_mm"] == 300
    trials["lock"]["d"]["epoch"][t] = 2
    with pytest.raises(ValueError, match="Different lock cues"):
        s.first_block(trials)
    trials["lock"]["d"]["epoch"][t] = 1
    trials["free"]["poses"][t, 2] = 0.01
    with pytest.raises(ValueError, match="divergence"):
        s.first_block(trials)
    trials["lock"]["d"]["skip"][t] = 0
    with pytest.raises(ValueError, match="divergence"):
        s.first_block(trials)


def test_section_comparison_only_at_an_unambiguous_reference():
    z = trial(10)["poses"]
    ambiguous = dict(single_face=False)
    assert s.section(None, None, None, z, 12, None)["status"] == "early_end"
    assert s.section(None, None, None, z, 11, None)["status"] == "missing_face"
    assert s.section(None, None, None, z, 8, ambiguous)["status"] == "ambiguous_face"
    x = np.array([[-0.1, 0, 0], [0.1, 0, 0]])
    for v, expected in ((-0.2, "past"), (0.2, "before"), (0.0, "between")):
        assert s.plane_location(x, x, 0.01, v) == expected
    for sign, expected in ((1, True), (-1, False)):
        f = dict(single_face=True, deepest=dict(deck=1, sign=1))
        g = dict(single_face=True, deepest=dict(deck=1, sign=sign))
        assert s.same_edge(f, g) is expected
    assert s.same_edge(f, ambiguous) is None


def event(offset, n=120, hold=1):
    w = np.zeros(n, bool)
    if offset is not None:
        w[59 + offset : 59 + offset + hold] = True
    return s.window(w, s.toe.contact_events(w), 30, 60)


def test_onset_delay_and_continuation_are_disjoint():
    assert event(5)["nearby"] and event(-5)["nearby"]
    assert event(6)["delayed"] and not event(6)["touch"]
    assert event(-6)["advanced"]
    assert event(60)["delayed"] and not event(60)["clear_since_alert_120ms"]
    assert event(61, 121)["clear_since_alert_120ms"]
    assert event(-10, hold=11)["avoided"] and not event(-10, hold=11)["contact_free"]
    assert not event(-31, hold=5)["clear_since_alert_120ms"]
    assert not event(None, 119)["clear_since_alert_120ms"]
    assert not event(None, 64)["avoided"]
    assert s.toe.nearest_event([(40, 41), (62, 64)], 30) is None


def test_pair_uses_both_complete_windows_and_intersections():
    def arm(offset, h, n=120):
        return dict(
            section=dict(status="intersect" if h is not None else "before", edge_mm=h),
            window=event(offset, n),
            passed=False,
            gait=dict(complete=False),
        )

    rows = [
        dict(onset_ms=120, arms=dict(a=arm(0, -2), b=arm(None, 0.15))),
        dict(onset_ms=120, arms=dict(a=arm(0, -2), b=arm(None, None, 64))),
        dict(onset_ms=None),
    ]
    r = s.pair(rows, "a", "b")
    assert r["median_delta_edge_mm"] == pytest.approx(2.15)
    assert r["paired_edge_count"] == r["censored"] == r["missing"] == 1
    assert r["avoided_gain"] == r["clear_120_gain"] == r["contact_free_gain"] == 1


def test_span_edge_report():
    report = s.ev.read(s.REPORT)
    assert report["verified_files"] == 1080
    rows = report["rows"]
    assert len({(r["case"], r["seed"]) for r in rows}) == len(rows) == 60
    stats = s.aggregate(rows)
    assert report["stats"] == stats
    sensitivity = stats["sensitivity"]
    assert sum(v["n"] for v in sensitivity["by_region"].values()) == stats["matched"]
    assert len(sensitivity["by_course"]) == 5
    for k, v in sensitivity["by_course"].items():
        w = sensitivity["without_course"][k]
        assert v["n"] == 12 and w["n"] == 48
        assert v["matched"] + w["matched"] == stats["matched"]
    for v in stats["arms"].values():
        assert v["paired_time_sections"]["nonintersect"] == sum(
            v["section_status"][j] for j in ("before", "past", "between")
        )
    assert (
        stats["repeat"]["first_lock"]
        >= stats["repeat"]["free_accepted"]
        >= stats["repeat"]["free_received"]
    )
    assert stats["arms"]["relay"]["matched"] == stats["matched"]
    assert stats["arms"]["relay"]["avoided"] == 0
    for r in rows:
        assert all(r["arms"][k]["prefix_equal"] for k in s.ev.ARMS)
