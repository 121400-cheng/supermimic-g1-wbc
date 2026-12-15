"""Reach early-onset labels, authorization, event accounting and frozen native checks."""

import json
from pathlib import Path

import numpy as np
import pytest

from tools import reach_early as r


def test_label_horizons_terminal_and_previous_onset():
    ids, y, observed = r.onset(145, [(80, 0, 2), (145, 0, 10)])
    assert ids[0, 0] == 1 and y[0, 0] == 4
    for lead, expected in (
        (100, 1),
        (114, 1),
        (116, 2),
        (130, 2),
        (132, 3),
        (146, 3),
        (148, 4),
        (160, 4),
    ):
        assert y[80 - lead // 2, 0] == expected
    assert ids[31, 0] == ids[79, 0] == ids[80, 0] == 0
    assert ids[81, 0] == ids[95, 0] == 2 and ids[96, 0] == 0
    assert not y[:, 1].any()
    assert observed[:66, 1].all() and not observed[66:, 1].any()
    assert observed[:, 0].all()
    with pytest.raises(ValueError, match="sequence"):
        r.onset(80, [(80, 1, 2), (79, 1, 4)])


def trial(events=(), n=240):
    ids, y, visible = r.onset(n, events)
    arc_ids, _, _ = r.arc.onset(n, events)
    return dict(
        ids=ids,
        target=y,
        visible=visible,
        events=events,
        arc_ids=arc_ids,
        allow=np.ones(n, bool),
        scores=np.zeros((n, 2), np.float32),
        eta=np.full((n, 2), 130.0, np.float32),
        arc_hit=np.full(n, -1),
        meta=dict(course="gap_example"),
    )


def test_confirmation_gaps_margin_and_exact_cooldown():
    s = trial()
    s["scores"][:2] = [[0.97, 0], [0, 0.97]]
    s["scores"][2:4] = [0.95, 0.90]
    s["scores"][4::, 0] = 0.95
    s["allow"][5] = False
    hit, eta = r.signals(s, 0.89)
    assert np.array_equal(np.flatnonzero(hit >= 0), np.arange(7, 240, 50))
    assert np.all(eta[hit < 0] == 0) and np.all(eta[hit >= 0] == 130)
    bad = trial([(70, 0, 2)])
    dup = np.full(240, -1)
    dup[[0, 1]] = 0
    with pytest.raises(ValueError, match="credit"):
        r.credit(bad, dup, bad["eta"][:, 0])


def test_same_event_comparison_and_false_alarm_categories():
    s = trial([(90, 0, 8), (215, 1, 10)])
    s["scores"][19:21, 0] = 1.0
    s["scores"][79:81, 1] = 1.0
    s["scores"][139:141, 1] = 1.0
    s["scores"][209:211, 1] = 1.0
    s["arc_hit"][47] = 0
    m = r.summarize([s], 0.89)
    assert m["detected"] == 2 and m["false"] == 2 and m["short_detected"] == 2
    assert m["precision"] == 0.5 and m["recall"] == 1.0
    c = m["comparison"]
    assert c["matched_by_both"] == 1 and c["early_only"] == 1
    assert c["paired_lead_gain_ms"] == [54.0] * 3
    assert c["first"]["valid_preemptions"] == 1
    assert c["early_false"]["lead_2_98"] == c["early_false"]["lead_over_220"] == 1
    s["arc_hit"][47] = -1
    s["arc_hit"][20] = 0
    assert r.comparison([s], 0.89)["first"]["tie"] == 1


def test_censored_misses_preserved_for_precision():
    empty = trial()
    empty["meta"]["course"] = "stair"
    empty["scores"][236:238, 0] = 1.0
    m = r.summarize([empty], 0.89)
    assert m["nongap_alarms"] == m["censored_alarms"] == 1
    assert m["precision"] == 0 and m["recall"] is None
    assert m["comparison"]["early_false"]["censored"] == 1


def test_prefix_features_and_causal_gate():
    rng = np.random.default_rng(502)
    x = rng.uniform(-0.2, 0.2, (200, 116)).astype(np.float32)
    x[:, [109, 110, 111, 112, 115, 41, 42]] = [1.0, 1.0, 8, 1, 20, -1.0, 0.8]
    x[10, [109, 110]] = [0.2, 0.35]
    ref = r.arc.features(x[:118])
    assert np.array_equal(ref, r.arc.features(x)[:118])
    allow = r.arc.permission(x, 8)
    assert not allow[:10].any() and allow[10:130].all() and not allow[130:].any()
    x[17, 115] = 52
    assert not r.arc.permission(x, 8)[17]


def test_fixed_split_rank_and_native_agreement():
    report = json.loads(r.REPORT.read_bytes())
    for path, name in (
        (Path(r.__file__), "source_sha256"),
        (r.RT / "early.hpp", "header_sha256"),
        (r.WEIGHTS, "weights_sha256"),
    ):
        assert r.digest(path) == report[name]
    assert report["splits"]["calibrate"] == ["gap217_offset-117"]
    rows = report["calibration_curve"]
    winner = max(
        (v for v in rows if v["detected"] >= r.MIN_MATCHES),
        key=lambda v: (v["f05"], -v["false"], v["threshold"]),
    )
    assert winner["threshold"] == report["threshold"]
    assert winner["detected"] == report["totals"]["calibrate"]["detected"]
    proof = report["cpp"]
    assert proof["ticks"] == 693887 and proof["episodes"] == 246
    assert all(
        proof[k]
        for k in (
            "reset_exact",
            "alarm_exact",
            "permission_exact",
            "disabled_silent",
            "arc_counts_exact",
        )
    )
    assert proof["max_score_error"] <= 1.0e-6 and proof["max_eta_error_ms"] <= 1.0e-5
    hold = report["totals"]["holdout"]
    by_route = report["holdout_courses"].values()
    for key in ("false", "detected", "alarms", "events", "episodes", "first_matched"):
        assert sum(v[key] for v in by_route) == hold[key]
    assert sum(hold["by_lead_ms"].values()) == hold["detected"]
    assert hold["events"] == 192
