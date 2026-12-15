"""Offline forecast ablation checks, independent of the native study."""

import json
from pathlib import Path

import numpy as np
import pytest

from tools import foresight_short as diag
from tools import foresight_fit as fit


def sample(n=100, onset=75):
    walls = np.zeros((n, 2), bool)
    walls[onset - 1, 0] = True
    ids, events = fit.labels(walls)
    return dict(
        y=ids,
        events=events,
        allow=np.ones(n, bool),
        scores=np.zeros((n, 2), np.float32),
        meta=dict(case="test", actor="subject", course="gap_test"),
    )


def test_auxiliary_ranges_censor_and_weight():
    s = sample()
    s["allow"][55:65] = False
    valid, w, brief, aux, mask = diag.future(s)
    assert (valid & (s["y"] > 0)).sum() == 3
    assert w[valid & (s["y"] > 0)].sum() == pytest.approx(1.0)
    assert np.array_equal(brief, s["y"] > 0)
    assert np.array_equal(np.flatnonzero(aux[:, 0, 0]), np.arange(68, 75))
    assert np.array_equal(np.flatnonzero(aux[:, 0, 1]), np.arange(43, 55))
    assert mask[93, 1, 0] and not mask[94, 1, 0]
    assert mask[68, 1, 1] and not mask[69, 1, 1]
    assert not mask[-1].any()
    s = sample(onset=100)
    valid, _, _, aux, mask = diag.future(s)
    # Last observed event is labelled, but unknown negatives are masked.
    assert valid[92, 0] and not valid[92, 1]
    assert mask[99, 0, 0] and aux[99, 0, 0] and not mask[99, 1, 0]


@pytest.mark.parametrize("reason", diag.REASONS)
def test_first_failure_reason(reason):
    s = sample(onset=7 if reason == "no_history" else 75)
    if reason == "permission":
        s["allow"][:] = False
    if reason == "margin":
        s["scores"][60:65] = 0.99
    if reason == "confirmation":
        s["scores"][60, 0] = 0.99
    if reason in ("detected", "cooldown"):
        s["scores"][60:65, 0] = 0.99
    if reason == "cooldown":
        s["scores"][40:42, 1] = 0.99
    summary, counts, cases = diag.breakdown([s], 0.96)
    assert cases[0]["reason"] == reason and counts[reason] == 1
    assert summary["short_detected"] == int(reason == "detected")


def test_screen_requires_all_conditions():
    ref = dict(short_detected=3, detected=12, false=11, nongap_alarms=0)
    for k, v in dict(short_detected=3, detected=11, false=12, nongap_alarms=1).items():
        assert not diag.passes({**ref, "short_detected": 4, k: v}, ref)
    assert diag.passes({**ref, "short_detected": 4}, ref)


def test_report_crosschecks_frozen_reference_and_ablation():
    data = json.loads(diag.REPORT.read_bytes())
    frozen = json.loads(fit.REPORT.read_bytes())
    assert data["source_sha256"] == diag.digest(Path(diag.__file__))
    assert data["fit_sha256"] == diag.digest(fit.REPORT)
    assert data["splits"] == frozen["splits"]
    assert not data["promote"]
    assert tuple(data["results"]) == diag.VARIANTS
    r = data["results"]["baseline"]
    assert r["weights_sha256"] == frozen["weights_sha256"]
    assert r["policies"]["f1"]["totals"] == frozen["totals"]
    assert r["policies"]["f1"]["short_reasons"]["holdout"]["score"] == 22
    for v in data["results"].values():
        curve = v["calibration"]
        for name, p in v["policies"].items():
            if name == "f1":
                expected = max(
                    curve,
                    key=lambda r: (
                        r["f1"],
                        r["short_detected"],
                        -r["false"],
                        r["threshold"],
                    ),
                )
            else:
                budget = 2 * frozen["totals"]["calibrate"]["false"]
                expected = max(
                    (r for r in curve if r["false"] <= budget),
                    key=lambda r: (
                        r["short_detected"],
                        r["f1"],
                        -r["false"],
                        r["threshold"],
                    ),
                )
            assert expected == dict(
                **p["totals"]["calibrate"], threshold=p["threshold"]
            )
            for group, courses in data["splits"].items():
                subset = [p["courses"][c] for c in courses]
                z = p["totals"][group]
                for k in (
                    "events",
                    "alarms",
                    "detected",
                    "short_detected",
                    "short_events",
                    "false",
                ):
                    assert sum(t[k] for t in subset) == z[k]
                assert sum(p["short_reasons"][group].values()) == z["short_events"]
                assert p["short_reasons"][group]["detected"] == z["short_detected"]
                if group != "train":
                    assert p["screen"][group] == diag.passes(z, frozen["totals"][group])
            assert p["eligible"] == all(p["screen"].values())
            assert len(p["holdout_events"]) == 23
            assert (
                len(
                    {
                        (e["case"], e["actor"], e["onset_ms"], e["foot"])
                        for e in p["holdout_events"]
                    }
                )
                == 23
            )
            for e in p["holdout_events"]:
                assert e["course"] in data["splits"]["holdout"]
                assert e["duration_ms"] <= 10
                assert (e["reason"] == "detected") == any(
                    16 <= lead <= 40 for lead in e["adjacent_leads_ms"]
                )
