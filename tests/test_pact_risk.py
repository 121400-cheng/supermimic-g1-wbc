"""Pact historical fitting, censoring, and online candidate ranking checks."""

from copy import deepcopy
import json
from pathlib import Path

import numpy as np
import pytest

from tools import pact_risk as p


def sample():
    def action(k):
        return dict(
            x=[
                -6.0,
                k * 11.0,
                0.18,
                0.21,
                0.7,
                0.3,
                0.58,
                0.98,
                -12.0,
                0.02,
                -0.01,
                -0.01,
                62.0,
                65.0,
            ],
            y=[int(k < 3), int(k < 5), int(k < 2)],
        )

    return [
        dict(course=str(i), base=action(i), choice=action(i + 1), collision_known=i > 0)
        for i in range(5)
    ]


def test_prefix_rejects_wrong_leg_and_state():
    a, b = sample()[0]["base"], sample()[0]["choice"]
    for row in (a, b):
        row.update(
            variant=0,
            feasible=2,
            initialZ=-12.0,
            ref_rise=65.0,
            prefix="hash",
            tick=56,
            foot=1,
            eta=92.0,
        )
    b["x"][1:8] = a["x"][1:8]
    b["x"][8] = -11.9
    assert p.match(a, b) is None
    for change in (
        dict(prefix="new"),
        dict(foot=0),
        dict(tick=57),
        dict(eta=93.0),
        dict(ref_rise=66.0),
    ):
        with pytest.raises(ValueError):
            p.match(a, dict(b, **change))
    assert p.match(dict(a, variant=4), b) == "phase_changed"
    assert p.match(a, dict(b, feasible=0)) == "missing_search"


def test_truncated_contact_does_not_train_the_collision_head():
    rows = sample()
    query = p.queries(rows)

    def score():
        return p.estimate(p.table(rows), query, 0.5)

    original = score()
    rows[0]["base"]["y"][2] ^= 1
    assert np.array_equal(score(), original)
    rows[0]["base"]["y"][0] ^= 1
    assert np.array_equal(score()[:, 1:], original[:, 1:])
    assert original[0, 0] != score()[0, 0]


def test_duplicate_course_keeps_single_route_weight():
    rows = sample()
    repeated = rows + [deepcopy(rows[2])] * 10
    for frame in (rows, repeated):
        weights = p.table(frame)
        assert weights[:, 14].sum() == pytest.approx(5.0)
        assert weights[:, 15].sum() == pytest.approx(4.0)
    query = p.queries(rows)
    assert np.allclose(
        p.estimate(p.table(rows), query, 0.7),
        p.estimate(p.table(repeated), query, 0.7),
        atol=1.0e-14,
    )


def test_route_holdout_is_unchanged_after_held_labels_change():
    a = sample()
    b = deepcopy(a)
    b[1]["base"]["y"] = [1 - j for j in b[1]["base"]["y"]]
    b[1]["choice"]["y"] = [1 - j for j in b[1]["choice"]["y"]]
    fa = p.outside(a)
    fb = p.outside(b)
    assert np.array_equal(fa["1"]["curve"], fb["1"]["curve"])
    assert a[1]["oof"] == b[1]["oof"]


def test_nonnegative_penalty_and_far_prior():
    a = np.array([0.3, 0.4, 0.7, 0.2])
    assert p.penalty(a, a) == p.penalty(a * 0.9, a) == 0.0
    assert p.penalty(np.ones(4), np.zeros(4)) == pytest.approx(1.0)
    assert p.penalty(a + np.eye(4), a) == pytest.approx(p.PENALTY)
    score = p.estimate(p.table(sample()), np.full((1, 14), 1000.0), 0.5)[0]
    assert np.array_equal(score, [0.5, 0.5, 0.5, 1.0])


def test_model_report_matches_headers_and_exposes_weak_contrasts():
    doc = json.loads(p.REPORT.read_bytes())
    p.check(Path(p.__file__), doc["source_sha256"])
    p.check(p.HEADER, doc["header_sha256"])
    assert doc["summary_sha256"] == p.SUMMARY
    assert len(doc["folds"]) == 11
    assert sum(v["pairs"] for v in doc["folds"].values()) == doc["matched"] == 70
    assert len(doc["dropped"]) == 6 and doc["scores"]["collision"]["pairs"] == 67
    assert doc["scores"]["collision"]["contrasts"] == 0
    assert doc["landing_base"]["whole_trace_equal"] == 68
    assert doc["cpp"]["peak_error"] < 1.0e-12
    assert p.header(doc["pairs"], doc["h"]) == p.HEADER.read_bytes()
