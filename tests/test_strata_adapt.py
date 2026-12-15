"""Risk, grouping and smooth latching contract of the Strata authority model."""

import json
from pathlib import Path

import numpy as np
import pytest

from tools import strata_adapt as a


def row(course, gap, loss):
    return dict(
        course=course, x=[-4.0, gap, 0.15, 0.12, 0.6, 0.3, 0.7, 0.99], y=loss * 2
    )


def sample():
    return [
        row("one", 5.0, [1, 0, 0]),
        row("two", 90.0, [0, 1, 1]),
        row("three", 44.0, [0, 0, 0]),
        row("four", 30.0, [1, 1, 1]),
    ]


def test_route_replication_is_not_added_evidence():
    rows = sample()
    x, _, _ = a.kernel(rows)
    extra = rows + [rows[0]] * 11
    assert np.allclose(a.infer(rows, x, 0.8), a.infer(extra, x, 0.8), rtol=1e-14)
    assert a.choose(rows)[0] == a.choose(extra)[0]


def test_distant_features_revert_to_prior_with_high_uncertainty():
    rows = sample()
    guess = a.infer(rows, np.full((1, 8), 1.0e4), 0.8)[0]
    assert guess[1] == guess[2] == 1.0
    assert np.array_equal(guess[3:], np.full(6, 0.5))
    assert guess[0] == pytest.approx(1.0 / (1.0 + np.exp(-0.25)))


def test_disagreement_is_not_scalar_dose_supervision():
    x = np.array([row("a", 5.0, [1, 0, 0])["x"]])
    outcomes = [
        a.infer([row("a", 5.0, label)], x, 0.8)[0]
        for label in ([1, 0, 0], [0, 1, 0], [0, 0, 0], [0, 0, 1])
    ]
    win, lose, agreement, constrained_loss = outcomes
    assert win[0] > lose[0]
    assert agreement[2] < constrained_loss[2]
    # Changing Smooth alone cannot change either endpoint's estimated risk.
    assert np.array_equal(agreement[[3, 4, 6, 7]], constrained_loss[[3, 4, 6, 7]])


def test_no_switch_at_former_thresholds():
    rows = sample()
    centre = np.array([0.0, 60.0, 0.24, 0.20, 0.5, 0.35, 0.7, 0.95])
    shifts = np.eye(8) * 1.0e-8
    probes = np.vstack((centre + shifts, centre - shifts))
    scores = a.infer(rows, probes, 0.8)
    assert np.max(np.abs(scores[:8] - scores[8:])) < 1.0e-6


def test_outer_fold_does_not_use_its_own_labels():
    rows = sample()
    before, folds, _ = a.outside(rows)
    rows[0] = row("one", 5.0, [0, 1, 1])
    after, changed, _ = a.outside(rows)
    assert np.array_equal(before[0], after[0])
    assert folds["one"]["curve"] == changed["one"]["curve"]


def test_report_and_native_controller():
    report = json.loads(a.REPORT.read_bytes())
    assert report["matched"] == 57 and len(report["absent"]) == 9
    assert sum(r["rows"] for r in report["courses"].values()) == 57
    assert len(report["courses"]) == 9
    assert report["cpp"]["points"] == 4154 and report["cpp"]["peak_error"] < 1e-12
    a.check(Path(a.__file__), report["source_sha256"])
    a.check(a.RT, report["header_sha256"])
    assert all(0.0 < r["authority"] < 1.0 for r in report["rows"])
    assert any(
        r["case"] == "gap218_offset114_v81_primary"
        and r["seed"] == "s1"
        and r["y"][:3] == [1, 0, 0]
        for r in report["rows"]
    )
    assert any(
        r["case"] == "gap271_offset108_v80_stress"
        and r["seed"] == "s1"
        and r["y"][:3] == [0, 0, 1]
        for r in report["rows"]
    )
