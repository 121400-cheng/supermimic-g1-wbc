"""Causality and experiment isolation checks for the Cadence verifier."""

from itertools import combinations
import json
import os
from pathlib import Path
import shutil
import sys

import numpy as np
import pytest

from tools import cadence_fit as fit


def test_causal_feature_history():
    rng = np.random.default_rng(17)
    scores = rng.random((161, 2), dtype=np.float32)
    first = fit.features(scores)
    assert first.shape == (161, 2, 17)
    assert np.array_equal(first[:, ::-1], fit.features(scores[:, ::-1]))
    assert np.array_equal(first[:72], fit.features(scores[:72]))
    assert np.array_equal(first[100], fit.features(scores[50:101])[-1])
    assert np.array_equal(first[0, :, 4:], np.zeros((2, 13)))
    scores[69, 0] = np.nan
    with pytest.raises(ValueError, match="Invalid observer"):
        fit.features(scores)


def test_contact_alignment_censor_and_short_event():
    wall = np.zeros((64, 2), bool)
    wall[[0, 20, 41, 45], 0] = True
    wall[[3, 63], 1] = True
    event, duration = fit.align(wall)
    assert not event[0].any()
    assert event[1, 0] == event[21, 0] != event[42, 0]
    assert event[42, 0] == event[46, 0]
    assert not event[41, 0] and not event[3, 1] and event[4, 1]
    assert duration.tolist() == [0, 42, 10, 2, 2]
    idx = np.zeros_like(wall)
    idx[[1, 2, 21, 42], 0] = 1
    idx[4, 1] = 1
    s = dict(
        idx=idx,
        event=event,
        durations=duration,
        prediction=np.array([0.5, 0.25, 0.95, 0.6, 0.3], np.float32),
    )
    m = fit.metrics([s], 0.5)
    assert (m["true"], m["false"], m["detected"], m["events"]) == (3, 0, 2, 4)
    assert m["short_detected"] == 1
    raw = fit.metrics([s], 0)
    assert raw["detected"] == 3 and raw["short_events"] == 3


def test_train_calibration_holdout_isolation():
    raw = np.random.default_rng(303).random((150, 2), dtype=np.float32)
    source = dict(
        x=fit.features(raw)[:, 0],
        y=(raw[:, 0] > 0.4).astype(float),
        split="train",
        meta=dict(passed=False),
    )
    beta, meta = fit.train([source])
    # A holdout record deliberately contains no train or calibration fields.
    b, m = fit.train([source, dict(split="holdout"), dict(split="calibrate")])
    np.testing.assert_array_equal(beta, b)
    assert meta == m
    c = dict(
        split="calibrate",
        idx=np.ones((3, 2), bool),
        event=np.array([[1, 0], [1, 0], [2, 0]]),
        durations=np.array([0, 4, 2]),
        prediction=np.array([0.8, 0.1, 0.7, 0.4, 0.5, 0.1], np.float32),
    )
    t, curve = fit.select([c, dict(split="train"), dict(split="holdout")])
    assert t == 0.45 and curve[0]["false"] == 3
    assert fit.select([c]) == (t, curve)


def test_recompute_frozen_report():
    report = json.loads(fit.REPORT.read_bytes())
    assert fit.digest(Path(fit.__file__)) == report["source_sha256"]
    assert fit.digest(fit.RT / "calibrated_weights.hpp") == report["weights_sha256"]
    assert fit.digest(fit.RT / "calibrated.hpp") == report["header_sha256"]
    assert fit.digest(Path("tools/pivot_rt/fast.hpp")) == report["observer_sha256"]
    assert report["summary_sha256"] == fit.SOURCE
    assert all(
        not set(a).intersection(b)
        for a, b in combinations(report["splits"].values(), 2)
    )
    assert report["cpp"]["threshold_exact"] and report["cpp"]["reset_exact"]
    assert report["cpp"]["ticks"] == sum(r["ticks"] for r in report["episodes"])
    assert len({(x["actor"], x["case"]) for x in report["episodes"]}) == 250
    curve = report["calibration_curve"]
    feasible = [
        r
        for r in curve
        if r["detected"] >= curve[0]["detected"] * 0.9
        and r["short_detected"] >= curve[0]["short_detected"] * 0.8
    ]
    assert (
        report["threshold"]
        == min(
            feasible,
            key=lambda r: (r["false"], -r["detected"], -r["true"], r["threshold"]),
        )["threshold"]
    )
    for split, courses in fit.SPLITS.items():
        parts = [r for r in report["episodes"] if r["split"] == split]
        assert set(x["course"] for x in parts) == set(courses)
        for kind in ("raw", "calibrated"):
            totals = report["totals"][split][kind]
            for field in (
                "episodes",
                "true",
                "false",
                "events",
                "detected",
                "short_events",
                "short_detected",
            ):
                assert sum(x[kind][field] for x in parts) == totals[field]
            assert totals["precision"] == totals["true"] / totals["candidates"]
            assert totals["recall"] == totals["detected"] / totals["events"]


@pytest.mark.skipif(
    not (
        (sys.platform == "linux" and shutil.which("g++"))
        or os.getenv("CADENCE_TEST_WSL") == "1"
    ),
    reason="Linux g++ or CADENCE_TEST_WSL=1",
)
def test_native_replay():
    scores = np.random.default_rng(33).random((168, 2), dtype=np.float32)
    scores[[2, 21], 0] = [0, 1]
    cpp = fit.native([scores, scores[:, ::-1], scores], wsl=sys.platform == "win32")
    np.testing.assert_array_equal(cpp[0], cpp[-1])
    np.testing.assert_array_equal(cpp[0][:, [1, 0, 3, 2]], cpp[1])
    body = (
        (fit.RT / "calibrated_weights.hpp")
        .read_text()
        .split("weights[17] = {", 1)[1]
        .split("}", 1)[0]
    )
    expected = fit.sigmoid(fit.features(scores) @ np.fromstring(body, sep=",")).astype(
        np.float32
    )
    np.testing.assert_allclose(cpp[0][:, :2], expected, rtol=0, atol=1.0e-6)
    t = json.loads(fit.REPORT.read_bytes())["threshold"]
    np.testing.assert_array_equal(cpp[0][:, 2:], expected >= np.float32(t))
