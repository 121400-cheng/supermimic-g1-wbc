"""Portable tests for split isolation, timed inputs and grouped 6×6 FIR estimation."""

import json
from pathlib import Path

import numpy as np
import pytest

from tools import coupled_fir as cf
from tools import coupled_replay


def fixture(seed=42):
    rng = np.random.default_rng(seed)
    t = np.arange(1800, dtype=np.int64) * 2_000_000
    t[906:] += 31_000_000
    u = rng.normal(size=(len(t), 6))
    prefix = rng.normal(size=((t < 1_000_000_000).sum(), 6))
    return t, u, prefix


def test_pose_and_wave_never_overlap():
    seen = set()
    for waveform in cf.WAVES:
        outer, inner = cf.plan(waveform)
        assert len(set(outer)) == 8 and set(inner) == set(outer)
        assert all(p != "c" and w != waveform for p, w in outer)
        for validation, train in inner.items():
            assert set(train) < set(outer)
            assert len(set(train)) == 3
            assert all(p != validation[0] and w != validation[1] for p, w in train)
        seen.add(("c", waveform))
    assert len(seen) == 5


def test_inputs_only_use_past_and_prefix_measurements():
    t, u, prefix = fixture()
    h = cf.inputs(t, u, prefix)
    assert h.now.shape == (1300, 126)
    # Off-axis query is an exact 317 ms lag even across a 31 ms sampling gap.
    qindex = 1100
    index = np.searchsorted(t, t[qindex] - (317 + 50) * 1_000_000, side="right") - 1
    lag = cf.causal_indices(t)
    pre = lag[t[lag[:, 0]] < 1e9]
    expected = u[index, 2] - u[pre[:, 5], 2].mean()
    assert h.late[qindex - 500, 2 * cf.L + 5] == pytest.approx(expected)
    changed = u.copy()
    changed[qindex:] += 700.0
    after = cf.inputs(t, changed, prefix)
    for k in ("now", "late"):
        a, b = getattr(h, k), getattr(after, k)
        np.testing.assert_array_equal(a[h.t < t[qindex]], b[h.t < t[qindex]])
    np.testing.assert_allclose(h.offset, prefix[100:].mean(0))
    with pytest.raises(ValueError, match="strictly"):
        cf.inputs(t, u, u)
    t[113] = t[112]
    with pytest.raises(ValueError, match="monotonic"):
        cf.inputs(t, u, prefix)


def test_delayed_prediction_leaves_own_axis_untouched():
    h = cf.inputs(*fixture())
    coeff = np.zeros((6, 6, 21))
    coeff[np.arange(6), np.arange(6), 0] = 1.0
    base = cf.predict(h, coeff)
    np.testing.assert_allclose(base, cf.predict(h, coeff, delayed=True), atol=1e-14)
    coeff[3, 4, 6] = -0.7
    changed = cf.predict(h, coeff, delayed=True)
    np.testing.assert_allclose(changed[:, 3], base[:, 3] - 0.7 * h.late[:, 4 * 21 + 6], atol=1e-14)
    np.testing.assert_allclose(
        cf.predict(h, coeff)[:, 3], base[:, 3] - 0.7 * h.now[:, 4 * 21 + 6], atol=1e-14
    )


@pytest.mark.parametrize("mode", cf.MODELS)
def test_gram_score_matches_direct_prediction(mode):
    h = cf.inputs(*fixture())
    q = np.random.default_rng(3).normal(size=h.offset.shape + (len(h.t),)).T
    m = cf.moments(h, q)
    target = 4
    b = cf.solve(m, target, mode, [(0.01, 100.0)])
    coeff = np.zeros((6, 6, 21))
    if mode == "self":
        coeff[target, target] = b[0]
    else:
        coeff[target] = b.reshape(6, 21)
    coeff[target, target, 0] += 1.0
    z = cf.predict(h, coeff, delayed=mode == "delayed_refit")
    mse = np.mean((q[:, target] - z[:, target]) ** 2)
    assert cf.loss(m, target, mode, b)[0] == pytest.approx(mse, abs=1.0e-12)


def test_recover_real_cross_driver_but_reject_wrong_phase():
    h = cf.inputs(*fixture())
    q = h.offset + h.now[:, :: cf.L]
    q[:, 4] += 0.4 * h.now[:, 12]  # independent source 0 -> target 4 at 120 ms
    m = cf.moments(h, q)
    full = cf.solve(m, 4, "full", [(0.0001, 1.0)])
    diagonal = cf.solve(m, 4, "self", [(0.0001, 1.0)])
    assert full[0, 12] == pytest.approx(0.4, abs=0.001)
    assert cf.loss(m, 4, "full", full)[0] < 1.0e-6
    assert cf.loss(m, 4, "self", diagonal)[0] > 0.05
    assert cf.loss(m, 4, "delayed_refit", full)[0] > 0.1


def test_detect_unidentifiable_commands():
    x = np.random.default_rng(7).normal(size=(500, 2))
    result = cf.structure(np.tile(x, (1, 3)))
    assert result["rank"] == 2
    assert result["max_abs_corr"] == pytest.approx(1.0)
    assert max(result["unique_fraction"]) < 1.0e-20
    with pytest.raises(ValueError, match="Static"):
        cf.structure(np.ones((400, 6)))


def test_independent_lag_replay_all_branches():
    t, u, prefix = fixture()
    rng = np.random.default_rng(7)
    taps = {key: rng.normal(size=(6, 6, 21)) for key in (*cf.MODELS, "gated")}
    reference = coupled_replay.direct(t, u, prefix, taps)
    prediction = cf.all_predictions(cf.inputs(t, u, prefix), taps)
    for key in cf.SCORES:
        np.testing.assert_allclose(prediction[key], reference[key], rtol=1.0e-11, atol=1.0e-12)
    with pytest.raises(ValueError, match="strictly"):
        coupled_replay.direct(t, u, u, taps)


def test_wave_deletion_uses_squared_errors_before_pooling():
    data = {"easy": [4.0, 1.0], "difficult": [5.0, 8.0], "zero": [1.0, 9.0]}
    result = coupled_replay.delete_one(data)
    assert result["zero"] == pytest.approx(0.0)
    assert result["easy"] == pytest.approx(np.sqrt(17.0 / 6.0) - 1)


def test_archived_scores_are_consistent():
    import csv

    root = Path(__file__).resolve().parents[1] / "review/g1-coupled"
    report = json.loads((root / "summary.json").read_bytes())
    design = json.loads((root / "design.json").read_bytes())
    with (root / "scores.csv").open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == len({(row["wave"], row["joint"]) for row in rows}) == 30
    assert len({r["sha256"] for r in design["trials"].values()}) == 15
    assert sum(int(row["n"]) for row in rows) == report["pooled"]["n_values"]
    for k in cf.SCORES:
        pooled = np.sqrt(
            np.average([float(row[k]) ** 2 for row in rows], weights=[int(r["n"]) for r in rows])
        )
        assert pooled == pytest.approx(report["pooled"]["rmse"][k], abs=1e-12)
    for name, fold in design["folds"].items():
        assert all(w != name and p != "c" for p, w in fold["train"])
