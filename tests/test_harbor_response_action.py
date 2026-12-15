"""Retain failed predictions and guard against geometry and time leakage."""

import copy

import numpy as np
import pytest

from tools.harbor_handoff.protocol import raw
from tools.harbor_response import action as a
from tools.harbor_timing.plan import csv_bytes


@pytest.fixture(scope="module")
def data():
    return a.load()


def test_regenerate_all_folds():
    model, rows, errors, risk = a.report()
    assert not model["deployment"] and model == raw(a.OUT / "model.json")
    assert len(rows) == 150 and len(errors) == 25 and len(risk) == 6
    for n, t in zip(
        ("predictions", "errors", "counterexamples"), (rows, errors, risk), strict=True
    ):
        assert csv_bytes(t) == (a.OUT / (n + ".csv")).read_bytes()
    assert (
        errors[-1]["model_mae"]
        > errors[-1]["action_only_mae"]
        > errors[-1]["no_action_mae"]
    )
    assert errors[-1]["max_abs_error"] == 56
    assert sum(r["consistent_wall_reduction"] for r in risk) == 0
    assert risk[0]["fall"] and risk[0]["observed"] == 48
    assert not risk[1]["motion_changed"] and risk[1]["observed"] == 0
    assert risk[2]["clean"] and risk[2]["observed"] == -3 and risk[2]["model"] > 0


@pytest.mark.parametrize("held", a.GROUPS)
def test_action_inference_from_saved_fold(held):
    model = raw(a.OUT / "model.json")["folds"][held]
    assert set(model["train"]) == set(a.GROUPS) - {held}
    assert model["sample_ms"] + 8 == model["grant_ms"]
    x = model["delayed_x"]
    assert not a.predict(model["weight"], x, "noop").any()
    with pytest.raises(ValueError, match="Unobserved action"):
        a.predict(model["weight"], x, "quarter")
    with pytest.raises(ValueError, match="invalid state"):
        a.predict(model["weight"], [np.nan] * len(x), "half")
    import csv

    with (a.OUT / "predictions.csv").open(encoding="ascii") as f:
        rows = list(csv.DictReader(f))
    for arm in a.LABELS:
        expected = [
            float(r["model"]) for r in rows if r["arm"] == arm and r["holdout"] == held
        ]
        assert np.allclose(
            a.predict(model["weight"], x, arm), expected, atol=1e-7, rtol=0
        )


@pytest.mark.parametrize("held", a.GROUPS)
def test_held_labels_do_not_affect_predictions(data, held):
    changed = copy.deepcopy(data)
    changed[held]["labels"] += 900.0
    changed[held]["outcomes"] = {}
    old, ra = a.evaluate(data)
    new, rb = a.evaluate(changed)
    assert old[held] == new[held]
    for before, after in zip(ra, rb, strict=True):
        if before["holdout"] == held:
            assert after["observed"] != before["observed"]
            assert {**after, "observed": before["observed"]} == before
    with pytest.raises(ValueError, match="Geometry leakage"):
        a.fit(data, [held], held)
    with pytest.raises(ValueError, match="Geometry leakage"):
        a.fit(data, old[held]["train"] * 2, held)


def test_no_future_pose_or_absolute_edge_feature():
    z = np.zeros((30, 20))
    z[6, 10] = 300
    x = a.features(z, 10)
    z[7:] = np.nan
    z[6, [10, 14]] += 500
    z[6, [13, 17]] = np.nan
    assert np.array_equal(a.features(z, 10), x)
    with pytest.raises(ValueError, match="Missing delayed sample"):
        a.features(z, 3)
    z[6, 3] = np.nan
    with pytest.raises(ValueError, match="Bad state"):
        a.features(z, 10)


def test_right_censor_and_contact_boundary():
    z = np.zeros((1001, 20))
    meta = dict(score=dict(ticks=1700), walls=[1100, 1699, 1700])
    assert a.targets(z, 0, 100, meta)[-1] == 2
    with pytest.raises(ValueError, match="Truncated"):
        a.targets(z[:-1], 0, 100, meta)
    with pytest.raises(ValueError, match="Truncated"):
        a.targets(z, 0, 100, {**meta, "score": {"ticks": 1699}})
    with pytest.raises(ValueError, match="Post-contact"):
        a.targets(z, 0, 100, {**meta, "walls": [1099]})


def test_require_six_distinct_pairs_per_target(data):
    _, rows = a.evaluate(data)
    rows[-1] = rows[len(a.TARGETS) - 1]
    with pytest.raises(ValueError, match="Fold coverage"):
        a.summarize(rows, data)
