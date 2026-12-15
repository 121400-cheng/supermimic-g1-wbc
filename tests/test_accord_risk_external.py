"""Independent frozen pair validation and counterfactual interpretation of Accord."""

import json
from pathlib import Path

import numpy as np
import pytest

from tools import accord_risk as fit, accord_risk_external as ext


def evidence():
    return json.loads(ext.REPORT.read_bytes())


def test_actor_and_feature_signatures():
    doc = evidence()
    fit.check(Path(ext.__file__), doc["source_sha256"])
    fit.check(fit.PATH, doc["risk_sha256"])
    assert set(doc["actor_sha256"]) == set(ext.ACTORS)
    assert len(doc["prefix_sha256"]) == 64
    train = json.loads(fit.PATH.read_bytes())
    assert doc["training_summary_sha256"] == train["summary_sha256"]
    assert not (
        {r["course"] for r in train["rows"]} & {r["course"] for r in doc["rows"]}
    )
    assert len({(r["case"], r["seed"]) for r in doc["rows"]}) == 50
    assert doc["matched"] == 46 and doc["no_plan_falls"] == 4


def test_recompute_queries_without_outcome_or_arm_labels():
    model = fit.load_model()
    doc = evidence()
    for row in doc["rows"]:
        if row["plan"] is None:
            assert not row["pred"] and row["y"][0] == row["y"][1]
            continue
        pred = fit.predict(model, row["plan"]["x"], ext.ARMS)
        assert pred["choice"] == row["pred"]["choice"]
        assert pred["stable"] == row["pred"]["stable"]
        for k in fit.BASELINES:
            assert np.allclose(
                pred["prediction"][k],
                row["pred"]["prediction"][k],
                atol=1.0e-12,
                rtol=0,
            )


def test_any_jump_and_number_of_jumps_remain_distinct():
    doc = evidence()
    counts = np.array([r["counts"] for r in doc["rows"]])
    y = np.array([r["y"] for r in doc["rows"]])
    assert np.array_equal(counts[:, :, :2] > 0, y[:, :, 2:])
    assert np.array_equal(y[:, 0, 2:], y[:, 1, 2:])
    assert counts.sum(0).tolist() == [[122, 187, 525], [87, 236, 502]]
    assert doc["contrasts"]["any_disagreement"] == dict(
        fall=4, fail=6, jump950=0, forced600=0
    )
    score = doc["policies"]
    for name in ("model", "stable"):
        assert score[name]["counts"] == {"contact": 50}
        assert score[name]["cost"] == pytest.approx(score["contact"]["cost"])
    assert score["hindsight_lower_bound"]["cost"] < score["model"]["cost"]
