"""Regression coverage for causal queries, intervention alignment and nested folds."""

from copy import deepcopy
import json
from pathlib import Path

import numpy as np
import pytest

from tools import accord_risk as r, accord_risk_external as external


def report():
    return json.loads(r.PATH.read_bytes())


def example():
    doc = report()
    row = next(a for a in doc["rows"] if a["plan"])
    return doc["model"], row["plan"]["x"]


def test_packet_receipt_at_current_tick_is_not_an_input():
    _, x = example()
    row = dict(zip(r.data.FEATURES, x[:-3], strict=True), tick="650")
    previous = [dict(tick=i, fresh="1", arrival_ms=8) for i in range(600, 650)]
    query = r.features(row, previous)
    assert query == x[:-3] + [8.0, 0.0, 0.0]
    assert query == r.features(
        dict(
            row, arrival_ms=22, fresh=0, out_k=800, packet=650, fall=True, case="other"
        ),
        previous,
    )
    for bad in (
        previous[1:],
        previous[1:] + [row],
        previous[:-1] + [dict(previous[-1], arrival_ms=-1)],
    ):
        with pytest.raises(ValueError):
            r.features(row, bad)


def test_no_visible_candidate_replayed_after_prefix_change():
    original = dict(prefix="A", plan=dict(tick=3, x=[0.1]))
    assert r.data.match({"contact": original, "fusion": original}) == original
    for bad in (
        dict(original, prefix="B"),
        dict(original, plan=None),
        dict(original, plan=dict(tick=4, x=[0.1])),
    ):
        with pytest.raises(ValueError):
            r.data.match({"contact": original, "fusion": bad})


def test_installed_steps_are_not_authority_violations():
    # The raw permission drops to zero on a held trajectory. This mandates a
    # downward step; an increase is optional and has no forced component.
    source = b"tick,packet,receiving,leg,in_h,in_k,in_a,out_h,out_k,out_a\n0,1,1,0,2,0,0,2,0,0\n1,2,1,0,0,0,0,0,0,0\n"
    t = r.data.telemetry(source, 2)
    assert t["above950"] == 2 and t["forced600"] == 1
    with pytest.raises(ValueError):
        r.data.telemetry(source.replace(b"0,1,1", b"0,2,1"), 2)


def test_duplicate_trajectory_group_preserves_estimates():
    doc = report()
    _, x = example()
    rows = doc["rows"]
    duplicated = rows + [deepcopy(v) for v in rows if v["course"] == rows[0]["course"]]
    before = r.batch(r.fit(rows), [x], h=0.5, ridge=0.5)[0]
    after = r.batch(r.fit(duplicated), [x], h=0.5, ridge=0.5)[0]
    assert np.allclose(before, after, rtol=1.0e-14)


def test_orthogonal_shrinkage_preserves_arm_mean_and_bounds():
    model, x = example()
    original = r.batch(model, [x], ridge=0.0)[0]
    for lam in (0.1, 2.0, 10000.0):
        pred, _ = r.batch(model, [x], ridge=lam)
        assert np.allclose(pred.mean(axis=1), original.mean(axis=1), atol=1.0e-14)
        assert np.all(pred >= 0.0) and np.all(pred <= 1.0)
        assert np.all(np.ptp(pred, axis=1) <= np.ptp(original, axis=1) + 1.0e-12)
    pooled = deepcopy(model)
    for i, v in enumerate(pooled["y"]):
        pooled["y"][i] = [v[0]] * 4
    answer = r.predict(pooled, x)
    assert answer["choice"] == answer["stable"] == "contact"


def test_future_held_route_outcomes_do_not_enter_tuning_or_predictions():
    doc = report()
    rows = doc["rows"]
    altered = deepcopy(rows)
    key = rows[0]["course"]
    for row in altered:
        if row["course"] == key:
            row["y"] = (1 - np.asarray(row["y"])).tolist()
    held, folds = r.crossfit(altered)
    assert folds[key]["h"] == doc["folds"][key]["h"]
    assert np.allclose(folds[key]["curve"], doc["folds"][key]["curve"])
    for a, b in zip(held, rows, strict=True):
        if a["course"] == key and a["plan"]:
            assert np.allclose(
                a["pred"]["prediction"]["model"], b["pred"]["prediction"]["model"]
            )
            assert (a["pred"]["choice"], a["pred"]["stable"]) == (
                b["pred"]["choice"],
                b["pred"]["stable"],
            )


def test_two_arm_action_space_and_invalid_inputs():
    model, x = example()
    all_four = r.predict(model, x)
    pair = r.predict(model, x, external.ARMS)
    assert set(pair["probabilities"]) == set(external.ARMS)
    for name in external.ARMS:
        assert all_four["probabilities"][name] == pair["probabilities"][name]
    assert {pair["choice"], pair["stable"], *pair["votes"]} <= set(external.ARMS)
    with pytest.raises(ValueError):
        r.predict(model, x[:-1] + [np.nan])
    for bad in (("contact", "contact"), ("csend", "clisten"), ("contact", "unknown")):
        with pytest.raises(ValueError):
            r.predict(model, x, bad)


def test_frozen_historical_model_and_counterfactuals():
    doc = report()
    r.check(Path(r.__file__), doc["source_sha256"])
    r.check(Path(r.data.__file__), doc["features_sha256"])
    assert r.load_model()["h"] == doc["model"]["h"]
    assert len(doc["folds"]) == 5 and len(doc["rows"]) == 50 and doc["matched"] == 46
    assert doc["contrasts"]["any_disagreement"]["fall"] == 5
    assert doc["contrasts"]["any_disagreement"]["fail"] == 7
    for key, control in doc["policies"].items():
        assert control["n"] == sum(control["counts"].values()) == 50
        assert control["passes"] == 50 - control["outcomes"]["fail"]
        assert (
            control["cost"]
            >= doc["policies"]["hindsight_lower_bound"]["cost"] - 1.0e-12
        )
    assert doc["policies"]["contact"]["outcomes"]["fall"] == 17
    assert doc["policies"]["fusion"]["passes"] == 25


def test_signed_actor_prefix_is_invariant_to_later_arms():
    cases = [dict(case="one"), dict(case="two")]
    rows = [dict(**c, actor=a) for a in external.ACTORS for c in cases]
    summary = dict(actors=external.ACTORS, episodes=rows)
    expected = external.prefix(summary, cases)
    extended = dict(
        actors=external.ACTORS + ["another"],
        episodes=rows + [dict(actor="another", case="one")],
    )
    assert external.digest(external.prefix(extended, cases)) == external.digest(
        expected
    )
    for other in (
        dict(summary, actors=external.ACTORS[::-1]),
        dict(summary, episodes=rows[:-1]),
    ):
        with pytest.raises(ValueError):
            external.prefix(other, cases)
