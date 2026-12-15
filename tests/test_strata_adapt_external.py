"""External first-plan matching, train/test separation and risk forecast checks."""

from copy import deepcopy
from pathlib import Path
import json

import numpy as np
import pytest

from tools import strata_adapt_external as e


def test_prefix_includes_physics_and_uses_pre_action_state():
    x = list(range(8))
    s = dict(tick=15, foot=1, prefix="digest", eta=56, x=x)
    base = dict(s, x=x[:4] + [0] * 4)
    assert e.paired([base, s, s]) is s
    assert e.paired([None] * 3) is None
    for change in (
        dict(prefix="another"),
        dict(tick=14),
        dict(eta=57),
        dict(foot=0),
        dict(x=x[:-1] + [-1]),
    ):
        with pytest.raises(ValueError):
            e.paired([base, s, dict(s, **change)])
    with pytest.raises(ValueError):
        e.paired([None, s, s])


def test_auc_gives_half_credit_for_ties_and_omits_missing_classes():
    labels = np.array([0, 0, 1, 1])
    assert e.auc(labels, np.array([0.2, 0.5, 0.5, 0.7])) == 0.875
    assert e.auc(labels, np.ones(4)) == 0.5
    assert e.auc(np.ones(4), labels) is None
    assert e.auc(np.zeros(4), labels) is None


def test_no_transfer_labels_enter_prediction_or_baseline():
    saved = json.loads(e.REPORT.read_bytes())
    train = json.loads(e.fit.REPORT.read_bytes())
    rows = saved["rows"]
    original = e.evaluate(rows, train)
    shifted = deepcopy(rows)
    for r in shifted:
        r["y"] = [1 - x for x in r["y"]]
        r["adapt_fall"] = not r["adapt_fall"]
    updated = e.evaluate(shifted, train)
    assert [r["risk"] for r in rows] == [r["risk"] for r in shifted]
    for label in e.LABELS:
        a, b = (v["scores"][label] for v in (original, updated))
        assert a["train_rate"] == b["train_rate"]
        assert a["auc"] == pytest.approx(1 - b["auc"])
    for changed in (
        dict(course=train["rows"][0]["course"]),
        dict(mix=0),
        dict(uncertain=1.01),
    ):
        with pytest.raises(ValueError):
            e.evaluate([dict(rows[0], **changed)], train)


def test_external_routes_use_all_links_and_report_excludes_unmatched():
    result = json.loads(e.REPORT.read_bytes())
    main = json.loads((e.ev.REVIEW / "strata.json").read_bytes())
    assert result["source_sha256"] == e.sha(Path(e.__file__))
    assert result["training_sha256"] == e.sha(e.fit.REPORT)
    for key in ("summary_sha256", "matrix_sha256"):
        assert result[key] == main[key]
    assert result["matched"] == len(result["rows"]) == 48
    assert (
        len(result["absent"]) == 2
        and sum(r["adapt_fall"] for r in result["absent"]) == 1
    )
    assert result["peak_authority_or_uncertainty_error"] < 1.0e-6
    all_rows = result["rows"] + result["absent"]
    expected = {
        (r["case"], r["seed"]) for r in main["rows"] if r["group"] in e.ev.GROUPS
    }
    assert {(r["case"], r["seed"]) for r in all_rows} == expected
    for arm, total in result["full_counts"].items():
        assert total == {
            k: main["stats"]["gaps"]["arms"][arm][k] for k in ("n", "fall", "passed")
        }
    for j, label in enumerate(result["labels"]):
        stat = result["scores"][label]
        assert stat["events"] == sum(r["y"][j] for r in result["rows"])
        route_scores = [c[label]["brier"] for c in result["courses"].values()]
        assert len(route_scores) == 5 and np.mean(route_scores) == pytest.approx(
            stat["course_brier"]
        )
        assert sum(c[label]["n"] for c in result["courses"].values()) == 48
    high, low = (result["uncertainty"][k] for k in ("at_or_above", "below"))
    assert (
        high["n"] + low["n"] == 48 and high["disagreements"] + low["disagreements"] == 8
    )
