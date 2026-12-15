"""Isolate plan selection from outcome labels and check Pact penalty telemetry."""

from copy import deepcopy
import json
from pathlib import Path

import numpy as np
import pytest

from tools import pact_risk_external as e


def example():
    source = json.loads(e.fit.REPORT.read_bytes())
    table = e.fit.table(source["pairs"])
    pair = next(r for r in source["pairs"] if r["penalty"] > 0.002)
    base = pair["base"]
    x = base["x"]
    row = dict(
        refFore=x[0],
        refExt=x[9],
        refRoll=x[10],
        refPitch=x[11],
        riskOn=1,
        wrenchOn=1,
        ordinal=1,
        skip=0,
        search=2,
        penalized=1,
        riskCharge=pair["penalty"],
    )
    return source, table, pair, row


def test_risk_does_not_depend_on_future_outcomes():
    train, table, pair, row = example()
    chosen = pair["choice"]
    a = e.score(row, chosen, "pact", table, train["h"])
    altered = dict(chosen, y=[1 - y for y in chosen["y"]], observed_ms=10, already=True)
    b = e.score(row, altered, "pact", table, train["h"])
    assert a == b
    assert a["cost_m2"] == pytest.approx(0.00075 * pair["penalty"])
    assert a["reference"] == pytest.approx(pair["base"]["x"], abs=1.0e-5)
    for changes in (
        dict(riskOn=0),
        dict(riskCharge=0.7),
        dict(skip=2),
        dict(ordinal=2),
        dict(penalized=0),
        dict(refFore=1.0e3),
    ):
        with pytest.raises(ValueError):
            e.score(dict(row, **changes), chosen, "pact", table, train["h"])


def test_base_tolerates_float32_text_only():
    train, table, pair, row = example()
    row.update(riskOn=0, riskCharge=0, penalized=0)
    a = e.score(row, pair["base"], "fusion", table, train["h"])
    assert a["fore_mm_error"] == 0.0
    assert a["rounded_fore_mm_error"] < 1.0e-6
    for k in ("refFore", "refRoll", "refExt", "refPitch"):
        with pytest.raises(ValueError):
            e.score(
                dict(row, **{k: row[k] + 0.002}),
                pair["base"],
                "fusion",
                table,
                train["h"],
            )


def test_paired_choice_cannot_increase_risk_charge():
    _, _, pair, _ = example()
    a, b = deepcopy(pair["choice"]), deepcopy(pair["base"])
    for score, charge in ((a, 0.03), (b, 0.01)):
        score.update(
            reference=pair["base"]["x"],
            potential_penalty=charge,
            collision_known=True,
            tested=12,
            feasible=4,
        )
    d = e.decision(a, b)
    assert d["changed"]
    assert d["difference_m2"] == pytest.approx(0.000015)
    with pytest.raises(ValueError):
        e.decision(b, a)
    for change in (
        dict(prefix="bad"),
        dict(tick=3),
        dict(reference=[]),
        dict(variant=a["variant"]),
    ):
        with pytest.raises(ValueError):
            e.decision(a, dict(b, **change))


def test_summary_masks_collision_and_keeps_falls():
    source, t, pair, row = example()
    action = pair["choice"]
    action.update(
        e.score(row, action, "pact", t, source["h"]), collision_known=False, later=0
    )
    summary = e.stats(
        [dict(arms={"pact": action}, course="new")], "pact", e.fit.constant(t)
    )
    assert set(summary["scores"]) == {"fall", "fail"}
    assert summary["scores"]["fall"]["n"] == 1
    assert summary["matched"] == 1 and summary["no_action"] == 0
    assert np.isfinite(summary["scores"]["fail"]["course_constant"])


def test_component_shares_use_displaced_penalty_only():
    assert e.decompose([]) is None
    sample = dict(
        pred=[0.2, 0.3, 0.1, 0.5],
        pred_base=[0.1, 0.6, 0.1, 0.3],
        potential_penalty=0.086,
    )
    score = e.decompose([sample])
    assert score["sum"] == pytest.approx(0.086)
    assert score["terms"]["fall"]["largest"] == 1
    assert score["terms"]["coverage"]["share"] == pytest.approx(0.04 / 0.086)
    with pytest.raises(ValueError):
        e.decompose([dict(sample, potential_penalty=0)])


def test_external_risk_matches_signed_main_report():
    result = json.loads(e.REPORT.read_bytes())
    main = json.loads((e.ev.REVIEW / "contact.json").read_bytes())
    e.check(Path(e.__file__), result["source_sha256"])
    e.check(e.fit.HEADER, result["header_sha256"])
    e.check(e.fit.REPORT, result["risk_sha256"])
    for key in ("summary_sha256", "matrix_sha256"):
        assert result[key] == main[key]
    assert len(result["rows"]) == 50
    for arm, stats in result["arms"].items():
        assert stats["peak_charge_error"] < 1.0e-6
        assert stats["matched"] + stats["no_action"] == 50
        for k, v in stats["totals"].items():
            assert v == main["stats"]["gaps"]["arms"][arm][k]
    for raw, safe in e.LINKS:
        edited = result["comparisons"][safe]
        parts = edited["displaced_penalty"]
        assert parts["n"] == edited["changed"] == edited["returned_to_base"]
        assert parts["terms"]["coverage"]["largest"] == 25
        assert sum(z["share"] for z in parts["terms"].values()) == pytest.approx(1.0)
        assert (
            edited["n"]
            == result["arms"][raw]["matched"]
            == result["arms"][safe]["matched"]
        )
        assert (
            sum(
                int(r["comparisons"][safe]["changed"])
                for r in result["rows"]
                if safe in r["comparisons"]
            )
            == edited["changed"]
        )
