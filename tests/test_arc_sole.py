"""Frozen-cohort post hoc whole-foot IK checks."""

from pathlib import Path
import hashlib

import pytest

from tools import arc_sole as s


def test_only_ik_height_and_point_changed():
    base = Path("tools/arc_rt/swing.hpp").read_text(encoding="utf8")
    patched = s.modify(base)
    assert (
        patched.replace(
            "all fourteen capsule ends", "the seven forward capsule ends"
        ).replace(
            "\n        const double rear=b.dot(up)-.010;\n        if (rear<out.toe) {out.toe=rear;out.point=b;}",
            "",
        )
        == base
    )
    with pytest.raises(ValueError):
        s.modify(patched)
    with pytest.raises(ValueError):
        s.modify(base + base)


def test_edge_cohort_keeps_missing_and_unchanged():
    rows = [{"edge": None}]
    for fixed, relay, arc, sole in [
        (True, -1, 2, -3),
        (True, -3, -2, 0),
        (True, -2, -2, None),
        (True, -8, -8, -8),
        (False, None, None, 4),
    ]:
        rows.append(
            dict(edge=dict(fixed=fixed, relay_mm=relay, arc_mm=arc, sole_mm=sole))
        )
    out = s.edge_stats(rows)
    assert out["fixed_n"] == 4 and out["valid"] == 3 and out["missing"] == 1
    assert out["up_vs_arc"] == out["down_vs_arc"] == 1
    assert out["cleared_vs_arc"] == out["lost_vs_arc"] == 1
    assert out["below"] == 2 and out["median_delta_vs_arc_mm"] == 0


def test_report_bound_to_frozen_trial():
    data = s.ev.read(s.OUTPUT)
    assert data["source_sha256"] == s.sha(Path(s.__file__))
    assert data["edge_sha256"] == s.sha(s.edge.OUTPUT)
    assert data["toe_sha256"] == s.sha(s.toe.REPORT)
    base = Path("tools/arc_rt/swing.hpp").read_text(encoding="utf8")
    assert data["header_sha256"] == hashlib.sha256(s.modify(base).encode()).hexdigest()
    assert data["promote"] is False
    rows = data["rows"]
    assert (
        len(rows)
        == len({(r["seed"], r["case"]) for r in rows})
        == data["repeated"]
        == 60
    )
    assert data["stats"] == s.aggregate(rows)
    assert data["stats"]["arc"] == s.ev.read(s.toe.REPORT)["stats"]["adaptive"]["arc"]
    for label, section in data["stats"]["outcomes"].items():
        for arm in ("arc", "relay"):
            pairs = section["sole_vs_" + arm]
            assert (
                section["sole"]["passed"] - section[arm]["passed"]
                == pairs["gains"] - pairs["losses"]
            )
    assert data["stats"]["edge"]["fixed_n"] == 35
    assert data["stats"]["sole"]["matched"] == 39
