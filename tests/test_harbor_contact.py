"""Verify portable C++ constants, blind replay, actuation evidence and refusals."""

from copy import deepcopy
import hashlib
import json

import pytest

from tools import harbor_contact_review as review, harbor_contact_pack as frozen


@pytest.fixture(scope="module")
def report():
    return review.verify()


def test_archive_rebuild_and_calibration_tampering(report):
    compiled = frozen.verify()
    assert hashlib.sha256(compiled).hexdigest() == report["protocol"]["pack"]
    modified = json.loads(frozen.OUT.read_bytes())
    modified["admission"][0][0] += 1
    with pytest.raises(ValueError, match="constant drift"):
        frozen.restore(modified)


def test_offline_branch_requires_every_slot_and_identical_prefix(report):
    assert review.guard([0.5] * 12)
    for x in (
        [],
        [0.8] * 11,
        [1.0] * 13,
        [0.7] * 11 + [0.49999],
        [0.9] * 11 + [float("nan")],
    ):
        assert not review.guard(x)
    bad = deepcopy(report["prefix"])
    next(iter(bad.values()))["blend"] = "0" * 64
    with pytest.raises(ValueError, match="Decision prefix"):
        review.select(report["rows"], bad)


def test_paired_rejection_keeps_counterexamples_visible(report):
    assert len(report["rows"]) == 304 and report["parity"]["changed"] == [0, 0, 0]
    assert report["summary"]["all"]["total"]["hwatch"]["active_ticks"] == 0
    part = report["summary"]["regression"]
    assert part["total"]["hblend"]["active_ticks"] == 319
    assert part["vs"]["hblend"]["new_fall"] == [
        "gap245_offset113_v82_jitter/s1",
        "gap250_offset99_v82_jitter_r953643/s1",
    ]
    assert not any(s["contact_gate"] for s in part["vs"].values())
    assert not report["exploratory"]["regression"]["vs"]["veto"]["contact_gate"]
    assert report["summary"]["all"]["vs"]["hblend"]["changed"] > 0


def test_early_action_and_plant_drift_cannot_pass(report):
    bad = deepcopy(report)
    active = next(p for r in bad["rows"] for p in r["plans"] if p["acted"])
    active["first_act"] = active["latch"] - 1
    with pytest.raises(ValueError, match="Early intervention"):
        review.verify(bad)
    bad = deepcopy(report)
    next(r for r in bad["rows"] if r["actor"].startswith("hwatch_"))["physical"][0] = (
        "bad"
    )
    with pytest.raises(ValueError, match="Pulse physical mismatch"):
        review.verify(bad)


def test_causal_activation_requires_frozen_labels(report):
    bad = deepcopy(report["rows"])
    plan = next(
        p for r in bad for p in r["plans"] if p.get("bits") and p["latch"] is not None
    )
    plan["bits"][-1] = "00" * 12
    with pytest.raises(ValueError, match="Contact labels"):
        review.shadow_events(bad)
