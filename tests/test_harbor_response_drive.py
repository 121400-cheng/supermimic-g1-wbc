"""Offline evidence and failure checks. No physics library needed."""

import numpy as np
import pytest

from tools.harbor_handoff.protocol import raw
from tools.harbor_response import records as rec, drive, effect
from tools.harbor_timing.plan import csv_bytes


def test_recover_from_unmodified_prefix():
    identified, checks, events = drive.report()
    assert identified == raw(rec.DRIVE / "identified.json")
    assert identified["fit"]["tau_s"] == pytest.approx(0.004)
    assert identified["fit"]["width_rad"] == pytest.approx(0.002)
    assert max(r["write_nm"] for r in checks) < 1e-10
    assert not any(r["clipped"] for r in checks)
    assert csv_bytes(events) == (rec.DRIVE / "first-effects.csv").read_bytes()
    hidden = [r for r in events if r["pair"] == "262-fast"]
    assert len(hidden) == 40 and len({r["joint"] for r in hidden}) == 5
    assert {r["tick"] for r in hidden} == set(range(958, 966))
    assert all(
        r["hold_margin_mrad"] >= 0 and not r["ref_changed"] and not r["write_changed"]
        for r in hidden
    )
    assert [
        sum(r["write_changed"] for r in events if r["pair"] == k)
        for k in ("262-half", "267-half")
    ] == [4, 3]


@pytest.mark.parametrize(
    "key,reason",
    [
        ("dof", "Joint mapping"),
        ("write", "Applied values"),
        ("velocity", "Applied values"),
        ("passive", "Applied values"),
        ("previous", "Discontinuous"),
        ("reference", "Servo recovery"),
        ("demand", "Servo recovery"),
        ("clipped", "Servo recovery"),
    ],
)
def test_detect_each_corrupted_stage(key, reason):
    _, base, trial = drive.load("262-fast")
    trial[key][41, 6] += 0.01
    with pytest.raises(ValueError, match=reason):
        drive.validate(trial, drive.fit(base))


def test_fit_requires_excitation():
    _, base, _ = drive.load("262-noop")
    base["reference"][:] = 0
    with pytest.raises(ValueError, match="Unexcited"):
        drive.fit(base)


def test_effect_estimator_does_not_use_post_motion():
    rows, report = effect.score()
    assert csv_bytes(rows) == (rec.DRIVE / "effect.csv").read_bytes()
    assert report == raw(rec.DRIVE / "effect.json")
    assert sum(d["no_play_nm"]["wrong_effect"] for d in report.values()) == 43
    assert sum(d["full_nm"]["wrong_effect"] for d in report.values()) == 0
    assert [r["tick"] for r in rows if r["pair"] == "262-half"] == [950] * 5


def test_predict_hysteresis_and_saturation():
    # Identical pressure on play boundary or equal clipped torque gives no change.
    def evaluate(a, b, ref, limit):
        return effect.predict(
            a, b, ref, 0.0, 0.0, 0.0, 100, 1, 0.0, 0.0, limit, 0.002, 0.4
        )

    assert evaluate(0.001, 0.002, 0.0, 10.0) == 0
    assert evaluate(0.0001, 0.0002, 0.004, 10.0) > 0
    assert evaluate(0.3, 0.4, 0.0, 10.0) == 0


def test_reject_short_and_nonfinite_tapes():
    with pytest.raises(ValueError, match="Incomplete"):
        rec.layout(np.zeros((119, 800)))
    z = np.zeros((120, 800))
    z[-1, 2] = np.nan
    with pytest.raises(ValueError, match="Incomplete"):
        rec.layout(z)
