"""Causal replay, geometry splits and known counterexamples. No simulator calls."""

from pathlib import Path

import numpy as np
import pytest

from tools.bridge_review import digest
from tools.harbor_handoff.protocol import raw
from tools.harbor_response import risk
from tools.harbor_timing.plan import csv_bytes


def orientation(angle):
    rad = np.deg2rad(angle) / 2
    return np.column_stack([np.cos(rad), np.sin(rad), np.zeros((len(angle), 2))])


def test_delay_debounce_and_causal_prefix():
    quat = orientation(np.r_[np.zeros(110), np.full(30, 30.0)])
    signal = risk.features(quat)
    s, x = risk.observable(signal["tilt"], 100, 140, 8)
    # Tilt first peaks on observation 110. After four lag and four confirmation ticks.
    assert risk.alarm(s, x, 20.0, 5) == 236
    assert risk.alarm(s, x, 30.0001, 5) is None
    y = orientation(np.r_[np.zeros(110), np.full(9, 30.0), np.full(21, 5.0)])
    for k, v in risk.features(y).items():
        assert np.array_equal(signal[k][:119], v[:119], equal_nan=True)
        assert np.array_equal(v, risk.features(-y)[k], equal_nan=True)


def test_drop_late_unobservable_or_stale_samples():
    start, v = risk.observable(np.r_[np.zeros(116), np.full(4, 100.0)], 100, 120, 8)
    assert risk.alarm(start, v, 1.0, 1) is None
    with pytest.raises(ValueError, match="Bad clock"):
        risk.observable(v, 0, len(v), 7)
    with pytest.raises(ValueError, match="Missing history"):
        risk.observable(np.array([np.nan, 1.0]), 0, 2, 0)
    assert (
        risk.alarm(0, np.array([2.0, 2.0, 2.0, 2.0, 1.0, 2.0, 2.0, 2.0]), 1.0, 5)
        is None
    )


@pytest.mark.parametrize("bad", [np.nan, np.inf, 0.0, 2.0])
def test_bad_quaternion(bad):
    q = orientation(np.zeros(110))
    q[105, 0] = bad
    with pytest.raises(ValueError, match="Invalid orientation"):
        risk.features(q)


def test_disjoint_geometry_and_negative_only_calibration():
    rows = [
        dict(
            key=str(i),
            unique=True,
            complete=True,
            fall=False,
            signal=dict(tilt=np.full(20, float(i))),
            entry=0,
            end=20,
        )
        for i in (1, 2, 3)
    ]
    rows.extend(
        [dict(rows[-1], key="2", fall=True), dict(rows[-1], key="2", unique=False)]
    )
    assert risk.calibration(rows, "3", "tilt", 8) == (2.0, 2)
    rows[2]["signal"] = {"tilt": np.full(20, 1e8)}
    assert risk.calibration(rows, "3", "tilt", 8) == (2.0, 2)
    rows[1]["complete"] = False
    with pytest.raises(ValueError, match="Insufficient route coverage"):
        risk.calibration(rows, "3", "tilt", 8)


def test_archived_warning_failures_and_phase_alignment():
    checks = raw(risk.OUT / "checks.json")
    assert checks["deployment"] is False
    assert checks["source"] == digest(Path(risk.__file__))
    assert checks["protocol"] == risk.LOCK
    tables = risk.report()
    for name, records in tables.items():
        path = risk.OUT / (name + ".csv")
        assert checks["tables"][name] == digest(path)
        assert csv_bytes(records) == path.read_bytes()
    rows = tables["screening"]
    assert len(rows) == 18 and not any(r["screening_pass"] for r in rows)
    assert all(not r["before_wall"] and r["false_episodes"] == 3 for r in rows)
    main = next(
        r
        for r in rows
        if r["method"] == "rms200" and r["delay_ms"] == 8 and r["scale"] == 1
    )
    assert main["fall_alarm_ms"] == 4954 and main["end_margin_ms"] == 374
    assert main["lead_ge_200ms"] and not main["lead_ge_500ms"]
    assert all(
        r["geometry"] == "262" and r["arm"] == "fast"
        for r in tables["alarms"]
        if not r["unique"]
    )
    for r in tables["events"] + tables["divergence"]:
        assert r["apply_ms"] < min(r["base_ms"], r["test_ms"])
        assert max(r["base_ms"], r["test_ms"]) < r["earlier_wall_ms"]
        if r["geometry"] == "262" and r["arm"] == "fast":
            assert r["com_mm"] == r["h_diff"] == 0
