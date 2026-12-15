"""Offline only. Cases include actual failures, unchanged motion and shortened runs."""

import csv
import math
from hashlib import sha256

import numpy as np
import pytest

from tools.harbor_handoff.protocol import raw
from tools.harbor_next import intervention as trial, dynamics as dyn, backend
from tools.harbor_timing.plan import csv_bytes


def test_preserve_opposite_outcomes():
    rows, report = trial.report()
    assert report == raw(trial.OUT / "audit.json")
    assert csv_bytes(rows) == (trial.OUT / "scores.csv").read_bytes()
    assert report["solves"] == 33 and report["over_budget"] == 0
    assert not report["deployment_change"]
    assert [r["wall_ticks"] for r in rows] == [3, 0, 59, 2, 79, 2, 23, 32, 23]
    assert rows[1]["clean"] and "above950" in rows[1]["vs_watch"]
    assert rows[4]["fall"] and rows[4]["shared_end_ms"] == 5344
    assert rows[4]["shared_jumps"] > rows[4]["base_shared_jumps"]
    assert rows[4]["rmse_mrad"] < rows[3]["rmse_mrad"]
    assert [x["status"] for x in rows].count("motion_changed") == 5


def test_unrealized_response_is_not_a_win():
    f = raw(trial.OUT / "262-fast.json")
    assert f["normal"]["score"] == f["child"]["score"]
    assert f["first_change"]["tx"] == 952
    assert f["first_change"]["applied"] == 958
    assert f["first_change"]["post"] is None
    assert f["diagnostic"]["error"] == "Bad intervention order"
    assert f["normal"]["diag"] != f["child"]["diag"]
    f["sha256"] = "0" * 64
    with pytest.raises(ValueError, match="Trace drift"):
        trial.verify_trace(f, {})


def test_independent_axis_changes():
    base = trial.expected(938, 945, "noop")
    half = trial.expected(938, 945, "half")
    fast = trial.expected(938, 945, "fast")
    assert len(fast) == 10 and len(half) == len(base) == 13
    assert all(1 - half[i] == pytest.approx((1 - g) * 0.5) for i, g in base.items())
    assert min(base.values()) == min(fast.values())
    assert fast[945] == base[946] and max(fast) == 947


def test_reconstruction_and_precontact_censoring():
    tables = dyn.report()
    assert dyn.summary(*tables) == raw(dyn.OUT / "summary.json")
    for name, rows in zip(
        ("epochs", "events", "forecast", "sweep"), tables, strict=True
    ):
        assert csv_bytes(rows) == (dyn.OUT / f"{name}.csv").read_bytes()
    r = next(
        r
        for r in tables[0]
        if r["gap_mm"] == "262"
        and r["arm"] == "half"
        and r["after_first_write_ms"] == "last"
    )
    assert r["test_ms"] == 4232 and r["first_support_diff_ms"] == 2730
    assert all(abs(r["base_ms"] - r["test_ms"]) <= 20 for r in tables[1])
    assert all(
        r["com_mm"] == 0
        for r in tables[0]
        if r["gap_mm"] == "262" and r["arm"] == "fast"
    )


def test_event_pairing_ambiguity_and_load_threshold():
    assert dyn.support(np.array([61, 61, 60, 61, 61, 61, 0])).tolist() == [
        False
    ] * 5 + [True, False]
    assert dyn.pair_events(
        np.array([1, 1, 1, 3, 3, 3]), np.array([1, 1, 1, 1, 3, 3, 3])
    ) == [(3, 4, 1, 3)]
    assert not dyn.pair_events(
        np.array([1, 1, 1, 3, 3, 3]), np.array([1, 1, 1, 3, 3, 3, 1, 1, 1, 3, 3, 3])
    )
    assert not dyn.pair_events(
        np.array([1, 1, 1, 3, 3, 3]), np.array([2, 2, 2, 3, 3, 3])
    )


def test_midpoint_requires_both_intersections():
    data = np.full((2, 20), np.nan)
    data[1, 18] = -5.0
    data[0, 13] = -4.0
    assert dyn.midpoints(data)["intersecting_intervals"] == 0
    data[1, 13] = -4.5
    assert dyn.midpoints(data)["extra_depth_mm"] == 0.5


def _check_backend_steps(rows):
    archive = (backend.OUT / "steps.csv").read_bytes()
    assert sha256(archive).hexdigest() == (
        "b92ec8380bec9ad83ab995ef0186fac94cb7a5d819d7b00c7041523db552a473"
    )
    expected = csv.DictReader(archive.decode("utf-8").splitlines())
    assert len(rows) == 40
    checked = []
    for line, (row, saved) in enumerate(zip(rows, expected, strict=True), start=2):
        # Only the 3D norm can round differently across NumPy/BLAS builds.
        ref = float(saved["root_mm"])
        value = row["root_mm"]
        assert math.isfinite(value) and abs(value - ref) <= 4 * math.ulp(ref), (
            f"steps.csv line {line}: root_mm {value!r} vs {ref!r}"
        )
        checked.append({**row, "root_mm": saved["root_mm"]})
    assert csv_bytes(checked) == archive


def test_current_harbor_backend_contrast():
    rows = backend.verify()
    _check_backend_steps(rows)
    assert max(rows, key=lambda r: r["max_dq_rad_s"])["arm"] == "half"
    assert max(r["max_dq_rad_s"] for r in rows if r["arm"] == "base") < 0.001
    assert max(r["max_dq_rad_s"] for r in rows) > 0.15


def test_backend_steps_allow_only_norm_roundoff():
    rows = backend.verify()
    row = next(
        r for r in rows if (r["gap_mm"], r["arm"], r["dt_ms"]) == ("262", "half", 14)
    )
    # GitHub Linux runner rounded one ULP above the archived value.
    row["root_mm"] = 4.11551765068423e-05
    _check_backend_steps(rows)
    row["c_contacts"] += 1
    with pytest.raises(AssertionError):
        _check_backend_steps(rows)
    row["c_contacts"] -= 1
    row["root_mm"] += 4 * math.ulp(row["root_mm"])
    with pytest.raises(AssertionError, match="root_mm"):
        _check_backend_steps(rows)


@pytest.mark.parametrize("location", [(1, 0, 5), (0, 9, 71)])
def test_backend_initial_condition_or_control_drift(location):
    x = np.zeros((2, 11, 73))
    x[location] = 1e-6
    with pytest.raises(ValueError, match="Input drift"):
        backend.compare(x, "267", "noop", 2202)
