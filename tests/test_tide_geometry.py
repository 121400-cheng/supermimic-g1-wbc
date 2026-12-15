"""Independent boundary tests of Tide's chord and planned motion checks."""

import json
from pathlib import Path

import numpy as np
import pytest

from tools import tide_geometry as g
from tools.step_data import check


def test_signed_degenerate_and_diagonal_hulls():
    fixtures = {name: (s, v) for name, s, v in g.cases()[:10]}

    def value(name):
        s, v = fixtures[name]
        return g.reference(v[0], s)

    assert value("negative") == pytest.approx(-0.028)
    assert value("positive") == pytest.approx(0.014)
    assert value("point") == pytest.approx(-0.010)
    assert value("vertical") == pytest.approx(-0.040)
    assert value("tangent") == pytest.approx(-0.010, abs=1.0e-9)
    assert value("outside_sentinel") > 1.0
    assert np.isinf(value("absent"))
    assert value("diagonal") == pytest.approx(-0.010)
    # The lower diagonal is unavailable on the true bilinear surface.
    spread, capsules = fixtures["diagonal"]
    assert g.dense(capsules, spread) - value("diagonal") > 0.006
    assert value("nearly_vertical") < -4.0e-8


def test_symmetric_strip_and_exterior_stationary_point():
    # Exact stationary point of z = -.75*(x-s) at x-s = .006 m.
    p = np.array([[0.06, 0.0], [0.08, -0.015]] * 2)
    for points in (p, p[::-1], p * [-1.0, 1.0]):
        assert g.reference(points, 0.06) == pytest.approx(-0.0125, abs=2.0e-13)


def test_joins_and_derivative_extrema():
    for rise in (0.05, 0.088):
        events = [0.0, rise * 0.5, rise, rise + 0.024, rise + 0.048, rise + 0.172, 0.4]
        basis = g.basis_expected(np.array([[t, rise] for t in events]))
        assert np.max(abs(basis[[0, 6]])) < 1.0e-8
        assert basis[2] == pytest.approx([1.0, 0.0, 0.0, 0.0, 0.0, 0.0], abs=1.0e-8)
        assert basis[4] == pytest.approx([0.0, 0.0, 0.0, 1.0, 0.0, 0.0], abs=1.0e-8)
        assert basis[1, 1] == pytest.approx(1.875 / rise)
        assert basis[3, 1] == pytest.approx(-1.875 / 0.048)
        assert basis[3, :3] + basis[3, 3:] == pytest.approx([1.0, 0.0, 0.0], abs=1.0e-9)
    assert g.envelope().max((0, 1)) == pytest.approx([0.055, 2.0625, 127.01705922])


def test_overlimit_and_malformed_trajectory_are_detected():
    times = g.timeseries()[:20]
    basis = g.basis_expected(times)
    box = g.problems()[:1]
    coeff = np.zeros((1, 6))
    coeff[0, 0] = 0.019
    with pytest.raises(ValueError, match="strip"):
        g.check_path(times, basis, box, coeff)
    basis[0, 2] += 0.01
    with pytest.raises(ValueError, match="derivative"):
        g.check_path(times, basis, box, coeff)


def test_frozen_native_geometry():
    report = json.loads(g.REPORT.read_bytes())
    for file, field in (
        (g.RT / "sweep.hpp", "sweep_sha256"),
        (g.RT / "control_tide.hpp", "control_sha256"),
        (Path(g.__file__), "source_sha256"),
        (Path("tools/arc_rt/swing.hpp"), "arc_sha256"),
    ):
        check(file, report[field])
    q = report["geometry"]
    assert q["tested"] == 649 and q["intersections"] >= q["dense_valid"] > 0
    assert q["negative"] > 0 and q["worst_optimism_m"] < 5.0e-8
    assert q["max_regular_hull_error_m"] < 2.0e-9
    assert q["boundary"]["absent"]["native_mm"] is None
    assert q["boundary"]["outside_sentinel"]["native_mm"] is None
    assert q["boundary"]["negative"]["native_mm"] == pytest.approx(-28.0)
    assert q["boundary"]["diagonal"]["native_mm"] == pytest.approx(-10.0)
    assert report["curve"]["max_early_late_rad"] <= 0.018 + 1.0e-14
    assert report["curve"]["fit_cases"] == 2048
