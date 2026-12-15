"""Analytic and replay checks for Arc deck-edge diagnostics."""

from pathlib import Path

import numpy as np
import pytest

from tools import arc_edge as e


def test_slice_bounds():
    a = np.zeros(3)
    b = np.array([1.0, 0.0, 0.0])
    assert e.vertical(a, b, 0.1, 0.3) == pytest.approx(-0.1)
    assert e.vertical(a, b, 0.1, -0.1) == pytest.approx(0.0)
    assert e.vertical(a, b, 0.1, -0.101) is None
    assert e.vertical(a, b, 0.1, 1.101) is None
    assert e.vertical(a, np.array([0.0, 1.0, -1.0]), 0.1, 0.06) == pytest.approx(-1.08)


def test_oblique_slice():
    rng = np.random.default_rng(83)
    samples = np.linspace(0.0, 1.0, 50001)
    for _ in range(20):
        a, b = rng.uniform(-1.0, 1.0, size=(2, 3))
        x = float((a[0] + b[0]) / 2)
        r = 0.2
        radial = r**2 - (a[0] + samples * (b[0] - a[0]) - x) ** 2
        z = a[2] + samples * (b[2] - a[2]) - np.sqrt(np.maximum(radial, 0))
        direct = min(z[radial >= 0])
        assert e.vertical(a, b, r, x) == pytest.approx(direct, abs=1e-5)
        assert e.vertical(b, a, r, x) == pytest.approx(direct, abs=1e-5)


def test_normal_and_regions():
    assert [e.wall_face(-1, j) for j in range(3)] == [0, -1, -1]
    assert [e.wall_face(1, j) for j in range(3)] == [1, 1, 0]
    assert e.wall_face(e.math.sqrt(0.5), 1) == 0
    assert [e.zone(v) for v in (0.0, 1 / 3, 2 / 3, 1.0)] == [
        "heel",
        "middle",
        "toe",
        "toe",
    ]


def test_report():
    data = e.ev.read(e.OUTPUT)
    assert data["toe_sha256"] == e.sha(e.study.REPORT)
    assert data["source_sha256"] == e.sha(Path(e.__file__))
    rows = data["rows"]
    assert len(rows) == 39
    assert data["stats"] == e.summarize(rows)
    for r in rows:
        for event in (r["relay"], r["arc"]):
            if event:
                assert event["contacts"]
                for c in event["contacts"]:
                    assert c["region"] == e.zone(c["foot_station"])
                    assert 0 <= c["capsule_station"] <= 1
                    assert e.wall_face(c["normal_x"], c["deck"]) == c["sign"]
