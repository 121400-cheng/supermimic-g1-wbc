"""Planner response, nominal consistency and held-out fixture audits."""

import json
import multiprocessing
from pathlib import Path
import shutil
import sys

import numpy as np
import pytest

from tools import reach_drive as r

native = pytest.mark.skipif(
    not sys.platform.startswith("linux") or shutil.which("g++") is None,
    reason="native C++20 probe requires Linux g++",
)


def document():
    return json.loads(r.REPORT.read_bytes())


def test_separate_profiles_and_forecast_blinding():
    doc = document()
    historical = r.tide.previous()["geometry"]
    assert not set(r.POSTURES).intersection(r.tide.POSTURES)
    assert not set(k for _, k, _ in r.POSTURES).intersection(
        historical["knots"] + historical["test_knees"]
    )
    assert not set(r.SHAPES.values()).intersection(r.tide.SHAPES.values())
    jobs = list(r.jobs(doc["geometry"]))
    commands = r.parameters(jobs)
    assert len(jobs) == len(doc["rows"]) == 300
    assert len(np.unique(commands, axis=0)) == 60
    for row, (tag, _, _, _, _), p in zip(doc["rows"], jobs, commands, strict=True):
        assert all(row[k] == v for k, v in tag.items())
        assert np.array_equal(p[3:], np.asarray(r.SHAPES[tag["shape"]]).ravel())
    # Two nominal sensor/transport budgets only. The four nonzero-budget links
    # and both motion backgrounds give exactly the same planning inputs.
    grid = commands.reshape(2, 5, 3, 5, 2, 9)
    assert (grid[:, :, :, 1:] == grid[:, :, :, 1:2, :1]).all()
    assert (grid[:, :, :, 0, 0] == grid[:, :, :, 0, 1]).all()
    for a, b in zip(jobs[::2], jobs[1::2], strict=True):
        assert (a[0]["preload"], b[0]["preload"]) == (0, 140)
        assert np.array_equal(a[3], b[3][140:]) and not b[3][:140].any()


def test_trajectory_and_time_intervals():
    for rise in r.RISES:
        for shape, (a, b) in r.SHAPES.items():
            path = r.trajectory(rise, shape)
            assert not path[0].any() and not path[(rise + 173) // 2 :].any()
            if rise % 2 == 0:
                idx = [rise // 2, rise // 2 + 24]
                np.testing.assert_allclose(path[idx, :, 0], [a, b], atol=1e-12)
                np.testing.assert_allclose(path[idx, :, 1:], 0.0, atol=1e-12)
    base = np.zeros((250, 3))
    est = base.copy()
    est[[20, 60, 61, 80, 81, 108, 109], 0] = 0.001
    v = r.metrics(dict(rise_ms=88, budget_ms=8), est, base, np.eye(3))
    for key, n in zip(
        ("rmse_mrad", "extended_rmse_mrad", "placement_rmse_mrad"),
        (41, 20, 28),
        strict=True,
    ):
        assert v[key] == pytest.approx((2 / (n * 3)) ** 0.5)


def test_public_results_and_regressions():
    doc = document()
    for key, source in (
        ("source", Path(r.__file__)),
        ("header", r.HEADER),
        ("probe", r.PROBE),
    ):
        assert doc[key + "_sha256"] == r.digest(source)
    for path, sha in doc["sources"].items():
        if not path.startswith("runs/"):
            assert r.digest(r.ROOT / path) == sha
    assert doc["summary"] == r.summarize(doc["rows"])
    s = doc["summary"]["all"]
    assert s["n"] == 300
    assert s["vs_delayed"]["rmse_mrad"]["lower"] == 264
    assert s["vs_delayed"]["rmse_mrad"]["higher"] == 36
    assert doc["summary"]["late"]["vs_delayed"]["rmse_mrad"]["higher"] == 20
    for metric in (
        "rmse_mrad",
        "extended_rmse_mrad",
        "placement_rmse_mrad",
        "plan_rmse_mrad",
        "projected_mm",
        "knee_abs_timing_ms",
    ):
        assert s["response"][metric] < min(s[k][metric] for k in r.ARMS[:2])
    for key, end in (("timing", 148), ("timing_late", 216)):
        t = doc[key]
        assert len(t["query_ms"]) == 10 and t["query_ms"][-1] == end
        assert t["n"] == t["unique_inputs"] * t["repeats"] == 1200
        assert 0 < t["p50_ns"] <= t["p95_ns"] <= t["p99_ns"] <= t["max_ns"]
        assert (t["max_ns"] > 1000000) == bool(t["over_1ms"])


def isolated_probe(fn):
    # GCC marks tide::gains STB_GNU_UNIQUE in both frozen probes. A later
    # Tide calibration DSO uses the same name for writable storage. RTLD_LOCAL
    # alone cannot keep it from binding to the read-only object. Use a clean
    # interpreter so test ordering cannot modify the calibration ABI.
    child = multiprocessing.get_context("spawn").Process(target=fn)
    child.start()
    child.join(180)
    if child.is_alive():
        child.kill()
        child.join()
        pytest.fail("Timed out in native response fixture")
    assert child.exitcode == 0


@native
def test_cache_reordered_queries_knots_and_coupling():
    isolated_probe(check_cache)


def check_cache():
    with r.engine() as dll:
        params = np.array([[0.77, 8.0, 0.067, *a, *b] for a, b in r.SHAPES.values()])
        t = np.array([0.5, 0.075, 0.008, 0.007, 0.05, 0.104, 0.074, 0.076, 0.075])
        y = r.predict(dll, params, t)
        assert np.array_equal(y, r.predict(dll, params, t[::-1])[:, ::-1])
        assert np.array_equal(y[:, 1], y[:, -1]) and not y[:, 2:4].any()
        np.testing.assert_allclose(y[:, 1], 0.5 * (y[:, 6] + y[:, 7]), atol=1e-12)
        alt = params.copy()
        alt[:, 6:] = alt[:, 3:6]
        other = r.predict(dll, alt, t)
        assert np.array_equal(y[:, t <= 0.075], other[:, t <= 0.075])
        assert not np.array_equal(y[:, 5], other[:, 5])
        knee_only = np.array([[0.8, 20.0, 0.08, 0, 0.03, 0, 0, 0.03, 0]])
        response = r.predict(dll, knee_only)
        assert not response[:, :11].any() and np.all(
            np.max(abs(response), axis=1) > 1e-6
        )
        assert not r.predict(dll, knee_only * np.array([1] * 3 + [0] * 6)).any()


@native
def test_native_replay_300_cases_and_nominal_12():
    isolated_probe(check_native_replay)


def check_native_replay():
    doc = document()
    model = r.tide.previous()["geometry"]
    with r.engine() as dll, r.tide.engine() as plant:
        sanity = r.sanity(model, dll, plant)
        rows = r.validate(model, doc["geometry"], dll, plant)
    assert sanity["n"] == 12
    assert sanity["analytic_max_0_120_rad"] < 1e-12
    assert sanity["native_max_0_220_rad"] < 1e-12
    for a, b in zip(rows, doc["rows"], strict=True):
        for arm in r.ARMS:
            for k, v in a[arm].items():
                assert b[arm][k] == pytest.approx(v, abs=1e-7)


def test_held_out_geometry():
    if not r.arc.SCENE.exists():
        pytest.skip("requires published source scene")
    pytest.importorskip("mujoco")
    geometry = r.held_geometry()
    for key, v in document()["geometry"].items():
        np.testing.assert_allclose(geometry[key], v, atol=1.0e-8)
