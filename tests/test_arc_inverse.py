"""Independent checks for Arc's incremental inverse dynamics and fixture."""

from importlib.util import find_spec
import json
import shutil
import sys

import numpy as np
import pytest

from tools import arc_inverse as inverse


def archived():
    return json.loads(inverse.REPORT.read_bytes())


def test_constrained_mass_from_full_kkt_system():
    # Solve the augmented, equality-constrained forward problem independently.
    rng = np.random.default_rng(49132)
    a = rng.normal(size=(15, 15))
    mass = a.T @ a + np.eye(15)
    foot = rng.normal(size=(3, 15))
    axes = [5, 9, 10]
    reduced = inverse.reduce_mass(mass, foot, axes)
    augmented = np.block([[mass, foot.T], [foot, np.zeros((3, 3))]])
    for force in np.eye(3):
        rhs = np.zeros(18)
        rhs[axes] = force
        acc = np.linalg.solve(augmented, rhs)[:15]
        np.testing.assert_allclose(foot @ acc, 0, atol=1e-10)
        np.testing.assert_allclose(reduced @ acc[axes], force, atol=1e-10)


def test_posture_holdout_and_input_digests():
    data = archived()
    assert data["caps_nm"] == [4.0, 4.0, 3.0] and data["slew_nm"] == 0.6
    for stem, sha in data["sources"].items():
        if not stem.startswith("runs/"):
            assert inverse.digest(inverse.ROOT / stem) == sha
    geom = data["geometry"]
    assert inverse.render(geom) == inverse.MODEL.read_bytes()
    assert not set(geom["knots"]) & set(geom["test_knees"])
    assert max(geom["right_left_max_abs_inertia"]) < 1e-5
    assert geom["limits_nm"] == [88.0, 139.0, 50.0]
    matrices = np.array(geom["evaluations"])
    for m, g in [*matrices, *np.asarray(geom["withheld"])]:
        np.testing.assert_allclose(m, m.T, atol=1e-9, rtol=0)
        np.testing.assert_allclose(g, g.T, atol=1e-7, rtol=0)
        assert np.linalg.eigvalsh(m).min() > 0
    for angle, (actual, _) in zip(geom["test_knees"], geom["withheld"], strict=True):
        alpha = (angle - 0.2) * 2
        i = int(alpha)
        predicted = (i + 1 - alpha) * matrices[i, 0] + (alpha - i) * matrices[i + 1, 0]
        assert np.linalg.norm(predicted - actual) / np.linalg.norm(actual) < 0.04


@pytest.mark.parametrize("rise", inverse.RISES)
def test_movement_boundary_and_derivatives(rise):
    ref = inverse.trajectory(rise)
    peak = rise // 2
    np.testing.assert_allclose(
        ref[peak : peak + 7, :, 0], np.tile(inverse.SHAPE, (7, 1)), atol=1e-12
    )
    np.testing.assert_allclose(ref[peak : peak + 7, :, 1:], 0, atol=1e-12)
    np.testing.assert_allclose(ref[peak + 50 :], 0, atol=1e-12)
    # Check analytical samples against independent finite differences.
    central = (ref[2:, :, 0] - ref[:-2, :, 0]) / (2 * inverse.DT)
    np.testing.assert_allclose(central, ref[1:-1, :, 1], rtol=0, atol=0.02)
    assert np.max(np.abs(ref[:, :, 2])) <= 120
    with pytest.raises(ValueError):
        inverse.trajectory(43)


def test_30_comparisons_coverage_and_boundaries():
    data = archived()
    rows = data["rows"]
    assert (
        len(rows)
        == len({(x["rise_ms"], x["profile"], x["knee_rad"]) for x in rows})
        == 30
    )
    summary = inverse.summarize(rows)
    for group, entry in summary.items():
        for mode in ("position", "inverse"):
            assert entry[mode] == pytest.approx(
                data["summary"][group][mode], abs=1e-10, rel=0.0
            )
    assert summary["all"]["tracking_rmse_mrad_better"] == 30
    assert summary["all"]["inverse"]["cap_joint_ticks"] > 0
    for row in rows:
        assert not any(row["position"]["feedforward_peak_nm"])
        assert row["inverse"]["max_step_nm"] <= 0.600001
        assert all(
            v <= cap
            for v, cap in zip(
                row["inverse"]["feedforward_peak_nm"], data["caps_nm"], strict=True
            )
        )
    ref = inverse.trajectory(44)
    corrupted = np.zeros((len(ref), 11))
    corrupted[-1, 1] = 0.001
    with pytest.raises(ValueError, match="reset"):
        inverse.evaluate(corrupted, ref, 44)


@pytest.mark.skipif(
    sys.platform != "linux" or not shutil.which("g++"), reason="Linux C++20"
)
def test_native_bench_reconstruction():
    data = archived()
    rows = inverse.native(data["geometry"])
    for a, b in zip(rows, data["rows"], strict=True):
        for mode in ("position", "inverse"):
            for k, value in a[mode].items():
                assert value == pytest.approx(b[mode][k], abs=1e-9, rel=0.0)


@pytest.mark.skipif(
    not inverse.SCENE.exists() or not inverse.META.exists() or not find_spec("mujoco"),
    reason="Full historical MuJoCo extraction input optional",
)
def test_g1_posture_reextraction():
    if __import__("mujoco").__version__ != archived()["geometry"]["mujoco"]:
        pytest.skip("Pinned historical MuJoCo required")
    geometry = inverse.geometry()
    assert inverse.render(geometry) == inverse.MODEL.read_bytes()
    np.testing.assert_allclose(
        geometry["withheld"], archived()["geometry"]["withheld"], atol=1e-8, rtol=0
    )
