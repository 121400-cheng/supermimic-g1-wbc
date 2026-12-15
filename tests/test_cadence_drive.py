"""Independent nominal parity, causal drive response and archived evidence tests."""

import json
import os
import shutil
import sys

import numpy as np
import pytest

from tools import cadence_drive as d


def test_a_fit_and_archived_probe_integrity():
    doc = json.loads(d.REPORT.read_bytes())
    assert d.anchors() == doc["anchors"]
    assert d.sha(d.HEADER) == doc["header_sha256"]
    assert d.sha(d.PROBE) == doc["probe_sha256"]
    assert d.sha(d.SOURCE) == doc["anchor_sha256"]
    assert (
        d.sha(d.ROOT / "cpp_deploy/include/drive_stress.hpp") == doc["nominal_sha256"]
    )
    assert d.sha(d.ROOT / "tools/cadence_drive.py") == doc["source_sha256"]
    assert sum(map(len, d.excitation().values())) == doc["per_profile_joint_ticks"]
    assert doc["validation"]["nominal_bit_exact"]
    assert doc["validation"]["max_abs_error"] < 1e-10
    assert doc["dynamic_diagnostics"]["heat_cool"]["thermal_clipped"] > 0
    assert doc["dynamic_diagnostics"]["motoring"]["speed_clipped"] == 1
    assert doc["dynamic_diagnostics"]["braking"]["speed_clipped"] == 0


def test_residual_loss_requires_load_and_motoring_only():
    rows = [
        (j, torque, speed, 100.0, 1.0)
        for j, (torque, speed) in enumerate(
            [
                (95.0, 1.0),
                (0.0, 2.0),
                (-95.0, 2.0),
                (0.0, 0.0),
                (50.0, 0.0),
                (-50.0, -1.0),
                (95.0, 1.0),
            ]
        )
    ]
    y = d.reference(rows, True, d.anchors())
    assert y[0, 1] > 0 and y[5, 1] > 0 and np.all(y[1:5, 1] == 0)
    np.testing.assert_array_equal(y[0], y[6])
    assert y[2, 0] == -95
    assert np.all(y[:, 2] == 0)


def test_response_retains_motor_lag_without_duplicate_filtering():
    x = [(7, 50.0, 0.0, 100.0, 0.3)] * 100
    y = d.reference(x, False, d.anchors())
    np.testing.assert_allclose(
        y[:, 0], 50 * (1 - 0.7 ** np.arange(1, 101)), atol=1e-12, rtol=0
    )
    assert d.reference(x, True, d.anchors())[0, 0] < y[0, 0]
    assert d.reference([(7, 50.0, 0.0, 100.0, 1.0)], True, d.anchors())[0, 0] == 50.0


def test_cpp_replay_and_normalized_oracle():
    wsl = sys.platform == "win32" and os.environ.get("CADENCE_TEST_WSL") == "1"
    if not wsl and (sys.platform == "win32" or not shutil.which("g++")):
        pytest.skip("Linux C++20 or CADENCE_TEST_WSL=1")
    report = d.study(wsl)
    live = report["validation"]
    frozen = json.loads(d.REPORT.read_bytes())["validation"]
    assert live["nominal_bit_exact"] and live["max_abs_error"] < 1e-10
    assert (
        live["invalid_inputs_rejected"] == 5
        and live["isolation_exact"]
        and live["reset_exact"]
    )
    for profile in ("nominal", "dynamic"):
        assert live["response"][profile] == pytest.approx(
            frozen["response"][profile], abs=1e-10, rel=0
        )
    assert live["heat_cool"] == pytest.approx(frozen["heat_cool"], abs=1e-10, rel=0)
    assert live["speed_probe_nm"] == dict(motoring=65.0, braking=-100.0, reversal=65.0)
