"""Causality, held-route isolation, and independent controller/drive response."""

import json
import os
import shutil
import sys

import numpy as np
import pytest

from tools import foresight_drive as fd


def test_evidence_training_and_native_identity():
    d = json.loads(fd.REPORT.read_bytes())
    for key, path in [
        ("source", fd.ROOT / "tools/foresight_drive.py"),
        ("header", fd.HEADER),
        ("probe", fd.PROBE),
        ("weights", fd.WEIGHTS),
        ("dynamic", fd.ROOT / "tools/cadence_rt/dynamic.hpp"),
    ]:
        assert d[key + "_sha256"] == fd.digest(path)
    training = d["training"]
    names = training["assigned_courses"]
    assert len(set.union(*(set(v) for v in names.values()))) == sum(
        map(len, names.values())
    )
    assert names["calibrate"] == ["gap217_offset-117"]
    assert all(s.split("_")[0] in {"gap261", "gap255", "h6"} for s in names["holdout"])
    assert d["parity"]["rows"] == sum(
        v["foot_ticks"] for v in training["errors"].values()
    )
    assert fd.export(np.array(d["weights"])) == fd.WEIGHTS.read_bytes()
    assert d["summary_sha256"] == fd.HISTORY
    assert d["parity"]["max_abs_error_rad"] < 1e-12
    assert d["parity"]["zero_delay_exact"] and d["parity"]["no_event_exact"]
    held = training["errors"]["holdout"]
    assert (
        held["foot_ticks"] == 8209
        and held["hybrid"]["rmse_mrad"] < held["constant_velocity"]["rmse_mrad"]
    )


def test_training_uses_future_joint_only_as_label():
    n = 160
    x = np.zeros((n, 116))
    x[:, 111] = 8
    x[:, 112] = 1
    x[:, 115] = 8
    x[:, 6] = 0.004 * np.arange(n)
    x[:, 18] = 2.0
    wall = np.zeros((n, 2), bool)
    wall[[39, 59], 1] = True
    [(inputs, y)] = fd.windows(x, wall)
    assert len(y) == 61
    np.testing.assert_allclose(y, 0, atol=1e-12)
    x[28, 6] += 0.04
    x[:, 113:115] = 0.92
    [(other, z)] = fd.windows(x, wall)
    assert np.array_equal(inputs[0], other[0])
    assert z[0, 0] == pytest.approx(0.04)
    x[28, 111] = 6
    x[55, 115] = 52
    x[77, 112] = 0
    [(a, b)] = fd.windows(x, wall)
    assert len(a) == len(b) == 57
    x[0, 5] = np.nan
    with pytest.raises(ValueError):
        list(fd.windows(x, wall))


def test_ridge_selection_blind_to_holdout():
    rng = np.random.default_rng(511)
    sets = {
        k: (rng.normal(size=(50, 9)), rng.normal(size=(50, 3)))
        for k in ("train", "calibrate", "holdout")
    }
    a, ma = fd.train(sets)
    sets["holdout"][1][:] = 20.0
    b, mb = fd.train(sets)
    assert np.array_equal(a, b) and ma["selection"] == mb["selection"]
    assert ma["errors"]["holdout"] != mb["errors"]["holdout"]
    assert np.max(np.abs(fd.predict(sets["holdout"][0], b))) <= 0.09


def test_capture_training_if_present():
    if not fd.INDEX.is_file():
        pytest.skip("Archived capture optional")
    d = json.loads(fd.REPORT.read_bytes())
    assert fd.digest(fd.INDEX) == d["capture_sha256"]
    sets, split = fd.data()
    w, t = fd.train(sets)
    assert fd.export(w) == fd.WEIGHTS.read_bytes()
    assert split["contributing_episodes"] == d["training"]["contributing_episodes"]
    for group, s in t["errors"].items():
        assert s["hybrid"]["rmse_mrad"] == pytest.approx(
            d["training"]["errors"][group]["hybrid"]["rmse_mrad"], abs=1e-10, rel=0.0
        )


def test_independent_phase_and_boundary_probe():
    wsl = sys.platform == "win32" and os.environ.get("FORESIGHT_TEST_WSL") == "1"
    if not wsl and (sys.platform == "win32" or not shutil.which("g++")):
        pytest.skip("Linux C++20 or FORESIGHT_TEST_WSL=1")
    d = json.loads(fd.REPORT.read_bytes())
    rng = np.random.default_rng(813)
    x = rng.normal(size=(2048, 9)).astype(np.float32).astype(np.float64)
    parity, stats = fd.native(x, np.array(d["weights"]), wsl)
    assert (
        parity["boundary_checks"]
        and parity["zero_delay_exact"]
        and parity["no_event_exact"]
    )
    for k in fd.CASES:
        for mode in fd.MODES:
            assert stats[k][mode] == pytest.approx(
                d["fixture"][k][mode], abs=1e-9, rel=0.0
            )
    assert stats["nominal_2hz"]["base"]["lag_ms"] - stats["zero_2hz"]["base"][
        "lag_ms"
    ] == pytest.approx(8.0, abs=0.001)
    assert stats["disturbed_2hz"]["residual"]["residual_ticks"] > 0
    assert stats["disturbed_2hz"]["base"]["pd_clipped"] > 0
