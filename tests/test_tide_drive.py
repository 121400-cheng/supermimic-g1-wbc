"""Tide calibration boundaries, fresh two-knot verification and post hoc control."""

from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
import hashlib
import json
import shutil
import sys
from importlib.util import find_spec

import numpy as np
import pytest

from tools import tide_drive as t
from tools import tide_drive_fit as fit
from tools import tide_drive_switch as switch


def document():
    return json.loads(t.REPORT.read_bytes())


def test_two_knot_kinematics_and_exact_terminal():
    for rise in t.RISES:
        for key, (a, b) in t.SHAPES.items():
            target = t.trajectory(rise, key)
            i, j, k = rise // 2, rise // 2 + 24, rise // 2 + 86
            np.testing.assert_allclose(target[[i, j], :, 0], [a, b], atol=1.0e-12)
            np.testing.assert_allclose(target[[0, i, j, k], :, 1:], 0.0, atol=1.0e-12)
            assert not target[k:].any() and len(target) == k + 101
            diff = (target[2:, :, 0] - target[:-2, :, 0]) / 0.004
            np.testing.assert_allclose(diff, target[1:-1, :, 1], atol=0.016, rtol=0)
    with pytest.raises(ValueError):
        t.trajectory(49, "minor")


def test_separate_validation_profile_space_and_paired_motion():
    report = document()
    train = list(t.historical(t.previous()))
    fresh = list(t.holdout(report["geometry"]))
    assert len(train) == 132 and len(fresh) == 288
    for field in ("profile", "shape", "knee_rad", "rise_ms"):
        assert not {r[0][field] for r in train} & {r[0][field] for r in fresh}
    assert (
        len(
            {
                (
                    r[0]["knee_rad"],
                    r[0]["profile"],
                    r[0]["shape"],
                    r[0]["rise_ms"],
                    r[0]["background"],
                )
                for r in fresh
            }
        )
        == 288
    )
    for a, b in zip(fresh[::2], fresh[1::2], strict=True):
        assert (a[0]["preload"], b[0]["preload"]) == (0, 140)
        np.testing.assert_array_equal(a[3], b[3][140:])
        assert not b[3][:140].any()
    bad = fresh[0][:-1] + (np.array([0]),)
    with pytest.raises(ValueError, match="Malformed"):
        t.pack(t.previous()["geometry"], [bad])


def test_end_of_return_and_skipped_packets_are_measured_separately():
    target = t.trajectory(58, "minor")
    n = len(target)
    end = n - 101
    data = np.zeros((n, 12))
    data[end - 3 : end, 1] = [0.5, 0.3, 0.05]
    rx = np.arange(n)
    rx[end - 2 : end] = end - 3
    score = t.evaluate(
        data,
        np.zeros_like(data),
        target,
        dict(rise_ms=58, transition_ms=48),
        rx,
        [1.0, 1.0, 1.0],
    )
    assert score["reset_step_nm"] == 0.05
    assert score["delivered_reset_step_nm"] == 0.5
    data[end, 1] = 0.032
    with pytest.raises(ValueError, match="reset"):
        t.evaluate(
            data,
            np.zeros_like(data),
            target,
            dict(rise_ms=58, transition_ms=48),
            rx,
            [1.0, 1.0, 1.0],
        )


def test_report_bindings_and_regressions():
    doc = document()
    for path, digest in doc["sources"].items():
        if not path.startswith("runs/"):
            assert t.digest(t.ROOT / path) == digest
    assert doc["summary"] == t.summarize(doc["rows"])
    assert doc["header_sha256"] == t.digest(t.HEADER)
    assert doc["caps_nm"] == [4, 4, 3] and doc["slew_nm"] == 0.6
    for name, n in (
        ("development", 132),
        ("holdout", 288),
        ("small", 96),
        ("moving", 144),
    ):
        stat = doc["summary"][name]
        assert stat["n"] == n
        for arm in t.MODES:
            assert not stat[arm]["motor_clipped"] and not stat[arm]["pd_clipped"]
            assert stat[arm]["worst_max_step_nm"] <= 0.600001
    fresh = doc["summary"]["holdout"]
    assert fresh["tide_vs_span"]["reset_step_nm"]["lower"] == 288
    assert (
        fresh["tide"]["delivered_reset_step_nm"]
        < fresh["span"]["delivered_reset_step_nm"]
    )
    assert fresh["tide"]["high_joint_ticks"] > fresh["span"]["high_joint_ticks"]
    assert fresh["tide"]["after_rmse_mrad"] < fresh["span"]["after_rmse_mrad"]
    for group in ("small", "moving"):
        s = doc["summary"][group]
        assert s["span"]["tracking_rmse_mrad"] < s["tide"]["tracking_rmse_mrad"]


def test_post_hoc_labels_and_match():
    study = json.loads(switch.REPORT.read_bytes())
    assert study["promote"] is False and "Post hoc" in study["scope"]
    assert study["drive_sha256"] == t.digest(t.REPORT)
    assert study["source_sha256"] == t.digest(Path(switch.__file__))
    for name, sha in study["variants"].items():
        assert hashlib.sha256(switch.variant(name).encode()).hexdigest() == sha
    assert switch.stats(study["rows"]) == study["summary"]
    fresh = [r for r in document()["rows"] if r["split"] == "holdout"]
    for a, b in zip(fresh, study["rows"], strict=True):
        for arm in ("span", "tide"):
            assert all(a[arm][k] == v for k, v in b[arm].items())
        if b["background"] == "stationary":
            assert b["tide"] == b["switch"]


@pytest.mark.skipif(
    sys.platform != "linux" or not shutil.which("g++"), reason="Native Linux C++20"
)
def test_train_and_closed_fixture_reproduction():
    doc = document()
    # GCC can resolve the tuning copy of tide::gains to the read-only symbol
    # in a previously loaded replay library. A spawned interpreter loads only
    # the mutable calibration build. Keep the frozen replay in this process.
    with ProcessPoolExecutor(max_workers=1, mp_context=get_context("spawn")) as pool:
        assert pool.submit(fit.search).result() == doc["gains"]
    rows = t.native(t.previous(), doc["geometry"])
    for a, b in zip(rows, doc["rows"], strict=True):
        for mode in t.MODES:
            for k, v in a[mode].items():
                assert v == pytest.approx(b[mode][k], abs=1.0e-9, rel=0)


@pytest.mark.skipif(
    sys.platform != "linux" or not shutil.which("g++"), reason="Native Linux C++20"
)
def test_future_packets_and_second_knot_do_not_affect_prefix():
    doc = document()
    model = t.previous()["geometry"]
    job = next(
        j
        for j in t.holdout(doc["geometry"])
        if j[0]["background"] == "moving" and j[0]["shape"] == "minor"
    )
    tag, settings, geometry, ref, delays = job
    cut = tag["preload"] + tag["rise_ms"] // 2 + 1
    changed = ref.copy()
    changed[cut:] *= 0.5
    zero = delays.copy()
    zero[cut:] = 0
    packed = t.pack(model, [job, (tag, settings, geometry, changed, zero)])
    with t.engine() as dll:
        original, alternate = np.split(t.simulate(dll, "tide", packed), 2)
    assert original[:cut].tobytes() == alternate[:cut].tobytes()
    assert not np.array_equal(original[cut:, 1:9:3], alternate[cut:, 1:9:3])


@pytest.mark.skipif(
    not find_spec("mujoco") or not t.arc.SCENE.exists() or not t.arc.META.exists(),
    reason="Historical model extraction optional",
)
def test_posture_reproduction():
    doc = document()
    if __import__("mujoco").__version__ != doc["mujoco"]:
        pytest.skip("Required archived MuJoCo version")
    np.testing.assert_allclose(t.held_geometry(), doc["geometry"], atol=1.0e-8, rtol=0)
