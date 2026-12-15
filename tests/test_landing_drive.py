"""Check short-horizon torque correction and historical replay boundaries."""

import json
from pathlib import Path
import shutil
import sys

import numpy as np
import pytest

from tools import landing_drive as rig


def document():
    return json.loads(rig.REPORT.read_bytes())


def test_heldout_disjoint_from_calibration():
    d = document()
    training = rig.training()
    assert len(training) == d["training"]["n"] == 128
    assert not set(rig.RISES) & {tag["rise_ms"] for tag, *_ in training}
    assert not set(rig.SHAPES.values()) & set(rig.reach.SHAPES.values())
    assert not {p[1] for p in rig.tide.POSTURES} & {
        tag["knee_rad"] for tag, *_ in training
    }
    rows = d["rows"]
    keys = [
        (r["pose"], r["shape"], r["rise_ms"], r["profile"], r["background"])
        for r in rows
    ]
    assert len(set(keys)) == len(rows) == 450
    for rise in rig.RISES:
        for shape, (a, b) in rig.SHAPES.items():
            seq = rig.reference(rise, shape)
            m = rise // 2
            np.testing.assert_allclose(seq[[m, m + 24], :, 0], [a, b], atol=1.0e-12)
            np.testing.assert_allclose(seq[[0, m, m + 24], :, 1:], 0, atol=1.0e-12)
            assert not seq[m + 86 :].any()


def test_bindings_and_paired_recalculation():
    d = document()
    assert rig.digest(rig.HEADER) == d["header_sha256"]
    assert rig.digest(Path(rig.__file__)) == d["source_sha256"]
    for name, sha in d["sources"].items():
        assert not Path(name).is_absolute()
        assert rig.digest(rig.ROOT / name) == sha
    assert d["summary"] == rig.summarize(d["rows"])
    for row in d["rows"]:
        if row["profile"] == "ideal":
            assert row["tide"] == row["landing"]
        for k in rig.ARMS:
            score = row[k]
            assert score["max_step_nm"] <= 0.600001
            assert all(
                a <= b + 1.0e-6
                for a, b in zip(score["feedforward_peak_nm"], d["caps_nm"], strict=True)
            )
            assert score["pd_clipped"] == score["motor_clipped"] == 0
    paired = d["summary"]["nonideal"]
    diff = paired["landing_vs_tide"]
    assert diff["tracking_rmse_mrad"]["lower"] == 345
    assert diff["tracking_rmse_mrad"]["higher"] == 15
    assert diff["installed_rmse_mrad"]["lower"] == 360
    assert diff["delivered_reset_step_nm"]["higher"] == 360
    assert paired["landing"]["cap_joint_ticks"] > paired["tide"]["cap_joint_ticks"]
    assert paired["landing"]["effort_rms_nm"] < paired["tide"]["effort_rms_nm"]
    assert d["timing"]["n"] == 4760


def test_historical_policy_and_installation_clocks():
    if not rig.HIST.exists() or not rig.CAPTURE.exists():
        pytest.skip("requires historical simulation archives")
    signals, transport, paths = rig.history()
    assert paths == document()["history"]
    for i, delay in enumerate(transport):
        rx = rig.tide.span.received(delay)
        assert np.max(np.diff(rx)) > 1 and np.any(np.diff(rx) == 0)
        regular = signals[i, "periodic_policy"]
        queued = signals[i, "queued_policy"]
        assert regular.shape == queued.shape == (500, 4)
        assert queued[:, 0].mean() > regular[:, 0].mean()
        for values in (regular, queued):
            assert np.abs(values[:, 1:]).max() == pytest.approx(0.18)
            assert not values[0, 1:].any()


@pytest.mark.skipif(
    not sys.platform.startswith("linux") or shutil.which("g++") is None,
    reason="requires Linux C++20 probe",
)
def test_cpp_guards_and_exact_native_counterfactual():
    d = document()
    model = rig.tide.previous()["geometry"]
    with rig.engine() as dll:
        rows = list(rig.heldout(d["geometry"], [np.full(500, 4), np.full(500, 4)]))
        fixed = [
            r
            for r in rows
            if r[0]["background"] == "stationary" and r[0]["profile"] != "jitter"
        ]
        blank = {(i, "stationary"): np.zeros((500, 4)) for i in range(2)}
        data = rig.pack(model, fixed, rig.SHAPES, blank)
        ticks = np.zeros(119)
        assert dll.guards(data[0], ticks, 1) == 0
        candidate = rig.run(dll, "landing", data)
        baseline = rig.run(dll, "background", data)
    offset = 0
    expected = [
        r
        for r in d["rows"]
        if r["background"] == "stationary" and r["profile"] != "jitter"
    ]
    for row, job in zip(expected, fixed, strict=True):
        tag, _, _, target, delay = job
        segment = slice(offset, offset + len(target))
        offset += len(target)
        actual = rig.tide.evaluate(
            candidate[segment],
            baseline[segment],
            target,
            tag,
            rig.tide.span.received(delay),
            model["kd"],
        )
        for k, v in actual.items():
            assert row["landing"][k] == pytest.approx(v, abs=1.0e-8)
