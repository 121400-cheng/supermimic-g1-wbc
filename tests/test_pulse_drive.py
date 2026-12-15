"""Check local servo feedback, installed phase, and actuator timing."""

import json
from pathlib import Path
import shutil
import sys

import numpy as np
import pytest

from tools import pulse_drive as rig


def document():
    return json.loads(rig.REPORT.read_bytes())


def test_heldout_disjoint_from_calibration():
    d = document()
    training = [
        r["rise_ms"]
        for r in json.loads(rig.accord.REPORT.read_bytes())["rows"]
        if r["rise_ms"] == 68
        and r["profile"] in ("loaded", "burst", "jitter", "dynamic", "mixed")
        and r["background"] != "stationary"
    ]
    assert len(training) == d["training"]["n"] == 100
    assert not set(rig.RISES) & set(training)
    assert not set(rig.SHAPES.values()) & set(rig.accord.SHAPES.values())
    assert not set(rig.POSTURES) & set(rig.accord.POSTURES)
    assert not set(rig.ROUTES) & set(rig.accord.ROUTES)
    assert (
        d["training"]["selected"]
        == min(d["training"]["history"], key=lambda t: t["loss"])["p"]
    )
    assert d["training"]["frozen"]["n"] == 100
    selected = min(d["training"]["history"], key=lambda r: r["loss"])
    frozen = d["training"]["frozen"]["pulse"]
    assert selected["installed"] == pytest.approx(
        frozen["installed_rmse_mrad"], abs=1e-8
    )
    assert selected["sender"] == pytest.approx(frozen["tracking_rmse_mrad"], abs=1e-8)
    for key, measurement in (
        ("full", "servo_rmse_mrad"),
        ("phase", "installed_abs_phase_ms"),
        ("early_full", "servo_first_160_ms_mrad"),
        ("knee", "servo_first_knee_mrad"),
    ):
        assert selected[key] == pytest.approx(frozen[measurement], abs=1e-8)
    rows = d["rows"]
    keys = [
        (r["pose"], r["shape"], r["rise_ms"], r["profile"], r["background"])
        for r in rows
    ]
    assert len(set(keys)) == len(rows) == 420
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
            assert all(row[name] == row["landing"] for name in rig.ARMS)
        for k in rig.ARMS:
            score = row[k]
            assert score["max_step_nm"] <= 0.600001
            assert all(
                a <= b + 1.0e-6
                for a, b in zip(
                    score["feedforward_peak_nm"],
                    d["sender_caps_nm"],
                    strict=True,
                )
            )
            assert score["pd_clipped"] == score["motor_clipped"] == 0
            assert all(
                a <= b + 1e-6
                for a, b in zip(
                    score["delivered_peak_nm"],
                    score["feedforward_peak_nm"],
                    strict=True,
                )
            )
            if k not in ("pact", "send", "accord", "pulse", "unobserved"):
                assert score["sender_reduced_joint_ticks"] == 0
            if k in ("landing",):
                assert not score["reduced_joint_ticks"]
    paired = d["summary"]["nonideal"]
    assert paired["n"] == 360
    assert paired["pulse"]["reduced_joint_ticks"] > 0
    assert paired["pulse"]["held_reduced_joint_ticks"] > 0
    assert paired["pulse"]["above_950_joint_ticks"] > 0
    assert d["summary"]["jitter"]["held_ticks"] > 0
    assert d["summary"]["burst"]["max_age_ms"] == 24
    assert all(d["timing"][k]["n"] == 6000 for k in ("sender", "receiver"))
    assert paired["pulse"]["sender_reduced_joint_ticks"] > 0
    for baseline in (
        "landing",
        "strata",
        "pact",
        "listen",
        "send",
        "accord",
        "unobserved",
    ):
        for key in (
            "installed_rmse_mrad",
            "servo_rmse_mrad",
            "servo_first_160_ms_mrad",
            "servo_first_knee_mrad",
            "installed_abs_phase_ms",
            "delivered_max_step_nm",
        ):
            delta = paired["pulse_vs_" + baseline][key]
            assert delta["higher"] + delta["lower"] <= paired["n"]
            assert delta["mean"] == pytest.approx(
                paired["pulse"][key] - paired[baseline][key]
            )


def test_phase_sign_fractional_lag_and_estimator():
    t = np.arange(200)
    reference = np.maximum(0, 1.0 - ((t - 100) / 20.0) ** 2) ** 3
    for shift in (-9.4, -4, 0.0, 0.35, 6.1, 12):
        motion = 0.7 * np.maximum(0, 1.0 - ((t - 100 - shift) / 20.0) ** 2) ** 3
        assert rig.phase_ms(motion, reference) == pytest.approx(2 * shift, abs=0.005)
    doc = document()
    nonideal = doc["summary"]["nonideal"]
    assert nonideal["pulse_vs_unobserved"]["installed_rmse_mrad"]["higher"] > 0
    assert nonideal["pulse_vs_unobserved"]["installed_rmse_mrad"]["lower"] > 0
    assert nonideal["pulse"]["above_950_joint_ticks"] > 0
    assert (
        nonideal["pulse"]["sender_veto_joint_ticks"]
        == nonideal["pulse"]["veto_joint_ticks"]
        == 0
    )
    assert len(doc["training"]["selected"]) == 27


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
def test_cpp_guards_and_native_receiver_replay():
    d = document()
    model = rig.tide.previous()["geometry"]
    with rig.engine() as dll:
        samples = np.empty(240)
        assert dll.guards(samples, 1) == 0
        jobs = [
            r
            for r in rig.heldout(d["geometry"], [np.full(500, 4)] * 2)
            if r[0]["background"] == "stationary" and r[0]["profile"] != "jitter"
        ]
        signals = {(i, "stationary"): np.zeros((500, 4)) for i in range(2)}
        payload = rig.old.pack(model, jobs, rig.SHAPES, signals)
        raw = rig.run(dll, "pulse", payload)
        base = rig.run(dll, "background", payload)
        # A rotating joint trajectory excites the local servo deadband. Alter
        # command and transport history strictly after the prefix, holding
        # the announced plan fixed. Previously installed torques cannot change.
        tag, cfg, g, trajectory, delay = next(
            item
            for item in jobs
            if item[0]["profile"] == "mixed" and item[0]["shape"] == "high"
        )
        n = len(delay)
        t = np.arange(n)
        bg = 0.14 * np.sin(0.032 * t[:, None] + np.arange(3))
        split = tag["preload"] + 33

        def trace(schedule, background, arm):
            signals = {
                (tag["pose"], tag["background"]): np.column_stack((0.0 * t, background))
            }
            job = (tag, cfg, g, trajectory, schedule)
            return rig.run(dll, arm, rig.old.pack(model, [job], rig.SHAPES, signals))

        first = trace(delay, bg, "pulse")
        changed = trace(
            np.where(t >= split, 12, delay),
            np.where(t[:, None] >= split, -bg, bg),
            "pulse",
        )
        np.testing.assert_array_equal(first[:split], changed[:split])
        assert not np.array_equal(first[split:, 12:15], changed[split:, 12:15])
        free = trace(delay, bg, "unobserved")
        assert not np.array_equal(first[:, 12:15], free[:, 12:15])
        rx = first[:-1, 11].astype(int)
        expected = first[1:, 0:9:3] - bg[rx] - trajectory[rx, :, 0].astype(np.float32)
        np.testing.assert_allclose(first[:-1, 20:23], expected, rtol=0, atol=1e-10)
    expected = [
        r
        for r in d["rows"]
        if r["background"] == "stationary" and r["profile"] != "jitter"
    ]
    offset = 0
    distinct_holds = 0
    for row, job in zip(expected, jobs, strict=True):
        tag, _, _, target, delay = job
        region = slice(offset, offset + len(target))
        offset += len(target)
        # Independent latest-arrival reconstruction. Do not use the fixture's
        # helper for the primary metric or infer receipt timing from the step.
        sent = np.arange(len(delay))
        rx = np.array([np.max(sent[sent + delay <= i], initial=0) for i in sent])
        data = raw[region]
        np.testing.assert_array_equal(rx, data[:, 11])
        delivered = data[:, 12:15]
        sender = data[:, 1:9:3]
        authority = data[:, 16:19]
        assert np.all(abs(sender) <= abs(authority))
        assert np.all(sender * authority >= 0.0)
        packet = sender[rx]
        assert np.all(abs(delivered) <= abs(authority[rx]))
        assert np.all(np.abs(delivered) <= np.abs(packet))
        assert np.all(packet * delivered >= 0)
        if tag["profile"] == "ideal":
            np.testing.assert_array_equal(delivered, packet)
        active = (rx >= tag["preload"]) & (rx < len(target) - 101)
        err = data[:, 0:9:3] - base[region, 0:9:3] - target[rx, :, 0]
        got = 1000 * np.sqrt(np.mean(err[active] ** 2))
        score = row["pulse"]
        assert got == pytest.approx(score["installed_rmse_mrad"], abs=1e-8)
        # Post-step response against the exact float32 setpoint of the
        # received packet. Independent of the reported error columns.
        idx = np.flatnonzero(active)
        actual = data[idx + 1, 0:9:3]
        observed = target[rx[idx], :, 0].astype(np.float32)
        errors = actual - observed
        np.testing.assert_allclose(data[idx, 20:23], errors, rtol=0, atol=1.0e-10)
        for key, values in (
            ("servo_rmse_mrad", errors),
            ("servo_first_160_ms_mrad", errors[:80]),
            ("servo_first_knee_mrad", errors[:80, 1]),
            ("servo_knee_rmse_mrad", errors[:, 1]),
        ):
            assert score[key] == pytest.approx(
                1000.0 * np.sqrt(np.mean(values**2)), abs=1.0e-8
            )
        desired = target[rx, 1, 0]
        motion = data[:, 3] - base[region, 3]
        # Minimize shifted squared error directly, without cross-correlation.
        errors = [
            np.dot(e, e) for e in (motion - np.roll(desired, j) for j in range(-15, 16))
        ]
        k = int(np.argmin(errors))
        lag = 2.0 * (k - 15)
        if 0 < k < 30:
            a, b, c = errors[k - 1 : k + 2]
            lag += (a - c) / (a + c - 2 * b)
        assert abs(lag) == pytest.approx(score["installed_abs_phase_ms"], abs=1.0e-8)
        plateau = np.flatnonzero(abs(desired - desired.max()) <= 1e-10)
        peak = 2 * np.argmax(motion) - plateau[0] - plateau[-1]
        assert abs(peak) == score["installed_knee_abs_lag_ms"]
        change = np.abs(np.diff(delivered, axis=0)).max(axis=1)
        assert change.max() == pytest.approx(score["delivered_max_step_nm"])
        assert (
            int((np.abs(np.diff(delivered, axis=0)) > 0.950001).sum())
            == score["above_950_joint_ticks"]
        )
        assert (
            int((np.abs(np.diff(delivered, axis=0)) > 0.600001).sum())
            == score["above_600_joint_ticks"]
        )
        assert np.max(abs(np.diff(authority[rx], axis=0))) == pytest.approx(
            score["raw_delivery_step_nm"]
        )
        assert np.max(abs(np.diff(packet, axis=0))) == pytest.approx(
            score["transit_step_nm"]
        )
        distinct_holds += int(((np.diff(rx) == 0) & (change > 1e-6)).sum())
    assert distinct_holds > 0


@pytest.mark.skipif(
    not sys.platform.startswith("linux") or shutil.which("g++") is None,
    reason="requires the Linux native library",
)
def test_clean_process_replays_production_without_calibration():
    """Prevent accidental sharing of mutable calibration data across DSOs."""
    import subprocess

    if (
        not (rig.HIST / "summary.json").exists()
        or not (rig.CAPTURE / "index.json").exists()
    ):
        pytest.skip("raw simulation archives not installed")
    pytest.importorskip("mujoco")
    # Deliberately use another interpreter. It must never compile or load
    # the calibration library, even if this pytest worker previously did.
    probe = """
from tools import pulse_drive as rig
import json
import numpy as np

doc=json.loads(rig.REPORT.read_bytes())
traces,links,sources=rig.history()
assert sources==doc["history"]
jobs=list(rig.heldout(doc["geometry"],links))
payload=rig.old.pack(rig.tide.previous()["geometry"],jobs,rig.SHAPES,traces)
with rig.engine(tune=False) as native:
    rows=rig.evaluate(jobs,payload,native)
assert len(rows)==len(doc["rows"])==420
for idx,(got,expected) in enumerate(zip(rows,doc["rows"],strict=True)):
    for k in got.keys()-set(rig.ARMS):
        assert got[k]==expected[k], (idx,k)
    for arm in rig.ARMS:
        assert got[arm].keys()==expected[arm].keys()
        for k,value in got[arm].items():
            if not np.allclose(value,expected[arm][k],rtol=0,atol=1.e-8):
                raise AssertionError((idx,arm,k,value,expected[arm][k]))
"""
    subprocess.run(
        [sys.executable, "-B", "-c", probe], check=True, cwd=rig.ROOT, timeout=240
    )
