"""Check short-horizon torque correction and historical replay boundaries."""

import json
from pathlib import Path
import shutil
import sys

import numpy as np
import pytest

from tools import pact_drive as rig


def document():
    return json.loads(rig.REPORT.read_bytes())


def test_heldout_disjoint_from_calibration():
    d = document()
    training = [
        r["rise_ms"]
        for r in json.loads(rig.prior.REPORT.read_bytes())["rows"]
        if r["rise_ms"] != 70
        and r["profile"] in ("loaded", "burst", "jitter", "nominal")
        and r["background"] != "periodic_policy"
    ]
    assert len(training) == d["training"]["n"] == 160
    assert not set(rig.RISES) & set(training)
    assert not set(rig.SHAPES.values()) & set(rig.prior.SHAPES.values())
    assert not set(rig.POSTURES) & set(rig.prior.POSTURES)
    assert not set(rig.ROUTES) & set(rig.prior.ROUTES)
    assert (
        d["training"]["selected"]
        == min(d["training"]["history"], key=lambda t: t["loss"])["p"]
    )
    assert d["training"]["frozen"]["n"] == 160
    selected = min(d["training"]["history"], key=lambda r: r["loss"])
    frozen = d["training"]["frozen"]["pact"]
    assert selected["installed"] == pytest.approx(
        frozen["installed_rmse_mrad"], abs=1e-8
    )
    assert selected["sender"] == pytest.approx(frozen["tracking_rmse_mrad"], abs=1e-8)
    rows = d["rows"]
    keys = [
        (r["pose"], r["shape"], r["rise_ms"], r["profile"], r["background"])
        for r in rows
    ]
    assert len(set(keys)) == len(rows) == 630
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
            if k not in ("sender", "send", "pact"):
                assert score["sender_reduced_joint_ticks"] == 0
            if k in ("landing", "sender"):
                assert not score["reduced_joint_ticks"]
    paired = d["summary"]["nonideal"]
    assert paired["n"] == 540
    assert paired["pact"]["reduced_joint_ticks"] > 0
    assert paired["pact"]["held_reduced_joint_ticks"] > 0
    assert paired["pact"]["above_950_joint_ticks"] > 0
    assert d["summary"]["jitter"]["held_ticks"] > 0
    assert d["summary"]["burst"]["max_age_ms"] == 24
    assert all(d["timing"][k]["n"] == 6000 for k in ("sender", "receiver"))
    assert paired["pact"]["sender_reduced_joint_ticks"] > 0
    for baseline in ("landing", "strata"):
        assert paired["pact_vs_" + baseline]["installed_rmse_mrad"]["higher"] > 0
        assert (
            paired["pact"]["delivered_max_step_nm"]
            < paired[baseline]["delivered_max_step_nm"]
        )


def test_holds_and_load_reveal_tradeoffs():
    doc = document()
    metrics = doc["summary"]
    nonideal = metrics["nonideal"]
    # Report the loss of accuracy on installed targets, even though sender
    # tracking, the heavy profile and aggregate torque peaks improve.
    for key in ("tracking_rmse_mrad", "above_950_joint_ticks", "above_600_joint_ticks"):
        assert nonideal["pact"][key] < nonideal["strata"][key]
    for key in ("installed_rmse_mrad", "installed_return_rmse_mrad"):
        assert nonideal["pact"][key] > nonideal["strata"][key]
    loaded = metrics["loaded"]
    assert (
        loaded["pact"]["installed_rmse_mrad"] < loaded["strata"]["installed_rmse_mrad"]
    )
    for arm in ("landing", "strata", "listen"):
        assert nonideal["pact_vs_" + arm]["installed_rmse_mrad"]["lower"] > 0
        assert nonideal["pact_vs_" + arm]["installed_rmse_mrad"]["higher"] > 0
    assert (
        metrics["burst"]["pact"]["above_950_joint_ticks"]
        > metrics["burst"]["strata"]["above_950_joint_ticks"]
    )
    assert nonideal["pact_vs_strata"]["delivered_max_step_nm"]["worst_delta"] > 1.0
    assert (
        nonideal["pact"]["sender_veto_joint_ticks"]
        == nonideal["pact"]["veto_joint_ticks"]
        == 0
    )
    assert all(
        r["pact"]["release_lead_ms"] == 2
        for r in doc["rows"]
        if r["profile"] != "ideal"
    )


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
        raw = rig.run(dll, "pact", payload)
        base = rig.run(dll, "background", payload)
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
        score = row["pact"]
        assert got == pytest.approx(score["installed_rmse_mrad"], abs=1e-8)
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
from tools import pact_drive as rig
import json
import numpy as np

doc=json.loads(rig.REPORT.read_bytes())
traces,links,sources=rig.history()
assert sources==doc["history"]
jobs=list(rig.heldout(doc["geometry"],links))
payload=rig.old.pack(rig.tide.previous()["geometry"],jobs,rig.SHAPES,traces)
with rig.engine(tune=False) as native:
    rows=rig.evaluate(jobs,payload,native)
assert len(rows)==len(doc["rows"])==630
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
