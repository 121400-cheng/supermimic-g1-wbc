"""Verify Confluence receiver, signed envelopes and public paired evidence."""

import json
import shutil
import subprocess
import sys

import numpy as np
import pytest

from tools import confluence_drive as c
from tools import bridge_drive as d, pulse_drive as p

NATIVE = pytest.mark.skipif(
    sys.platform != "linux" or not shutil.which("g++"), reason="Linux C++20 fixture"
)


def test_pairing_and_recomputed_archive():
    doc = json.loads(c.REPORT.read_bytes())
    assert c.verify(doc)
    assert not doc["default_enabled"]
    assert set(c.RISES).isdisjoint(p.RISES + p.accord.RISES)
    assert set(c.NEW).isdisjoint(d.GROUPS)
    assert len(doc["training"]["history"]) == 71
    assert sum(len(r["rows"]) for r in doc["panels"].values()) == 1500
    for lag in c.LAGS:
        s = doc["panels"][f"historical_{lag}ms"]["summary"]["all"]
        assert (
            s["forecast"][d.KEYS[5]] < s["relief"][d.KEYS[5]] < s["bridge"][d.KEYS[5]]
        )
        assert s["forecast"]["worst_step_nm"] == 4.0
    doc["panels"]["new_8ms"]["rows"][0]["seed"] += 1
    with pytest.raises(ValueError, match="seed alignment"):
        c.verify(doc)


def test_loss_and_input_tampering():
    doc = json.loads(c.REPORT.read_bytes())
    doc["training"]["history"][2]["loss"] += 0.1
    with pytest.raises(ValueError, match="Invalid calibration"):
        c.verify(doc)
    doc["sources"].pop("tools/confluence_drive/link.hpp")
    with pytest.raises(ValueError, match="Changed input"):
        c.verify(doc)


@NATIVE
def test_forecast_commit_clipping_faults_and_constant_rate(tmp_path):
    # Use the same test body on the new class to exercise all original
    # invalid-timestamp guards, mirrored legs and unobserved planning.
    probe = (
        d.HEADER.with_name("probe.cpp")
        .read_text()
        .replace("using bridge::", "using confluence::")
    )
    source = tmp_path / "fault.cpp"
    source.write_text(probe)
    for path in [source, c.HEADER.with_name("check.cpp")]:
        exe = tmp_path / path.stem
        subprocess.run(
            [
                "g++",
                "-std=c++20",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-Wpedantic",
                "-O2",
                "-I",
                c.HEADER.parent,
                path,
                "-o",
                exe,
            ],
            check=True,
            timeout=120,
        )
        subprocess.run([exe], check=True, timeout=15)


@NATIVE
def test_public_stationary_replay_and_future_packets():
    # Stationary jobs require neither raw rollout logs nor private models.
    doc = json.loads(c.REPORT.read_bytes())
    geom = json.loads(p.REPORT.read_bytes())["geometry"]
    jobs = [job for job in c.new_cases(geom) if job[0]["background"] == "stationary"]
    traces = {(i, "stationary"): np.zeros((500, 4)) for i in range(2)}
    assert len(jobs) == 40 and len({x[0]["seed"] for x in jobs}) == 40

    def pack(entries):
        return p.old.pack(p.tide.previous()["geometry"], entries, p.SHAPES, traces)

    with c.engine() as lib:
        tag, cfg, g, ref, delay = jobs[0]
        cut = tag["preload"] + 40
        alter = delay.copy()
        alter[cut:] = 4
        a, b = np.split(
            p.run(lib, "pulse", pack([jobs[0], (tag, cfg, g, ref, alter)])), 2
        )
        assert np.array_equal(a[:cut], b[:cut])
        assert not np.array_equal(a[cut:, 11], b[cut:, 11])
        payload = pack(jobs)
        base = p.run(lib, "background", payload)
        for lag in c.LAGS:
            lib.latency(lag // 2)
            result = p.run(lib, "pulse", payload)
            table = [
                r
                for r in doc["panels"][f"new_{lag}ms"]["rows"]
                if r["background"] == "stationary"
            ]
            offset = 0
            for (tag, _, _, ref, delay), row in zip(jobs, table, strict=True):
                sl = slice(offset, offset + len(ref))
                offset += len(ref)
                x = result[sl]
                assert tag["seed"] == row["seed"]
                seq = np.arange(len(delay))
                arrivals = seq + delay
                keep = arrivals < len(seq)
                received = np.zeros_like(seq)
                np.maximum.at(received, arrivals[keep], seq[keep])
                installed = np.maximum.accumulate(received)
                assert np.array_equal(x[:, 11], installed)
                metrics = d.compare_case(x, base[sl], tag, ref, delay)
                for k in d.KEYS:
                    assert metrics[k] == pytest.approx(
                        row["forecast"][k], rel=0, abs=1.0e-8
                    )
                diff = np.abs(np.diff(x[:, 12:15], axis=0))
                assert (
                    int((diff > 2.000001).sum())
                    == row["forecast"]["above_2_joint_ticks"]
                )
            assert offset == len(result)


def test_shadow_prefix_and_censored_horizon():
    from tools import confluence_drive_shadow as shadow

    shadow.verify(json.loads(shadow.REPORT.read_bytes()))
    # Same sequence through a prolonged hold. Changing future permission
    # must not affect the alert computed at the last repeated receipt.
    rx = np.array([0, 1, 2, 2, 2, 5, 6])
    permit = np.array([[0, k, 0] for k in (3.0, 4.0, 3.4, 3.4, 3.4, 1.5, 1.0)])
    first = shadow.shadow(rx, permit, permit, 0, 20)
    permit[5:, 1] = -2.0
    other = shadow.shadow(rx, permit, permit, 0, 20)
    assert first[4, 1]
    assert np.array_equal(first[:5], other[:5])
    assert not first[:3].any()
    assert not shadow.shadow(rx, permit, permit, 0, 2).any()
