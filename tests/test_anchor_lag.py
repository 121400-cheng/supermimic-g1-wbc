"""Transport identification, sender-only guards and replay accounting."""

from pathlib import Path
import json
import sys
import shutil

import numpy as np
import pytest

from tools import anchor_lag as lag

native = pytest.mark.skipif(
    not sys.platform.startswith("linux") or shutil.which("g++") is None,
    reason="requires Linux C++20 probe",
)


def document():
    return json.loads(lag.REPORT.read_bytes())


def test_frozen_fit_and_replay_binding():
    doc = document()
    assert doc["header_sha256"] == lag.sha(lag.HEADER)
    assert doc["source_sha256"] == lag.sha(Path(lag.__file__))
    for p, h in doc["sources"].items():
        assert not p.startswith("/") and not Path(p).is_absolute()
        assert lag.sha(Path(p)) == h
    assert doc["summary_sha256"] == lag.replay.HISTORY
    assert doc["calibration"]["capture_sha256"] == lag.replay.CAPTURE
    assert doc["calibration"]["n"] == 6847
    if (lag.ROOT / "index.json").exists():
        check = lag.calibrate()
        assert check["cases"] == doc["calibration"]["cases"]
        assert check["template"] == doc["calibration"]["template"]
    if (lag.replay.ev.ROOT / "summary.json").exists():
        assert lag.sha(lag.replay.ev.ROOT / "summary.json") == doc["summary_sha256"]
        assert lag.sha(lag.replay.ev.ROOT / "matrix.json") == doc["matrix_sha256"]


def test_protocol_isolation_and_recomputed_event_metrics():
    doc = document()
    rows = doc["rows"]
    assert len(rows) == len({(r["actor"], r["case"], r["link"]) for r in rows}) == 90
    assert sum(r["original"] for r in rows) == doc["replay_matches"] == 60
    assert not set(doc["calibration"]["cases"]).intersection(r["case"] for r in rows)
    for key, g in doc["summary"].items():
        matching = [
            r
            for r in rows
            if r["link"] == key or key == ("archive" if r["original"] else "stress")
        ]
        assert g["episodes"] == len(matching)
        for k in (
            "ticks",
            "new_packets",
            "repeated_ticks",
            "eligible_sent",
            "adjusted_ticks",
            "policy_matched",
            "plan_starts",
            "plan_matched",
            "correction_packets_installed",
        ):
            assert sum(r[k] for r in matching) == g[k]
        assert (
            g["policy"]["n"]
            == g["policy_matched"]
            == g["policy_settled"]["n"] + g["policy_startup"]["n"]
        )
        assert g["plan"]["n"] == g["plan_matched"]
        assert g["packet"]["n"] == g["new_packets"]
        assert (
            g["correction_locked"]["n"]
            == g["correction"]["n"]
            == g["correction_packets_installed"]
        )
        for metric in ("policy", "plan"):
            for arm in ("fixed", "estimate"):
                n = g[metric]["n"]
                check = (
                    sum(
                        r[metric]["n"] * r[metric][arm]["mae_ms"]
                        for r in matching
                        if r[metric]["n"]
                    )
                    / n
                )
                assert g[metric][arm]["mae_ms"] == pytest.approx(check)
    for key in ("clean", "primary", "dynamic", "both"):
        assert doc["summary"][key]["adjusted_ticks"] == 0
    for key in ("jitter", "queue_jitter", "queue_late", "queue_slow"):
        p = doc["summary"][key]["policy"]
        assert p["fixed"]["mae_ms"] > p["estimate"]["mae_ms"]
    assert doc["summary"]["noise"]["adjusted_ticks"] > 0
    # A correct onset estimate need not predict individual installed packets.
    correction = doc["summary"]["jitter"]["correction_locked"]
    assert correction["estimate"]["mae_ms"] > correction["fixed"]["mae_ms"]


def test_packet_supersession_and_frozen_plan_budget():
    n = 8
    x = np.zeros((n, 116))
    y = np.arange(8, 16, 0.1)[:n]
    data = dict(
        policy_seq=np.array([1, 1, 1, 1, 2, 2, 2, 2]),
        applied_seq=np.array([0, 0, 1, 1, 1, 1, 2, 2]),
        packet_seq=np.array([0, 0, 2, 2, 4, 4, 6, 7]),
        stop=np.zeros(n),
        sensor_age_us=np.zeros(n),
        action_age_us=np.zeros(n),
        applied_age_us=np.array([0, 0, 2, 4, 2, 4, 2, 2]) * 1000,
    )
    data["send_age_us"] = data["applied_age_us"].copy()
    diag = dict(
        phase=np.zeros(n),
        tick=np.arange(n),
        seq=data["policy_seq"],
        trigger=np.array([-1, 0, -1, -1, -1, -1, -1, -1]),
        skip=np.zeros(n),
        stage=np.ones(n),
        ff=np.zeros(n),
        bias=np.ones(n),
    )
    diag["bias"][0] = 0
    info, v = lag.analyse(x, y, 8.0, data, diag)
    assert info["policy_matched"] == 2 and info["exact_policy_packet"] == 0
    assert info["new_packets"] == 4 and info["repeated_ticks"] == 2
    assert v["policy"][:, 0].tolist() == [4, 4]
    assert v["packet"][:, 0].tolist() == [2, 2, 2, 2]
    assert v["correction_locked"][:, 2].tolist() == [y[1]] * 4
    data["send_age_us"][3] += 2000
    with pytest.raises(ValueError, match="Receiver clock"):
        lag.analyse(x, y, 8.0, data, diag)


def excitation(delay, age=4, queue=False):
    n = 1400
    x = np.zeros((n, 116), dtype=np.float32)
    x[:, 111] = 2 * age
    x[:, 112] = 1
    x[:, 115] = 2 * age + 2 * (np.arange(n) % 10)
    updates = np.arange(10, n, 10)
    if queue:
        updates += np.resize([1, 2, 4, 1, 3, 3, 2, 2, 1, 4], len(updates))
    steps = np.zeros(n)
    steps[updates] = np.resize([0.18, -0.18], len(updates))
    x[:, 24] = np.cumsum(steps)
    # Independent causal finite impulse response from command to joint jerk.
    kernel = np.r_[
        np.zeros(age + delay + 1),
        0.5,
        0.25,
        0.06,
        -0.11,
        -0.13,
        -0.15,
        -0.15,
        -0.14,
        -0.13,
    ]
    x[:, 12] = np.cumsum(np.cumsum(np.convolve(steps, kernel)[:n]))
    return x


@native
def test_lag_uses_past_sensor_times_and_actual_target_steps():
    with lag.native() as run:
        for age in (2, 4, 6):
            x = excitation(6, age)
            y = run(x, 8.0)
            assert np.all(y[:247] == 8.0) and 11.0 < np.mean(y[-200:]) < 13.0
            assert np.max(abs(np.diff(y))) <= 0.5000001
            assert np.array_equal(y[:730], run(x[:730], 8.0))
            assert not run(x, 0.0).any()
            assert np.all(run(excitation(4, age), 8.0) == 8.0)
            assert np.max(run(excitation(8, age), 8.0)) == 14.0
            assert np.min(run(excitation(6, age, True), 8.0)[-200:]) > 10.0
        x = excitation(6)
        x[800:, 24:36] = x[799, 24:36]
        assert np.all(run(x, 8.0)[915:] == 8.0)


@native
def test_sensor_discontinuity_and_watchdog_clear_memory():
    with lag.native() as run:
        x = excitation(6)
        assert run(x, 8.0)[699] > 10
        for k, v in ((111, 10.0), (112, 0.0), (115, 52.0), (12, np.nan), (24, np.inf)):
            bad = x.copy()
            bad[700, k] = v
            y = run(bad, 8.0)
            assert np.all(y[700:920] == 8.0)
        bus = np.full(len(x), 8.0)
        bus[700] = 0
        y = run(x, bus)
        assert y[700] == 0 and np.all(y[701:920] == 8.0)
