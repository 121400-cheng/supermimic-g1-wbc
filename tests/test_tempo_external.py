"""External scores use historical command timing and untouched pre-alarm predictions."""

from pathlib import Path
import json

import numpy as np
import pytest

from tools import tempo_external as e
from tools import tempo_pred as p


def test_sender_slot_uses_no_later_command():
    cmd = np.arange(25) * 0.01
    sample = e.held_command(cmd)
    assert sample.dtype == np.float32
    assert (
        sample[9] == 0.0
        and sample[10] == pytest.approx(0.1)
        and sample[19] == pytest.approx(0.1)
    )
    cmd[18:] = 5.0
    assert np.array_equal(sample[:18], e.held_command(cmd)[:18])


def test_timing_and_forward_speed_use_different_horizons():
    n = 650
    x = np.zeros((n, 43))
    x[:, 42] = 0.8
    pose = np.zeros((n + 1, 37))
    pose[:, 4] = 1.0
    pose[:, 1] = np.arange(n + 1) * 0.0016
    # Interval 300..350 adds 50 mm; t=350 is ETA+600 and t=500 ETA+900.
    pose[:, 1] += np.clip((np.arange(n + 1) - 300) * 0.001, 0, 0.05)
    pose[400, 2] = 0.17
    mask = np.zeros((n, 2), dtype=bool)
    mask[140:145, 0] = True
    mask[360:365, 1] = True
    stream = dict(
        **p.previous.geometry(pose), x=x, fall=False, counts=p.load_counts(mask)
    )
    out = e.targets(stream, 0, 100.0)
    assert out == pytest.approx([0.85, 1.3, 1.0, 0.0, 0.0])
    assert e.targets(stream, 0, 150.0)[-1] == 1.0


def test_guard_and_relay_require_matching_first_prefix():
    shared = dict(tick=650, side=0, eta=105, prefix="digest", command=0.8)
    e.check_prefix(shared, dict(shared, post_state="different"))
    for change in (
        dict(tick=651),
        dict(side=1),
        dict(eta=106),
        dict(prefix="wrong"),
        dict(command=0.82),
    ):
        with pytest.raises(ValueError):
            e.check_prefix(shared, dict(shared, **change))
    with pytest.raises(ValueError):
        e.check_prefix(None, shared)


def test_missing_trajectory_is_not_zero_progress():
    y = [0.7, 0.81, 0.0, 0.0, 1.0]
    missing = [None, None, 1.0, 1.0, 0.0]
    records = [
        dict(
            alarm=True,
            guard=dict(eta=y, load=y),
            relay=dict(eta=missing),
            eta=100,
            command=0.8,
            forecast=y,
        )
    ]
    rates = {
        "adaptive_first": {
            ms: {k: dict(train_rate=0.25) for k in ("slow", "risk", "support")}
            for ms in ("600", "900")
        }
    }
    guard = e.summarize(records, "guard", "eta", rates)
    assert guard["dx_mm"]["samples"] == 1 and guard["dx_mm"][
        "command_mae"
    ] == pytest.approx(100.0)
    paired = e.summarize(records, "guard", "eta", rates, True)
    assert paired["dx_mm"]["samples"] == 0 and paired["risk"]["samples"] == 1
    assert e.summarize(records, "relay", "load", rates)["samples"] == 0


def test_external_report():
    doc = json.loads(e.REPORT.read_bytes())
    e.check(Path(e.__file__), doc["source_sha256"])
    e.check(p.REPORT, doc["forecast_report_sha256"])
    assert doc["command_clock"] == dict(episodes=246, ticks=693887, exact=True)
    assert doc["totals"]["episodes"] == len(doc["rows"]) == 50
    assert len(doc["by_course"]) == len(doc["by_link"]) == 5
    assert len({(r["case"], r["seed"]) for r in doc["rows"]}) == 50
    for k in ("dx_mm", "vx_mps", "risk", "slow", "support"):
        a, b = [doc["totals"][actor]["common_eta"][k] for actor in ("guard", "relay")]
        assert a["samples"] == b["samples"]
    assert all(r["group"] in e.ev.GROUPS for r in doc["rows"])
