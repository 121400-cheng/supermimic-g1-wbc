"""Reconstruct the published paired results without any local training logs."""

from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pytest

from tools import eval_rebound as ev
from tools import rebound_review as view
from tools import report_rebound as report


ROOT = Path(__file__).resolve().parents[1] / "review" / "g1-rebound"


@pytest.fixture()
def files():
    return {k: (ROOT / k).read_bytes() for k in ("summary.json", *view.FILES)}


def test_exposure_includes_impact_but_excludes_next_window():
    clipped = np.zeros(160, dtype=bool)
    clipped[[1, 2, 151, 152]] = True
    active = np.zeros_like(clipped)
    active[148:] = True
    assert report.exposure(6, clipped, active) == dict(clip300_ms=4, active300_ms=8)
    assert report.exposure(6, clipped[:4], active[:4]) == dict(clip300_ms=2, active300_ms=0)
    assert report.exposure(None, clipped, active) == dict(clip300_ms=0, active300_ms=0)


def test_frozen_experiment_reconstitutes_from_scores(files):
    doc = json.loads(files["summary.json"])
    assert doc["protocol"]["cases"] == ev.matrix()
    assert doc["protocol"]["screen"] == ev.SCREEN
    rows = view.records(files["scores.csv"])
    stats = report.aggregate(rows[::-1])
    assert stats == doc["stats"]
    unload = stats["primary"]["pairs"]["unload_vs_relay"]
    assert unload["shared_300ms_both"] == 13
    assert unload["shared_300ms_clip"] == [112, 116]
    assert (unload["shared_300ms_less_clip"], unload["shared_300ms_more_clip"]) == (1, 0)
    gates = report.decide(stats, json.loads(files["detection.json"]))
    assert gates == {k: doc[k] for k in gates}
    assert not gates["meets_screen"] and not gates["promote"]
    clock = json.loads(files["clock.json"])
    assert sum(r["ticks"] for r in rows) == clock["ticks"] == doc["audit"]["ticks"]
    for group in view.GROUPS:
        for role, arm in stats[group]["arms"].items():
            record = clock["by_arm"][role][group]
            assert arm["timeout"] == record["timeout"] and arm["stop"] == record["stop_episodes"]
    for pair in ("rebound_vs_relay", "timed_vs_timed_relay", "stress_vs_stress_relay"):
        assert stats["nongap"]["pairs"][pair]["identical"] == 12
    with pytest.raises(ValueError, match="Incomplete panel"):
        report.aggregate(rows[:-1] + [rows[0]])


def test_extra_studies_remain_separate(files):
    receiver = json.loads(files["receiver.json"])
    overall = receiver["overall"]
    assert receiver["native_runs"] == 2 * overall["episodes"] == 96
    assert overall["gains"] == overall["losses"] == 0
    assert overall["new_stops"] == overall["fall_to_stop"] == 2
    assert overall["before"]["over_age_ticks"] == 27 and overall["after"]["over_age_ticks"] == 0
    assert overall["after"]["max_applied_us"] == 58000
    fast = json.loads(files["fast.json"])
    assert fast["weights_sha256"] == sha256(files["fast_weights.npz"]).hexdigest()
    slow, rapid = (fast["totals"]["gap"][k] for k in ("hz50", "hz500"))
    assert slow["events"] == rapid["events"] == 52
    assert (slow["hit"], rapid["hit"]) == (19, 27)
    assert rapid["precision"] < ev.SCREEN["contact_precision_min"]


def test_offline_package_and_corruption(files, tmp_path):
    for name, raw in files.items():
        (tmp_path / name).write_bytes(raw)
    dest = tmp_path / "review.zip"
    view.package(tmp_path, dest)
    assert dest.with_suffix(".zip.sha256").read_text().split() == [sha256(dest.read_bytes()).hexdigest(), dest.name]
    with ZipFile(dest) as z:
        assert set(z.namelist()) == set(files) | {"index.html"}
        assert all(z.read(k) == v for k, v in files.items())
        assert z.read("index.html") == (ROOT / "index.html").read_bytes()
    with pytest.raises(ValueError, match="Changed evidence"):
        view.render({**files, "comparison.gif": b"truncated"})
    doc = json.loads(files["summary.json"])
    doc["stats"]["primary"]["arms"]["relay"]["passed"] += 1
    with pytest.raises(ValueError, match="Inconsistent table"):
        view.render({**files, "summary.json": json.dumps(doc).encode()})
