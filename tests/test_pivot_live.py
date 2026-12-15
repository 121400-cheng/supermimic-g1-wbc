"""Recover paced clock metrics from published timestamps without raw MuJoCo files."""

from hashlib import sha256
import json
from pathlib import Path

import pytest

from tools import pivot_live as live

FOLDER = Path(__file__).resolve().parents[1] / live.OUT


@pytest.fixture(scope="module")
def logs():
    report = json.loads((FOLDER / "live.json").read_bytes())
    blob = (FOLDER / "live.csv.gz").read_bytes()
    assert report["evidence"]["live.csv.gz"] == sha256(blob).hexdigest()
    assert live.sha(Path(live.__file__)) == report["source_sha256"]
    return report, live.decode(blob)


def test_published_timing_recomputes_without_heavy_logs(logs):
    doc, groups = logs
    assert len(groups) == len(doc["episodes"]) == 12
    trials = doc["episodes"]
    for i, (groups_i, item, plan) in enumerate(
        zip(groups, trials, live.schedule(), strict=True)
    ):
        assert item["id"] == i
        assert (item["case"], item["arm"], item["repeat"]) == plan
        assert live.stats([(groups_i, item["summary"]["passed"])]) == item["summary"]
    result = live.summarize(groups, [r["summary"]["passed"] for r in trials])
    assert result == doc["by_arm"]
    all_runs = result["all"]
    assert (all_runs["ticks"], all_runs["posted"], all_runs["adopted"]) == (
        35300,
        3531,
        3530,
    )
    assert (all_runs["tick_deadline_misses"], all_runs["compute_over_2ms"]) == (32, 1)
    assert all_runs["applied_at_least_60ms"] == 23
    assert all_runs["applied_sim_at_least_60ms"] == 0


def test_exact_sensor_clock_excludes_startup_holds_and_idle(logs):
    _, groups = logs
    rows = groups[0]
    observed, counts = live.trace(rows)
    assert counts["posted"] == len(observed["queue"]) + 1
    first = next(i for i, r in enumerate(rows) if r["applied_seq"] > 1)
    sent = rows[first]["packet_seq"] - 1
    assert rows[first]["applied_seq"] == 2 and rows[10]["sensor_us"] == 12000
    assert observed["first_applied"][0] == rows[first]["write"] - rows[6]["begin"]
    assert observed["transport"][0] == rows[first]["write"] - rows[sent]["finished"]
    assert (
        observed["fast_sample_to_write"][0]
        == rows[first]["write"] - rows[sent - 4]["begin"]
    )
    assert observed["applied"][1] == rows[first + 1]["write"] - rows[6]["begin"]
    assert len(observed["applied"]) > len(observed["first_applied"])


@pytest.mark.parametrize(
    "t,key,value,reason",
    [
        (6, "sensor_us", 14000, "sensor"),
        (10, "end", 10**10, "inference"),
        (2, "adopted", 0, "held policy"),
        (17, "applied_age_us", 0, "receiver"),
        (19, "write", 1, "wall clock"),
        (20, "slot", 2, "slot"),
        (21, "packet_seq", 30, "command delay"),
        (26, "stop", 1, "termination"),
    ],
)
def test_reject_future_samples_and_clock_corruption(logs, t, key, value, reason):
    _, groups = logs
    damaged = [r.copy() for r in groups[0][:32]]
    damaged[t][key] = value
    with pytest.raises(ValueError, match=reason):
        live.trace(damaged)


def test_observed_local_stop_and_worker_overlap(logs):
    _, groups = logs
    rows = groups[9]
    observed, counts = live.trace(rows)
    assert counts["stop"] == 1 and counts["timeout"] == 1
    assert rows[-1]["tick"] == 1506 and rows[1496]["timeout"] == 1
    assert rows[1490]["end"] > rows[1496]["fast"]
    assert rows[1490]["end"] - rows[1490]["start"] < 3_000_000
    assert (
        max(observed["applied"]) > 88_000_000
        and max(observed["applied_sim"]) == 58_000_000
    )
    assert max(observed["lateness"]) > 54_000_000
    assert live.quantiles([])["p99"] is None
