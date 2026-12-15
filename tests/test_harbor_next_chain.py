"""Replay the saved Harbor chain audit without a simulator, worker or hardware."""

import pytest

from tools.harbor_next import chain
from tools.harbor_handoff.protocol import raw
from tools.harbor_timing.plan import csv_bytes


def event(**changes):
    e = dict(
        drop=0,
        age_ms=10,
        wall_ms=10,
        queue_us=100,
        cpu_us=8000,
        solve_us=8100,
        read_us=1800,
        preferred=False,
        ready=False,
        primary_bad=False,
    )
    e.update(changes)
    return e


def test_logical_age_and_wall_are_separate_gates():
    assert chain.request(event())["phase"] == "within"
    assert chain.request({"tick": 5})["wall_us"] is None
    late = chain.request(event(drop=2, read_us=1800.001, wall_ms=10.000001))
    assert late["phase"] == "read" and late["headroom_us"] == -0.001
    assert not late["logical_over"] and not late["solve_over"]
    old = chain.request(event(drop=2, age_ms=12))
    assert old["logical_over"] and old["phase"] == "within"
    assert chain.request(event(drop=3))["phase"] == "within"
    with pytest.raises(ValueError, match="Invalid adoption"):
        chain.request(event(wall_ms=10.000001))
    with pytest.raises(ValueError, match="Inconsistent time"):
        chain.request(event(wall_ms=8))


@pytest.mark.parametrize(
    "changes,phase",
    [
        ({"queue_us": 10001}, "queue"),
        ({"solve_us": 9950}, "solve"),
        ({"read_us": 1801}, "read"),
        ({}, "unassigned"),
    ],
)
def test_first_measured_crossing(changes, phase):
    assert chain.request(event(drop=2, wall_ms=20, **changes))["phase"] == phase


def test_repeated_newer_and_right_censored_packets():
    def trace(sent):
        return [
            dict(tick=i, sent=k * 2000, packet=k + 1) for i, k in enumerate(sent, 20)
        ]

    # 20 is superseded by 21. It does not count as an exact reception.
    delays, skips = chain.crossing_delays(trace([17, 17, 21, 21, 22]))
    assert delays == [4000, 2000, 4000] and skips == 1
    assert chain.score(delays, 2000)["over_one_tick_late"] == 0
    assert chain.crossing_delays(trace([17, 17])) == ([], 0)
    with pytest.raises(ValueError, match="Packet order"):
        chain.crossing_delays(trace([17, 19, 18]))
    with pytest.raises(ValueError, match="Packet order"):
        chain.crossing_delays(trace([21]))
    with pytest.raises(ValueError, match="No observed"):
        chain.score([], 2000)


def test_two_clock_domains_and_full_receipts():
    summary, episodes, requests = chain.audit()
    assert summary == raw(chain.OUT / "summary.json")
    assert csv_bytes(episodes) == (chain.OUT / "episodes.csv").read_bytes()
    assert csv_bytes(requests) == (chain.OUT / "requests.csv").read_bytes()
    assert len(episodes) == 42 and len(requests) == 39
    busy = [r for r in episodes if r["window"] == "busy"]
    assert len(busy) == 12 and all(r["stop"] and not r["posts"] for r in busy)
    crossed = [r for r in requests if r["headroom_us"] < 0]
    assert len(crossed) == 4 and all(r["drop"] == 2 for r in crossed)
    assert [r["headroom_us"] for r in crossed if not r["solve_over"]] == [
        -36.718,
        -37.119,
    ]
    assert any(r["drop"] == 3 and r["headroom_us"] > 0 for r in requests)
    for gap, delta, extra, tail in [("267", 10000, 1, 0), ("262", 14000, 3, 576)]:
        arm = summary["fixed_clock_forks"][gap]
        diff = arm["first_difference"]
        assert diff["selected_tx_to_rx_us"] == 8000
        assert diff["tx_change_to_rx_us"] == delta
        assert diff["selected_tx_tick"] - diff["first_tx_tick"] == extra
        assert arm["common_ticks"] == arm["censored_sends"] + arm["observed_sends"]
        assert arm["unpaired_ticks"] == [tail, 0]
        assert arm["nominal"]["mae_us"] > arm["other_case_median"]["mae_us"]
        assert (
            arm["nominal"]["over_one_tick_late"]
            < arm["other_case_median"]["over_one_tick_late"]
        )
