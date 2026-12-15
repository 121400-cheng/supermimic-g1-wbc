"""Single-flight mailbox invariants. No trained policy, device or local timing database required."""

from pathlib import Path
import random
import shutil
import subprocess
import sys

import pytest

from tools import relay_realtime as rt

MS = 1_000_000


def test_inclusive_admission_excludes_even_one_nanosecond_late():
    good = rt.reference([(20*MS, 0)])
    assert len(good) == 11 and good[-1] & 3 == rt.ADOPTED
    assert good[-1] >> 16 == 1 and (good[-1] >> 8) & 255 == 10
    late = rt.reference([(20*MS+1, 0)])
    assert late[-1] & rt.TIMEOUT and late[-1] & 3 == rt.WAITING
    result = rt.summarize([late], 60)
    assert result["accepted"] == 0 and result["outstanding_at_end"] == 1
    assert result["adoption_age"]["max_ms"] is None


def test_recovery_with_latest_observation_avoids_a_stop_without_renewing_timestamps():
    slots = [(2*MS, 2*MS), (31*MS, 2*MS)] + [(6*MS, 2*MS)]*53
    latest = rt.reference(slots)
    assert latest[20] & rt.TIMEOUT and latest[20] & rt.BUSY
    assert latest[26] & rt.DISCARD and latest[26] & rt.DEFERRED and latest[26] & rt.FALLBACK
    assert latest[27] & 3 == rt.ADOPTED and latest[27] >> 16 == 3
    assert ((latest[27] >> 8) & 255)*2 == 14
    stats = rt.summarize([latest], 60)
    assert stats["recovered_after_timeout"] == stats["resumed_primary"] == 1
    assert stats["fallback_posts"] == rt.RECOVERY and stats["busy_skips"] == 0
    assert stats["stop_episodes"] == 0 and stats["valid_action_age"]["max_ms"] == 52
    strict = rt.summarize([rt.reference(slots, "skip_busy")], 60)
    assert strict["stop_episodes"] == strict["busy_skips"] == 1
    assert strict["first_stop"]["p50_ms"] == 60


def test_deferred_work_keeps_the_original_deadline_and_uses_only_latest_slot():
    trace = rt.reference([(20*MS+1, 0), (0, 18*MS+1), (0, 18*MS), (0, 0)])
    assert trace[11] & rt.DEFERRED
    assert trace[20] & rt.TIMEOUT
    assert trace[21] & rt.DISCARD and trace[21] & rt.DEFERRED
    assert trace[30] >> 16 == 3 and trace[30] & 3 == rt.ADOPTED
    slots = [(42*MS, 0), (0, 0), (0, 2*MS)]
    result = rt.summarize([rt.reference(slots)], 60)
    assert result["busy_releases"] == 2 and result["busy_skips"] == 1
    assert result["posted"] == 2 and result["accepted"] == 1


def test_stop_latches_and_denominator_keeps_every_poll_after_stop():
    stopped = rt.reference([(150*MS, 0)]*10)
    assert stopped[30] & 3 == rt.STOPPED and all(v == rt.STOPPED for v in stopped[31:])
    ok = rt.reference([(2*MS, 2*MS)]*10)
    result = rt.summarize([stopped, ok], 60)
    assert result["episodes"] == 2 and result["stop_episodes"] == 1
    assert result["valid_coverage"] == .5 and result["stopped_polls"] == 71
    assert result["busy_skips"] + result["stopped_slots"] + result["posted"] == result["slots"]
    stopped[-1] = rt.WAITING
    with pytest.raises(ValueError, match="stop"):
        rt.summarize([stopped], 60)


def test_csv_provenance_and_independent_episode_clocks(tmp_path):
    path = tmp_path/"data.csv"
    header = "mode,seed,case,tick,repeat,fast_ns,slow_ns\n"
    start = "host,s1,a,10,0,70,90\n"
    path.write_text(header+start+"host,s1,a,10,1,3,4\n"+"host,s1,a,20,0,5,6\n")
    groups, _ = rt.load(path, "slow_ns", "fast_ns", rt.digest(path))
    assert groups["host", "s1", "a", "0"] == [(90, 70), (6, 5)]
    assert len(groups) == 2
    with pytest.raises(ValueError, match="SHA"):
        rt.load(path, "slow_ns", "fast_ns", "changed")
    for invalid in (start, "host,s1,a,30,0,1,2\n", "host,s1,a,20,0,1,-1\n"):
        path.write_text(header+start+invalid)
        with pytest.raises(ValueError):
            rt.load(path, "slow_ns", "fast_ns")


@pytest.mark.skipif(not shutil.which("g++") or sys.platform == "win32", reason="Linux/WSL C++17 integration")
def test_cpp_threaded_and_paired_randomized_replay(tmp_path):
    exe = tmp_path/"scheduler"
    source = Path(rt.SOURCE)/"scheduler_test.cpp"
    subprocess.run(["g++", "-std=c++17", "-O2", "-pthread", "-Wall", "-Wextra", "-Werror", source, "-o", exe],
                   check=True, timeout=120)
    assert b'"threaded_transfers":50000' in subprocess.check_output([exe], timeout=120)
    rng = random.Random(20261214)
    values = [0, 1, MS, 19*MS, 20*MS, 20*MS+1, 21*MS, 40*MS, 42*MS, 80*MS]
    episodes = [[(rng.choice(values), rng.choice(values)) for _ in range(30)] for _ in range(48)]
    episodes.append([(2*MS, 2*MS), (31*MS, 2*MS)] + [(MS, MS)]*80)
    for policy in ("primary", "fallback", "adaptive", "skip_busy"):
        for limit in (40, 60, 80):
            result = rt.native(exe, episodes, policy, limit)
            assert result["compared_polls"] == sum(10*len(slots)+1 for slots in episodes)
            assert result["accepted_over_20ms"] == 0
