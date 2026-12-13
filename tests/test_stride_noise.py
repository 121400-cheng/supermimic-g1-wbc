"""Offline regression tests for measured scan decisions and paired noise accounting."""

import numpy as np
import pytest

from tools import stride_noise as noise


def test_stress_keeps_link_and_deduplicates_flags():
  cases = [c for c in noise.ev.matrix() if c["split"] == "holdout" and c["profile"] == "combined"]
  assert len(cases) == 7
  for c in cases:
    before = c["flags"].copy()
    after = noise.stressed(c)
    assert c["flags"] == before
    assert noise.stressed(after) == after
    assert all(after["flags"].count(k) == 1 for k in noise.EXTRA)
    assert [k for k in before if k not in noise.EXTRA] == [k for k in after["flags"] if k not in noise.EXTRA]
    assert ("--feedback" in after["flags"]) == (c["scene"] != "stairs")
  with pytest.raises(ValueError, match="combined holdout"):
    noise.stressed(dict(cases[0], split="regression"))


def test_decision_runs_include_edges_but_not_fictitious_switches():
  seq = np.array([True, True, False, True, False, True, True, True])
  stats = noise.decision_stats(seq, "stairs")
  assert stats["selected_runs_start_length"] == [[0, 2], [3, 1], [5, 3]]
  assert stats["frames"] == 8 and stats["longest_selected_frames"] == 3
  assert stats["switches"] == 4 and stats["fraction"] == .75
  assert stats["non_gap_trigger_frames"] == 6
  assert noise.decision_stats(seq, "gap")["non_gap_trigger_frames"] == 0
  empty = noise.decision_stats([False, False], "flat")
  assert empty["switches"] == empty["longest_selected_frames"] == 0
  assert noise.decision_stats([True], "flat")["switches"] == 0
  with pytest.raises(ValueError, match="Invalid route"):
    noise.decision_stats([], "gap")


def test_trace_replays_policy_rate_and_checks_held_scan(tmp_path):
  pytest.importorskip("torch")
  n = 34
  raw = np.zeros(n, dtype=noise.run_sil.TRACE)
  k = np.arange(n)
  raw["now_us"] = k*2000
  raw["timestamp_us"] = np.maximum(k-4, 0)*2000
  raw["scan_timestamp_us"] = k//10*20000
  scans = raw["scan"].reshape(n, 7, 9)
  scans[10:30, 1:4, 1] = -.5
  scans[30:, 1:3, 1] = -.5
  path = tmp_path/"trace.bin"
  raw.tofile(path)
  row = dict(ticks=n, stop=False, actor="plan_s1", scene="stairs")
  stats = noise.routing(path, row)
  assert stats["routed"] and stats["frames"] == 4 and stats["switches"] == 2
  assert stats["selected_runs_start_length"] == [[1, 2]]
  assert stats["non_gap_trigger_frames"] == 2
  assert not noise.routing(path, dict(row, actor="specialist_s1"))["routed"]
  raw["scan"][27, 5] = .2
  raw.tofile(path)
  with pytest.raises(ValueError, match="held scan"):
    noise.routing(path, row)
  raw["scan"][27, 5] = 0.
  raw["scan_timestamp_us"][20] = 0
  raw.tofile(path)
  with pytest.raises(ValueError, match="clocks"):
    noise.routing(path, row)
  raw[:-1].tofile(path)
  with pytest.raises(ValueError, match="Truncated"):
    noise.routing(path, row)


def test_non_gap_match_is_same_seed_same_noise_not_same_unperturbed_run():
  cases = [c for c in noise.ev.matrix() if c["split"] == "holdout" and c["profile"] == "combined"]
  rows = []
  for name in noise.ev.ACTORS:
    for c in cases:
      bad = name == "plan_s1" and c["scene"] == "gap"
      ref = dict(passed=True, clean_pass=True, fall=False, wall=False, pit=False, stop=False, drop=False,
                 csv_sha256="base"+name[-1])
      rows.append(dict(c, actor=name, reference=ref, passed=not bad, clean_pass=not bad, wall=bad, pit=False,
                       stop=False, drop=False, fall=bad, csv_sha256="noise"+name[-1],
                       route=noise.decision_stats([bad, False], c["scene"])))
  table = noise.summarize(rows[::-1])
  assert table["plan_s1"]["non_gap_csv"] == dict(reference_vs_default=3, degraded_vs_default=3, degraded_vs_reference=0)
  assert table["plan_s1"]["route"]["gap_switches"] == 4
  assert len(table["plan_s1"]["gap"]["clean_pass"]["lost"]) == 4
  assert len(table["plan_s1"]["all"]["fall"]["gained"]) == 4
  assert table["plan_s2"]["all"]["passed"]["degraded"] == 7
  with pytest.raises(ValueError, match="duplicate"):
    noise.summarize(rows[:-1]+rows[:1])
