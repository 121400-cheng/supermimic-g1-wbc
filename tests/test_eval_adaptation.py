"""Synthetic tests for the frozen actuator adaptation sweep. No simulator needed."""

from collections import Counter
import csv
from pathlib import Path

import numpy as np
import pytest

from tools import eval_adaptation as ev


def test_design_is_balanced_and_waits_are_supplementary():
  cases = ev.matrix()
  assert len(cases) == len({c["case"] for c in cases}) == 52
  main = [c for c in cases if c["profile"] != "wait"]
  assert Counter(c["scene"] for c in main) == dict(stairs=32, flat=4, gap=12)
  assert {c["profile"] for c in main} == set(ev.MAIN)
  assert {c["approach_cm"] for c in main if c["scene"] == "stairs"} == {89, 121}
  assert {c["speed_cm_s"] for c in main if c["scene"] == "stairs"} == {49, 61}
  assert {c["tread_cm"] for c in main if c["scene"] == "stairs"} == {32}
  assert Counter(c["scene"] for c in cases if c["profile"] == "wait") == dict(stairs=2, flat=1, gap=1)
  for case in cases:
    flags, name = case["flags"], case["profile"]
    for key in ("--sensor-ms", "--actuator-ms"):
      assert flags.count(key) == 1 and flags[flags.index(key)+1] == ("0" if name == "clean" else "8")
    assert ("--policy-waits" in flags) == (name == "wait")
    assert ("--play-mrad" in flags) == (name in ("play", "combined"))
    assert flags[flags.index("--motor-tau-ms")+1] == ("4" if name == "combined" else "0")
    if name in ("play", "combined"):
      assert flags[flags.index("--play-mrad")+1] == "2"
      assert float(flags[flags.index("--passive-friction-fraction")+1]) == (.0025 if name == "combined" else 0.)
  for link in ev.MAIN:
    assert len({(c["course"], c["speed_cm_s"]) for c in cases if c["profile"] == link}) == 12


def test_only_pair_matched_seeds_and_keep_waits_separate():
  cases = ev.matrix()
  servo = dict(joint_ticks=290, play_offset=0, play_held=0, friction_active=0, bypass=0, dissipation_j=0.)
  rows = []
  for name in ("base_s1", "base_s2", "control_s1", "robust_s1"):
    for c in cases:
      passed = name == "robust_s1" and c["profile"] == "wait"
      rows.append(dict(c, actor=name, passed=passed, fall=not passed, stop=False, drop=False, both_first=False,
                       both_summit=False, max_lateral_m=.125, wall=True, pit=False, clean_pass=False,
                       no_contact=False, servo=servo))
  stats, pairs = ev.aggregate(rows[::-1], cases)
  assert set(pairs) == {"robust_s1_vs_control_s1", "robust_s1_vs_base_s1", "control_s1_vs_base_s1"}
  assert stats["robust_s1"]["main"]["count"] == 48
  assert stats["robust_s1"]["main"]["passed"] == 0
  assert stats["robust_s1"]["wait"]["passed"] == 4
  assert stats["robust_s1"]["gap"]["wall"] == 12
  assert stats["robust_s1"]["gap"]["clean_pass"] == 0
  assert stats["robust_s1"]["stairs"]["activation"]["joint_ticks"] == 32 * 290
  assert len(pairs["robust_s1_vs_control_s1"]["wait"]["fall"]["lost"]) == 4
  with pytest.raises(ValueError, match="Duplicate"):
    ev.aggregate(rows + [rows[-1]], cases)
  with pytest.raises(ValueError, match="Incomplete"):
    ev.aggregate(rows[1:], cases)


def write_ticks(path: Path, data):
  with path.open("w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(data)
    writer.writerows(zip(*data.values()))


def test_real_wait_schedule_and_latch_time(tmp_path):
  offsets = np.array([2, 5, 1])
  data = ev.replay_waits.timeline(30, ev.align.FIXED, offsets)
  data.update({key: np.zeros(30) for key in ("dropped", "rejected", "rx_fault", "stop",
                                           "fail_drop", "fail_tilt", "fail_height")})
  data["survived"] = np.ones(30)
  path = tmp_path / "ticks.csv"
  write_ticks(path, data)
  row = ev.timing(path, "wait", offsets)
  assert row["timing"]["first_effect_tick"] == 6
  assert not row["drop"]
  with pytest.raises(ValueError, match="policy_seq"):
    ev.timing(path, "fixed", offsets)
  data["applied_seq"][19] = 1
  write_ticks(path, data)
  with pytest.raises(ValueError, match="applied_seq"):
    ev.timing(path, "wait", offsets)
  data["applied_seq"][19] = 2
  data["fail_drop"][-1] = 1
  write_ticks(path, data)
  with pytest.raises(ValueError, match="termination"):
    ev.timing(path, "wait", offsets)
  data["survived"][-1] = 0
  write_ticks(path, data)
  assert ev.timing(path, "wait", offsets)["drop"]
