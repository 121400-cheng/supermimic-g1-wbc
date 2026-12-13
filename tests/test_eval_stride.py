"""Synthetic coverage of the frozen G1 route and stride comparison, without native dependencies."""

from collections import Counter

import pytest

from tools import eval_stride as ev
from tools.eval_ascent import stairs


def test_exact_old_design_plus_independent_holdouts():
  cases = ev.matrix()
  assert len(cases) == len({c["case"] for c in cases}) == 53
  old = ev.old.matrix()
  assert [dict(c, split="regression") for c in old] == [c for c in cases if c["split"] == "regression"]
  new = [c for c in cases if c["split"] == "holdout"]
  assert not {c["course"] for c in old} & {c["course"] for c in new}
  assert not {c["seed"] for c in old} & {c["seed"] for c in new}
  assert Counter(c["profile"] for c in new) == {"clean": 7, "combined": 7}
  for link in ("clean", "combined"):
    part = [c for c in new if c["profile"] == link]
    assert Counter(c["scene"] for c in part) == {"stairs": 2, "gap": 4, "flat": 1}
    assert {(c["width_mm"], c["offset_mm"], c["speed_cm_s"]) for c in part if c["scene"] == "gap"} == {
      (198, 42, 79), (224, -128, 82), (261, 93, 79), (279, -12, 82)}
    assert {(c["height_cm"], c["approach_cm"], c["tread_cm"], c["speed_cm_s"])
            for c in part if c["scene"] == "stairs"} == {(5, 103, 31, 58), (8, 103, 31, 58)}
    assert {c["speed_cm_s"] for c in part if c["scene"] == "flat"} == {68}
    for c in part:
      flags = c["flags"]
      assert flags[flags.index("--seed")+1] == str(c["seed"])
      for k in ("--sensor-ms", "--actuator-ms"):
        assert flags[flags.index(k)+1] == ("0" if link == "clean" else "8")
      assert flags[flags.index("--motor-tau-ms")+1] == ("0" if link == "clean" else "4")
      assert ("--play-mrad" in flags) == ("--passive-friction-fraction" in flags) == (link == "combined")
      assert ("--feedback" in flags) == ("--masked-scan" in flags) == (c["scene"] != "stairs")


def test_command_thresholds_flat_progress_and_gap_contact():
  flat = dict(scene="flat", passed=False, speed_cm_s=68, duration_s=6, completed=True,
              both_ankles_past_gap_last_s=None, mean_vx_after_1s=.56, max_lateral_m=.15, end_x_m=2.9)
  row = ev.command_score(flat)
  assert not row["reference_passed"] and row["passed"] and row["clean_pass"] and not row["wall"]
  gap = dict(flat, scene="gap", speed_cm_s=82, duration_s=7, mean_vx_after_1s=.79,
             end_x_m=4., passed=True, both_ankles_past_gap_last_s=True, wall=False, pit=False)
  assert not ev.command_score(gap)["passed"]
  assert ev.command_score(gap)["reference_passed"]
  gap["end_x_m"] = 4.2
  assert ev.command_score(gap)["clean_pass"]
  for field in ("wall", "pit"):
    row = ev.command_score({**gap, field: True})
    assert row["passed"] and not row["clean_pass"]
  for change in (dict(both_ankles_past_gap_last_s=False), dict(max_lateral_m=.251),
                 dict(mean_vx_after_1s=.66), dict(completed=False, mean_vx_after_1s=None)):
    assert not ev.command_score(dict(gap, **change))["passed"]
  assert ev.command_score(dict(scene="stairs", passed=False))["clean_pass"] is False


def test_compare_all_arms_only_with_their_seed_and_identical_course():
  cases = ev.matrix()
  servo = dict(joint_ticks=29, play_held=0, play_offset=0, friction_active=0, bypass=0, dissipation_j=0.)
  rows = []
  for name in sorted(ev.ACTORS):
    for c in cases:
      passed = c["scene"] == "gap" and c["split"] == "holdout" and name == "plan_s1"
      rows.append(dict(c, actor=name, passed=passed, clean_pass=passed, wall=not passed, pit=False,
                       no_contact=passed, fall=not passed, drop=False, stop=False, max_lateral_m=.12,
                       servo=servo, both_first=False, both_summit=False))
  stats, pairs = ev.aggregate(rows[::-1], cases)
  assert len(pairs) == 12
  assert "plan_s1_vs_route_s2" not in pairs
  assert stats["plan_s1"]["regression"]["count"] == 39
  assert stats["plan_s1"]["holdout"]["count"] == 14
  assert stats["plan_s1"]["gap_regression"]["count"] == 24
  assert stats["plan_s1"]["gap_holdout"]["clean_pass"] == 8
  assert stats["plan_s1"]["gap_combined_holdout"]["passed"] == 4
  assert stats["plan_s1"]["stairs_holdout"]["count"] == 4
  assert stats["plan_s1"]["flat_holdout"]["count"] == 2
  group = pairs["plan_s1_vs_route_s1"]
  assert len(group["gap_holdout"]["clean_pass"]["gained"]) == 8
  assert len(group["gap_clean_holdout"]["wall"]["lost"]) == 4
  assert group["regression"]["passed"] == dict(gained=[], lost=[])
  assert pairs["plan_s2_vs_route_s2"]["holdout"]["passed"] == dict(gained=[], lost=[])
  for invalid in (rows[:-1], rows + [rows[0]]):
    with pytest.raises(ValueError):
      ev.aggregate(invalid, cases)


def test_each_regression_needs_correct_original_csv_and_servo(tmp_path):
  csv, servo = tmp_path/"old.csv", tmp_path/"old.json"
  csv.write_bytes(b"original trajectory")
  servo.write_bytes(b"original activation")
  ref = dict(csv=csv.name, servo_file=servo.name, csv_sha256=stairs.sha(csv), servo_sha256=stairs.sha(servo), passed=True)
  row = dict(ref, split="regression", reference_passed=True, actor="specialist_s2", case="one")
  refs = {("specialist_s2", "one"): (tmp_path, ref)}
  ev.match(row, refs)
  assert row["prior_csv_sha256"] == ref["csv_sha256"]
  assert row["prior_servo_sha256"] == ref["servo_sha256"]
  for key in ("csv_sha256", "servo_sha256"):
    with pytest.raises(ValueError, match=key):
      ev.match({**row, key: "abc"}, refs)
  with pytest.raises(ValueError, match="original scoring"):
    ev.match(dict(row, reference_passed=False), refs)
  ev.match(dict(row, split="holdout"), {})
  ev.match(dict(row, actor="route_s2"), {})
  csv.write_bytes(b"corrupted original")
  with pytest.raises(ValueError, match="Content changed"):
    ev.match(row, refs)
