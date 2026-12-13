"""Checks for the frozen foothold sweep. No trained weights or native simulation required."""

from collections import Counter
import json

import pytest

from tools import eval_foothold as ev


def test_identical_regressions_and_disjoint_new_routes():
  old = {c["case"]: c for c in ev.prior.matrix()}
  cases = ev.matrix()
  assert len(cases) == len({c["case"] for c in cases}) == 39
  assert {c["profile"] for c in cases} == {"clean", "fixed", "combined"}
  assert Counter(c["split"] for c in cases) == dict(regression=18, new=21)
  for c in cases:
    if c["split"] == "regression":
      assert c == dict(old[c["case"]], split="regression")
    else:
      assert c["course"] not in {o["course"] for o in old.values()}
    flags = c["flags"]
    for option in ("--sensor-ms", "--actuator-ms"):
      assert flags[flags.index(option)+1] == ("0" if c["profile"] == "clean" else "8")
    assert flags[flags.index("--motor-tau-ms")+1] == ("4" if c["profile"] == "combined" else "0")
    assert ("--play-mrad" in flags) == (c["profile"] == "combined")
    assert ("--passive-friction-fraction" in flags) == (c["profile"] == "combined")
    assert ("--feedback" in flags) == ("--masked-scan" in flags) == (c["scene"] != "stairs")
  for link in ev.MAIN:
    part = [c for c in cases if c["profile"] == link]
    assert len({c["course"] for c in part}) == 13
    assert Counter(c["scene"] for c in part) == dict(gap=8, flat=1, stairs=4)
    assert {(c["width_mm"], c["offset_mm"], c["speed_cm_s"]) for c in part
            if c["scene"] == "gap" and c["split"] == "new"} == {
              (190, -145, 77), (207, 75, 83), (230, -35, 77), (252, 135, 83), (285, -85, 77)}
    assert {(c["height_cm"], c["approach_cm"], c["speed_cm_s"], c["tread_cm"]) for c in part
            if c["scene"] == "stairs"} == {(h, x, v, 32) for h in (5, 8) for x, v in ((89, 61), (110, 55))}


def test_compiled_gap_edges():
  gap = dict(scene="gap", width_mm=190, offset_mm=-145)
  ev.validate_geometry(gap, [[.955, 1.145], [2.545, 2.775]])
  for other in ([[.955, 1.145]], [[.955, 1.145], [2.545, 2.735]], [[.955, 1.145], [2.546, 2.776]]):
    with pytest.raises(ValueError, match="geometry"):
      ev.validate_geometry(gap, other)


def test_matched_pairs_by_split_preserve_failures_and_wall_contacts():
  cases = ev.matrix()
  stats = dict(joint_ticks=290, play_offset=0, play_held=0, friction_active=0, bypass=0, dissipation_j=0.)
  rows = []
  for name in ("base_s1", "base_s2", "control_s1", "contact_s1"):
    for c in cases:
      clean = c["split"] == "new" and name == "contact_s1"
      passed = clean or c["split"] == "regression"
      rows.append(dict(c, actor=name, passed=passed, fall=not passed, stop=False, drop=False, both_first=False,
                       both_summit=False, max_lateral_m=.2, wall=not clean, pit=False, clean_pass=clean,
                       no_contact=clean, servo=stats))
  totals, paired = ev.aggregate(rows[::-1], cases)
  assert set(paired) == {"control_s1_vs_base_s1", "contact_s1_vs_base_s1", "contact_s1_vs_control_s1"}
  result = totals["contact_s1"]
  assert result["main"]["count"] == 39
  assert result["gap"]["count"] == 24
  assert result["gap_regression"]["passed"] == result["gap_regression"]["wall"] == 9
  assert result["gap_regression"]["clean_pass"] == 0
  assert result["gap_new"]["clean_pass"] == 15
  assert result["gap_new_combined"]["count"] == 5
  comp = paired["contact_s1_vs_control_s1"]
  assert len(comp["gap_new"]["clean_pass"]["gained"]) == 15
  assert len(comp["gap_new_fixed"]["fall"]["lost"]) == 5
  assert comp["gap_regression"]["passed"] == dict(gained=[], lost=[])
  for invalid in (rows[1:], rows+[rows[0]]):
    with pytest.raises(ValueError):
      ev.aggregate(invalid, cases)


def test_regression_requires_both_hashes(monkeypatch, tmp_path):
  monkeypatch.setattr(ev, "SOURCE", tmp_path)
  monkeypatch.setattr(ev, "score", lambda *a: dict(stop=False))
  monkeypatch.setattr(ev.audit, "clocks", lambda *a: dict(ticks=1))
  c = next(c for c in ev.matrix() if c["split"] == "regression" and c["profile"] == "clean")
  servo = dict(half_width_mrad=0, passive_fraction=0, smoothing_rad_s=.2, joint_ticks=29, bypass=0,
               play_offset=0, friction_active=0, play_held=0, peak_offset_rad=0, peak_friction_nm=0, dissipation_j=0)
  csv, active = tmp_path/"new.csv", tmp_path/"new.servo.json"
  csv.write_bytes(b"same")
  active.write_text(json.dumps(servo))
  (tmp_path/"old.csv").write_bytes(csv.read_bytes())
  (tmp_path/"old.json").write_bytes(active.read_bytes())
  ref = dict(csv="old.csv", servo_file="old.json", csv_sha256=ev.sha(csv), servo_sha256=ev.sha(active))

  def compare():
    return ev.measure("base_s1", c, csv, active, {c["course"]: dict(gaps_m=[])},
                      {("robust_s1", c["case"]): ref}, "", verify=True)

  assert compare()["prior_csv_sha256"] == ref["csv_sha256"]
  csv.write_bytes(b"changed")
  with pytest.raises(ValueError, match="csv_sha256"):
    compare()
  csv.write_bytes(b"same")
  active.write_text(json.dumps(servo) + " ")
  with pytest.raises(ValueError, match="servo_sha256"):
    compare()
