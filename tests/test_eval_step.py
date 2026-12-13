"""The step matrix, role mapping and trajectory guards do not need C++ or trained weights."""

from collections import Counter

import pytest

from tools import eval_step as study


def test_frozen_regressions_and_new_routes():
  previous, current = study.stride.matrix(), study.matrix()
  assert len(current) == len({c["case"] for c in current}) == 55
  old = [c for c in previous if c["split"] == "regression"]
  assert len(old) == 39 and old == [c for c in current if c["split"] == "regression"]
  new = [c for c in current if c["split"] == "holdout"]
  assert not {c["course"] for c in new} & {c["course"] for c in previous}
  assert not {c["seed"] for c in new} & {c["seed"] for c in previous}
  assert Counter(c["profile"] for c in new) == dict(clean=8, combined=8)
  for profile in ("clean", "combined"):
    part = [c for c in new if c["profile"] == profile]
    assert Counter(c["scene"] for c in part) == dict(gap=5, stairs=2, flat=1)
    assert {(c["width_mm"], c["offset_mm"], c["speed_cm_s"]) for c in part if c["scene"] == "gap"} == {
      (193, -92, 76), (212, 148, 84), (237, -9, 81), (257, 63, 78), (283, -163, 84)}
    assert {(c["height_cm"], c["approach_cm"], c["tread_cm"], c["speed_cm_s"], c["duration_s"])
            for c in part if c["scene"] == "stairs"} == {(5, 114, 35, 56, 7.3), (8, 114, 35, 56, 7.3)}
    assert {c["speed_cm_s"] for c in part if c["scene"] == "flat"} == {72}
    for c in part:
      flags = c["flags"]
      assert flags[flags.index("--seed")+1] == str(c["seed"])
      assert ("--feedback" in flags) == ("--masked-scan" in flags) == (c["scene"] != "stairs")
      assert ("--play-mrad" in flags) == ("--passive-friction-fraction" in flags) == (profile == "combined")
      for key in ("--sensor-ms", "--actuator-ms"):
        assert flags[flags.index(key)+1] == ("8" if profile == "combined" else "0")
      assert flags[flags.index("--motor-tau-ms")+1] == ("4" if profile == "combined" else "0")


def test_pairs_stay_within_seed_and_keep_external_roles():
  cases = study.matrix()
  servo = dict(joint_ticks=29, play_held=0, play_offset=0, friction_active=0, bypass=0, dissipation_j=0.)
  rows = []
  for actor in study.ACTORS:
    for c in cases:
      passed = actor == "step_s2" and c["split"] == "holdout" and c["scene"] == "gap"
      rows.append(dict(c, actor=actor, passed=passed, clean_pass=passed, wall=not passed, pit=False, drop=False,
                       no_contact=passed, stop=False, fall=not passed, servo=servo, max_lateral_m=.05,
                       both_first=False, both_summit=False))
  stats, pairs = study.aggregate(rows[::-1], cases)
  assert set(stats) == {f"{arm}_s{i}" for i in (1, 2) for arm in ("base", "lift", "step")}
  assert set(pairs) == {f"{x}_s{i}_vs_{y}_s{i}" for i in (1, 2)
                        for x, y in (("lift", "base"), ("step", "base"), ("step", "lift"))}
  assert stats["step_s2"]["holdout"]["count"] == 16
  assert stats["step_s2"]["gap_holdout"]["clean_pass"] == 10
  assert stats["step_s2"]["gap_regression"]["count"] == 24
  assert stats["step_s2"]["gap_combined_holdout"]["passed"] == 5
  assert len(pairs["step_s2_vs_lift_s2"]["gap_holdout"]["clean_pass"]["gained"]) == 10
  assert len(pairs["step_s2_vs_base_s2"]["gap_clean_holdout"]["wall"]["lost"]) == 5
  assert pairs["step_s1_vs_lift_s1"]["holdout"]["passed"] == dict(gained=[], lost=[])
  for bad in (rows[:-1], rows+[rows[0]], [dict(rows[0], actor="default_s1"), *rows[1:]]):
    with pytest.raises(ValueError):
      study.aggregate(bad, cases)


def test_baseline_uses_default_logs_without_old_adaptation_hook(monkeypatch, tmp_path):
  monkeypatch.setattr(study, "SOURCE", tmp_path)
  src = tmp_path/"default_s1"
  src.mkdir()
  csv, servo = src/"trial.csv", src/"trial.servo.json"
  csv.write_bytes(b"trajectory")
  servo.write_bytes(b"activations")
  case = dict(scene="stairs", case="trial", split="regression")
  called = []

  def fake(actor, c, path, active, *args, **kwargs):
    called.append(actor)
    assert actor not in study.stride.old.BASES
    return dict(c, actor=actor, csv=f"{actor}/{path.name}", servo_file=f"{actor}/{active.name}",
                csv_sha256=study.sha(path), servo_sha256=study.sha(active), passed=True)

  monkeypatch.setattr(study.stride.old, "measure", fake)
  ref = study.stride.command_score(fake("default_s1", case, csv, servo))
  refs = {("default_s1", "trial"): ref}
  row = study.measure("base_s1", case, csv, servo, {}, refs, "", False)
  assert called[-1] == "default_s1"
  assert row["actor"] == "base_s1"
  assert row["csv"] == "base_s1/trial.csv" and row["servo_file"] == "base_s1/trial.servo.json"
  assert row["prior_csv_sha256"] == ref["csv_sha256"] and row["prior_servo_sha256"] == ref["servo_sha256"]
  for name, split in (("step_s1", "regression"), ("lift_s1", "regression"), ("base_s1", "holdout")):
    out = study.measure(name, dict(case, split=split), csv, servo, {}, {}, "", False)
    assert out["actor"] == name and "prior_csv_sha256" not in out
  with pytest.raises(ValueError, match="score"):
    study.measure("base_s1", case, csv, servo, {}, {("default_s1", "trial"): dict(ref, passed=False)}, "", False)
  for original in (csv, servo):
    changed = tmp_path/original.name
    changed.write_bytes(b"new output")
    with pytest.raises(ValueError, match="Reference mismatch"):
      study.measure("base_s1", case, changed if original == csv else csv, changed if original == servo else servo,
                    {}, refs, "", False)
  servo.write_bytes(b"corrupted source")
  with pytest.raises(ValueError, match="Content changed"):
    study.measure("base_s1", case, csv, servo, {}, refs, "", False)
