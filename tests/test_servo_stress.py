"""Check the paired 8 + 8 ms design and activation evidence without MuJoCo."""

import pytest

from tools import servo_stress as servo


def cases():
  return [r for r in servo.alignment.matrix() if r["profile"] == "fixed"]


def test_all_fixed_cases_preserve_controller_and_link():
  rows = cases()
  assert len(rows) == 10 and sum(r["scene"] == "stairs" for r in rows) == 8
  for row in rows:
    original = list(row["flags"])
    for name, (width, friction, tau) in servo.PROFILES.items():
      flags = servo.command_flags(row, name)
      assert flags[-4:] == ["--play-mrad", str(width), "--passive-friction-fraction", str(friction)]
      for option, value in (("--sensor-ms", "8"), ("--actuator-ms", "8"), ("--motor-tau-ms", str(tau))):
        assert flags.count(option) == 1 and flags[flags.index(option)+1] == value
      flags[flags.index("--motor-tau-ms")+1] = "0"
      assert flags[:-4] == original == row["flags"]
    row["flags"].extend(["--actuator-ms", "16"])
    with pytest.raises(ValueError, match="actuator"):
      servo.command_flags(row, "play")


def test_active_terms_cannot_be_silent_or_exceed_bounds():
  stats = dict(half_width_mrad=2, passive_fraction=.0025, smoothing_rad_s=.2, joint_ticks=290, bypass=29,
               play_offset=12, play_held=2, peak_offset_rad=.002, peak_friction_nm=.32,
               friction_active=240, dissipation_j=.05)
  servo.check_servo(stats, "combined", 10, True)
  for key, value in (("play_offset", 0), ("play_held", 13), ("bypass", 0), ("peak_offset_rad", .003),
                     ("peak_friction_nm", .4), ("friction_active", 0), ("dissipation_j", -.1)):
    with pytest.raises(ValueError):
      servo.check_servo({**stats, key: value}, "combined", 10, True)


def test_paired_switches_are_counted_by_actor_and_case():
  matrix = cases()
  stats = dict.fromkeys(("joint_ticks", "play_offset", "play_held", "friction_active", "bypass",
                         "dissipation_j", "peak_offset_rad", "peak_friction_nm"), 0)
  rows = []
  for profile in servo.PROFILES:
    for actor in servo.ACTORS:
      for c in matrix:
        passed = actor == servo.ACTORS[0]
        if profile == "play" and c["scene"] == "flat":
          passed = not passed
        rows.append(dict(profile=profile, actor=actor, case=c["case"], scene=c["scene"], passed=passed,
                         fall=not passed, stop=False, both_first=True, both_summit=True, wall=False, pit=False,
                         clean_pass=True, servo=stats))
  result = servo.aggregate(rows[::-1], matrix)["play"]
  assert result["gained"] == result["prevented_falls"] == ["timed_s2/flat_v75_fixed"]
  assert result["lost"] == result["new_falls"] == ["control_s1/flat_v75_fixed"]
  with pytest.raises(ValueError, match="Repeated"):
    servo.aggregate(rows + [rows[0]], matrix)
  with pytest.raises(ValueError, match="Unpaired"):
    servo.aggregate(rows[:-1], matrix)
