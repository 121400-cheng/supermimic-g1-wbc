"""Synthetic logs for the independent double-gap speed sensitivity check."""

import numpy as np
import pytest

from tools import foothold_speed_check as speed


def ticks(vx, x):
  diag = speed.gap_diagnostics
  fields = ["t", "x", "y", "yaw", "stop", "survived", "h_rel", "pelvis_tilt_deg", "torso_tilt_deg",
            *diag.FAIL_FLAGS, "trailing_ankle_x", "vx_heading", "peak_ratio", "saturated", "policy_seq",
            "sensor_age_us", "action_age_us", "scan_age_us", "applied_age_us"]
  fields.extend(f"{s}_{k}" for s in diag.SIDES for k in diag.FOOT_FIELDS)
  data = np.zeros(3500, dtype=[(f, "f8") for f in fields])
  data["t"] = np.arange(1, len(data)+1)/500
  data["survived"] = 1
  data["trailing_ankle_x"][-500:] = 3.5
  data["vx_heading"][500:] = vx
  data["x"][-1] = x
  return data


@pytest.mark.parametrize("speed_cm_s,vx,x,fixed_pass,command_pass", [
  (77, .64, 4.5, False, True),   # Command target lowers the speed floor.
  (83, .66, 4.5, True, False),   # Command target raises the speed floor.
  (77, .78, 3.8, False, True),   # Command target lowers the required progress.
  (83, .82, 4.0, True, False),   # Command target raises the required progress.
  (80, .78, 4.0, True, True),
])
def test_only_scoring_target_changes(speed_cm_s, vx, x, fixed_pass, command_pass):
  data = ticks(vx, x)
  condition = dict(duration_s=7, speed_cm_s=speed_cm_s)
  fixed, command = speed.rescore(data, condition, speed.gap_diagnostics.DEFAULT_GAPS)
  for row, passed in [(fixed, fixed_pass), (command, command_pass)]:
    assert row["passed"] == row["clean_pass"] == passed
    assert row["completed"] and not row["fall"]
  data["left_wall"][2020] = 1
  fixed, command = speed.rescore(data, condition, speed.gap_diagnostics.DEFAULT_GAPS)
  assert (fixed["passed"], command["passed"]) == (fixed_pass, command_pass)
  assert not fixed["clean_pass"] and not command["clean_pass"]


def test_paired_changes_do_not_cancel():
  rows = []
  for actor in ("control_s1", "contact_s1", "control_s2"):
    for i in range(2):
      fixed = actor == "contact_s1" and i == 0
      command = actor == "contact_s1" and i == 1
      rows.append(dict(actor=actor, case=f"gap{i}", speed_cm_s=77, fixed=dict(passed=fixed, clean_pass=fixed),
                       command=dict(passed=command, clean_pass=command)))
  result = speed.compare(rows)
  assert result["changed_count"] == 2
  assert result["stats"]["contact_s1"]["v77"]["fixed"] == result["stats"]["contact_s1"]["v77"]["command"]
  assert result["paired"].keys() == {"contact_s1_vs_control_s1"}
  assert result["paired"]["contact_s1_vs_control_s1"]["fixed"]["passed"] == dict(gained=1, lost=0)
  with pytest.raises(ValueError, match="Duplicate"):
    speed.compare(rows+[rows[-1]])
  with pytest.raises(ValueError, match="Unmatched"):
    speed.compare(rows[1:])
