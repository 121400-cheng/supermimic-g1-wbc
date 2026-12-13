import json

import numpy as np
import pytest

from cpp_deploy.gap_diagnostics import diagnose_gap


def _trial():
  names = ["t", "stop", "survived", "h_rel", "pelvis_tilt_deg", "torso_tilt_deg",
           "fail_height", "fail_tilt", "fail_drop"]
  for side in ("left", "right"):
    names.extend(f"{side}_{f}" for f in ("ankle_x", "sole_z", "support", "support_x", "support_fz", "pit", "wall"))
  rows = np.zeros(6, dtype=[(name, "f8") for name in names])
  rows["t"] = np.arange(1, 7) / 500
  rows["survived"] = 1
  rows["h_rel"] = 0.73
  return rows


def test_ankle_over_gap_with_toe_support_and_transient_contact():
  rows = _trial()
  rows["left_ankle_x"] = 1.30
  rows["left_support"] = [1, 0, 1, 1, 0, 1]
  rows["left_support_x"] = [1.38, 0, 1.39, 1.40, 0, 1.41]
  rows["left_support_fz"] = [43, 0, 100, 160, 0, 20]
  result = diagnose_gap(rows)
  assert not result["failure_reasons"]
  assert not result["pit_contact_feet"]
  left = result["feet"]["left"]
  assert left["support_time_s"] == 0.008
  assert [event["support_ticks"] for event in left["landings"]] == [1, 2, 1]
  assert left["landings"][0]["initial_contact"]
  event = left["landings"][1]
  assert event["peak_support_fz_N"] == 160
  assert event["contact_edge"]["edge"] == "far"
  assert event["contact_edge"]["signed_margin_m"] == pytest.approx(0.03)
  assert event["ankle_edge"]["signed_margin_m"] == pytest.approx(-0.06)
  assert result["feet"]["right"]["end"]["support_x_m"] is None
  json.dumps(result, allow_nan=False)


def test_wall_and_drop_are_distinct_from_bottom_contact(tmp_path):
  rows = _trial()
  rows["right_ankle_x"] = 2.83
  rows["right_wall"][2:4] = 1
  rows["right_sole_z"][-1] = -0.351
  rows["fail_drop"][-1] = 1
  rows["survived"][-1] = 0
  path = tmp_path / "trial.csv"
  np.savetxt(path, rows, delimiter=",", header=",".join(rows.dtype.names), comments="")
  result = diagnose_gap(path)
  assert result["drop_feet"] == ["right"]
  assert result["wall_contact_feet"] == ["right"]
  assert result["pit_contact_feet"] == []
  assert result["failure_reasons"] == ["fail_drop"]
  right = result["feet"]["right"]
  assert right["wall_ticks"] == 2
  assert right["first_wall"]["t_s"] == 0.006
  assert right["lowest_over_gap"]["ankle_edge"]["gap"] == 2
  assert right["lowest_over_gap"]["ankle_edge"]["edge_distance_m"] == pytest.approx(0.07)


def test_first_failure_and_custom_edges():
  rows = _trial()
  rows["left_ankle_x"] = 0.5
  rows["left_pit"][2] = 1
  rows["fail_tilt"][2] = rows["fail_height"][2] = 1
  rows["survived"][2] = 0
  rows["right_wall"][3:] = 1  # post-failure samples are excluded
  result = diagnose_gap(rows, gaps=[(0.4, 0.9)])
  assert result["failure_reasons"] == ["fail_height", "fail_tilt"]
  assert result["pit_contact_feet"] == ["left"]
  assert result["wall_contact_feet"] == []
  assert result["feet"]["left"]["end"]["ankle_edge"]["signed_margin_m"] == pytest.approx(-0.1)


def test_stop_without_fall_and_corrupt_telemetry():
  rows = _trial()
  rows["stop"][-1] = 1
  assert diagnose_gap(rows)["failure_reasons"] == ["stop"]
  with pytest.raises(ValueError, match="intervals"):
    diagnose_gap(rows, [(1, 2), (1.5, 3)])
  with pytest.raises(ValueError, match="500 Hz"):
    diagnose_gap(rows[1:])
  rows["fail_drop"][-1] = 1
  with pytest.raises(ValueError, match="survival"):
    diagnose_gap(rows)
