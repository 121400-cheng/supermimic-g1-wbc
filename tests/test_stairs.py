"""Synthetic 500 Hz traces for ascent diagnostics, independent of mjlab."""

import numpy as np
import pytest

from tools.stairs import FIELDS, diagnose, first_dwell
from tools.stair_front import stair_input


def telemetry():
  n = 100
  data = {key: np.zeros(n) for key in FIELDS}
  data["t"] = np.arange(1, n + 1) * 0.002
  data["survived"][:] = 1
  data["x"][:] = 3.0
  data["trailing_ankle_x"][:] = 2.90
  for side in ("left", "right"):
    data[f"{side}_ankle_x"][:] = 2.90
    data[f"{side}_support_x"][:] = 2.90
    data[f"{side}_sole_z"][:] = 0.40
    data[f"{side}_support_fz"][:] = 120.0
  return data


def test_dwell_resets_at_an_interruption():
  assert first_dwell(np.ones(19)) is None
  assert first_dwell(np.r_[np.ones(19), 0, np.ones(20)]) == 20


def test_ankle_crossing_and_short_load_do_not_establish_support():
  data = telemetry()
  data["left_support_x"][:] = 1.055  # too close to the edge
  data["right_support_fz"][19:] = 19.9
  row = diagnose(data, 1.05, 0.34, 0.08, 100)
  assert row["first_ankle_cross_s"] == 0.002
  assert row["first_load_s"] is None and not row["completed"]


def test_success_requires_both_supported_and_upright_on_platform():
  data = telemetry()
  row = diagnose(data, 1.05, 0.34, 0.08, 100)
  assert row["levels_loaded"] == 5 and row["completed"]
  data["right_sole_z"][:] = 0.1
  row = diagnose(data, 1.05, 0.34, 0.08, 100)
  assert row["both_first"] and not row["both_summit"] and not row["completed"]
  data["right_sole_z"][:] = 0.4
  data["survived"][-1] = 0
  row = diagnose(data, 1.05, 0.34, 0.08, 100)
  assert row["both_summit"] and row["fell"] and not row["completed"]


def test_malformed_or_short_record_cannot_pass():
  data = telemetry()
  with pytest.raises(ValueError, match="early exit"):
    diagnose(data, 1.05, 0.34, 0.08, 101)
  data["t"][50] = data["t"][49]
  with pytest.raises(ValueError, match="500 Hz"):
    diagnose(data, 1.05, 0.34, 0.08, 100)


def test_rise_gate_requires_broad_positive_relative_step_and_only_lowers_height():
  obs = np.zeros((6, 997), dtype=np.float32)
  obs[:, 933] = 0.73
  obs[5, 933] = 0.57
  scan = obs[:, 934:].reshape(6, 7, 9)
  scan[0, :, 4:] = 0.08
  scan[1, 3, 4:] = 0.08  # isolated row
  scan[2, :, 4:] = -0.60
  scan[3] = 0.09  # constant relative offset
  scan[4, :, 2] = -0.60
  scan[5, :, 4:] = 0.08
  out = stair_input(obs)
  assert np.count_nonzero(out != obs) == 1
  assert out[0, 933] == pytest.approx(0.64)
