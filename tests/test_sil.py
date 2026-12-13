"""Acceptance checks on synthetic telemetry, independent of GPU and MuJoCo."""
import numpy as np
import pytest

from cpp_deploy.run_sil import PROFILES, summarize


def telemetry(count):
  fields = ("t x y yaw vx_heading survived stop trailing_ankle_x peak_ratio saturated policy_seq "
            "sensor_age_us action_age_us applied_age_us scan_age_us late_us").split()
  rows = np.zeros(count, dtype=[(key, "f8") for key in fields])
  rows["t"] = (np.arange(count) + 1) / 500
  rows["x"] = rows["t"] * 0.75
  rows["trailing_ankle_x"] = rows["x"] - 0.3
  rows["survived"] = 1
  rows["vx_heading"] = 0.75
  rows["policy_seq"] = np.arange(count) // 10 + 1
  return rows


def test_gap_clearance_uses_both_ankles_for_last_second():
  rows = telemetry(3500)
  assert summarize(rows, "gap", PROFILES["imu"])["passed"]
  rows["trailing_ankle_x"][-500] = 3.06
  result = summarize(rows, "gap", PROFILES["imu"])
  assert result["completed"] and not result["passed"]


@pytest.mark.parametrize("field,value", [("y", 0.251), ("vx_heading", 0.5), ("x", 0),
                                          ("survived", 0), ("stop", 1)])
def test_flat_requires_tracking_distance_and_completion(field, value):
  rows = telemetry(3000)
  assert summarize(rows, "flat", PROFILES["imu"])["passed"]
  rows[field] = value
  assert not summarize(rows, "flat", PROFILES["imu"])["passed"]
  assert not summarize(telemetry(2999), "flat", PROFILES["imu"])["passed"]


@pytest.mark.parametrize("name,count,age,field", [
  ("stale", 531, 62000, "sensor_age_us"), ("stale_scan", 532, 82000, "scan_age_us"),
])
def test_fault_must_latch_on_expected_tick(name, count, age, field):
  rows = telemetry(count)
  rows["stop"][-1] = 1
  rows[field][-1] = age
  result = summarize(rows, "flat", PROFILES[name])
  assert result["passed"] and not result["completed"]
  rows[field][-1] -= 2000
  assert not summarize(rows, "flat", PROFILES[name])["passed"]
  rows["stop"][-1] = 0
  assert not summarize(rows, "flat", PROFILES[name])["passed"]


def test_corrupt_log_rejected():
  rows = telemetry(3000)
  rows["t"][100] += 0.002
  with pytest.raises(ValueError, match="discontinuity"):
    summarize(rows, "flat", PROFILES["imu"])
  rows["x"][55] = np.nan
  with pytest.raises(ValueError, match="non-finite"):
    summarize(rows, "flat", PROFILES["imu"])
