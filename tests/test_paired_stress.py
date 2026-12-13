import numpy as np
import pytest

from cpp_deploy.run_sil import PROFILES, summarize
from tools.paired_stress import cases, stats


def test_new_cases_are_paired_without_development_seeds_or_commands():
  items = list(cases())
  assert len(items) == len(set(items)) == 58
  assert all(seed not in {11, 29, 47} for *_, seed in items)
  assert all(vx not in {0.75, 0.8} for _, _, _, _, vx, *_ in items)
  assert sum(s == "gap" for _, s, *_ in items) == 30
  assert all(off != 0 for _, s, _, off, *_ in items if s == "gap")


def test_counting_gains_requires_a_matched_failure():
  def result(ok):
    return dict(passed=ok, completed=True, fall=False, stop=False, max_lateral_m=0.1)
  rows = [{"reference": result(old), "terrain": result(new)}
          for old, new in [(True, False), (True, True), (False, True), (False, True)]]
  paired = stats(rows)
  assert paired["gained"] == 2 and paired["lost"] == 1
  assert paired["reference"]["passes"] == 2 and paired["terrain"]["passes"] == 3


def log(n):
  fields = ("t x y yaw vx_heading survived stop trailing_ankle_x peak_ratio saturated policy_seq "
            "sensor_age_us action_age_us applied_age_us scan_age_us late_us send_age_us rx_fault").split()
  a = np.zeros(n, dtype=[(k, "f8") for k in fields])
  a["t"] = (np.arange(n)+1) / 500
  a["survived"] = 1
  return a


def test_shifted_course_uses_its_own_command_and_last_edge():
  a = log(3500)
  a["x"] = 0.55 * a["t"]
  a["vx_heading"] = 0.55
  a["trailing_ankle_x"] = 3.10
  assert summarize(a, "gap", PROFILES["imu"], command=(7, 0.55))["passed"]
  assert not summarize(a, "gap", PROFILES["imu"], command=(7, 0.55),
                       gaps=[(1.3, 1.5), (2.87, 3.16)])["passed"]


@pytest.mark.parametrize("name,n,field", [
  ("expired_source", 32, "applied_age_us"), ("stale_command", 531, "send_age_us")])
def test_receiver_fault_timing_is_checked_independently(name, n, field):
  a = log(n)
  a["stop"][-1] = a["rx_fault"][-1] = 1
  a[field][-1] = 62000
  assert summarize(a, "flat", PROFILES[name])["passed"]
  a["rx_fault"][-1] = 0
  assert not summarize(a, "flat", PROFILES[name])["passed"]
