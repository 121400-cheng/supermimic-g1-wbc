"""Independent timing replay checks using synthetic 500 Hz command logs."""

import csv
import numpy as np
import pytest

from tools import eval_alignment, replay_waits
from tools.recheck_adaptation import check_order, clocks


def test_cross_product_requires_unique_actors_and_cases():
  actors = {"base_s1", "base_s2"}
  cases = [dict(case="a"), dict(case="b")]
  rows = [dict(c, actor=a) for a in actors for c in cases]
  check_order(rows[::-1], actors, cases)
  for broken in (rows[:-1], rows + [rows[0]], rows[:-1] + [rows[0]]):
    with pytest.raises(ValueError, match="trial"):
      check_order(broken, actors, cases)


def log(path, data):
  with path.open("w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(data)
    writer.writerows(zip(*data.values()))


@pytest.mark.parametrize("profile,first", [("clean", 0), ("fixed", 4), ("play", 4), ("combined", 4), ("wait", 7)])
def test_clock_reconstruction(tmp_path, profile, first):
  waits = np.array([3, 8, 1, 9])
  used = waits if profile == "wait" else waits*0
  link = eval_alignment.PROFILES["clean"] if profile == "clean" else eval_alignment.FIXED
  ticks = 33
  data = replay_waits.timeline(ticks, link, used)
  data.update({name: np.zeros(ticks) for name in ("dropped", "rejected", "rx_fault", "stop",
                                                   "fail_drop", "fail_height", "fail_tilt")})
  data.update(t=np.arange(1, ticks+1)/500, survived=np.ones(ticks))
  path = tmp_path/"log.csv"
  log(path, data)
  result = clocks(path, profile, waits)
  assert result["timing"]["first_effect_tick"] == first and result["ticks"] == ticks
  for key in ("policy_seq", "packet_seq", "applied_seq", "applied_age_us", "sensor_age_us"):
    data[key][17] += 1
    log(path, data)
    with pytest.raises(ValueError, match=key):
      clocks(path, profile, waits)
    data[key][17] -= 1
  data["fail_drop"][-1] = 1
  log(path, data)
  with pytest.raises(ValueError, match="terminal"):
    clocks(path, profile, waits)
  data["survived"][-1] = 0
  log(path, data)
  assert clocks(path, profile, waits)["drop"]
