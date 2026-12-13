"""Synthetic ground truth for the independent 2 ms timing audit."""
import numpy as np
import pytest

pytest.importorskip("onnxruntime")
from tools import audit_alignment as audit


def test_sustained_load_boundaries():
  assert audit.sustained(np.ones(20, dtype=bool))
  assert audit.sustained(np.arange(25) >= 5)
  assert not audit.sustained(np.arange(39) != 19)


def trace(n):
  names = "t x y survived stop trailing_ankle_x vx_heading"
  names += "".join(f" {s}_{key}" for s in ("left", "right") for key in ("support_x", "support_fz", "sole_z", "wall", "pit"))
  d = np.zeros(n, dtype=[(k, "f8") for k in names.split()])
  d["t"] = np.arange(1, n + 1)/500
  d["survived"] = 1
  d["x"] = d["trailing_ankle_x"] = 4
  return d


def test_summit_and_final_position_are_separate():
  d = trace(40)
  c = dict(duration_s=.08, scene="stairs", approach_cm=100, tread_cm=34, height_cm=8)
  for side in ("left", "right"):
    d[side + "_support_x"] = 2.8
    d[side + "_sole_z"] = .4
    d[side + "_support_fz"] = 20
  assert audit.score(d, c, [])["passed"]
  d["trailing_ankle_x"][-1] = 2.5
  result = audit.score(d, c, [])
  assert result["both_summit"] and not result["passed"]
  d["right_support_x"] = 1.2
  result = audit.score(d, c, [])
  assert result["both_first"] and not result["both_summit"]
  d["right_support_fz"][:21] = 0
  assert not audit.score(d, c, [])["both_first"]


def test_gap_contact_and_ankle_clearance():
  d = trace(1000)
  c = dict(duration_s=2, scene="gap", speed_cm_s=80)
  d["vx_heading"] = .8
  assert audit.score(d, c, [[1, 3]])["clean_pass"]
  d["left_wall"][400] = 1
  result = audit.score(d, c, [[1, 3]])
  assert result["passed"] and not result["clean_pass"]
  d["trailing_ankle_x"][-500] = 3
  assert not audit.score(d, c, [[1, 3]])["passed"]
  with pytest.raises(ValueError, match="early termination"):
    audit.score(d[:-1], c, [[1, 3]])


@pytest.mark.parametrize("bad", ["rejected", "scan_age_us", "packet_seq", "action_age_us", "applied_age_us"])
def test_reject_changed_packet_clocks(bad):
  keys = "policy_seq applied_seq sensor_age_us scan_age_us action_age_us applied_age_us send_age_us"
  keys += " dropped rejected stop rx_fault packet_seq"
  d = np.zeros(20, dtype=[(key, "f8") for key in keys.split()])
  d["packet_seq"] = np.arange(1, 21)
  d["policy_seq"] = d["applied_seq"] = np.repeat([1, 2], 10)
  d["action_age_us"] = d["applied_age_us"] = d["scan_age_us"] = np.tile(np.arange(10), 2)*2000
  profile = dict(scan_period_ms=20, sensor_ms=0, actuator_ms=0)
  assert audit.ages(d, profile, 11)["applied_ms"]["max"] == 18
  d[bad][11] += 1
  with pytest.raises(ValueError):
    audit.ages(d, profile, 11)


def test_training_delay_weighted_by_actual_sample_counts():
  config = dict(iters=1, rollout_steps=2, num_envs=2, sensor_delay_ms=[0, 4], action_delay_ms=[0, 20])
  hist = np.zeros((7, 11), dtype=int)
  hist[0, 10], hist[2, 0] = 1, 3
  data = dict(cell_ms=2, policy_samples=4, physics_ticks=40, first_step_observation_max_error=0,
              sample_counts_by_sensor_and_action=hist.tolist())
  result = audit.train_timing(config, data)
  assert (result["sensor_mean_ms"], result["action_mean_ms"], result["total_mean_ms"]) == (3, 5, 8)
  config["action_delay_ms"] = [0]
  with pytest.raises(ValueError, match="configured range"):
    audit.train_timing(config, data)


def test_corrupted_review_and_raw_hashes_rejected(tmp_path):
  out = tmp_path / "review"
  audit.publish([{"ticks": 1}], {"ticks": 1}, out)
  audit.publish([{"ticks": 1}], {"ticks": 1}, out, check=True)
  (out / "scores.csv").write_text("edited")
  with pytest.raises(ValueError, match="scores.csv"):
    audit.publish([{"ticks": 1}], {"ticks": 1}, out, check=True)
  record = dict(actor="actor", case="case", csv="actor/case.csv", csv_sha256="000")
  (tmp_path / "actor").mkdir()
  (tmp_path / record["csv"]).write_bytes(b"edited")
  with pytest.raises(ValueError, match="actor/case.csv"):
    audit.trial(tmp_path, record, {"case": "case"}, {})
