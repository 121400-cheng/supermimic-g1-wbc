"""Offline experiment integrity tests. No device, simulator or policy weights required."""
from copy import deepcopy
from dataclasses import asdict

import numpy as np
import pytest

from cpp_deploy.run_sil import PROFILES
from tools.check_sil_evidence import acceptance_keys
from tools.drift_probe import measure
from tools.gyro_probe import cases, validation_cases
from tools.report_progress import brief, compatible
from tools.verify_stride_traces import sensor_bytes


def test_reference_criteria_have_stable_denominators():
  seeds = [11, 29, 47]
  flat = set(acceptance_keys("flat", seeds))
  gap = set(acceptance_keys("gap", seeds))
  assert len(flat) == 49 and len(gap) == 25 and not flat.intersection(gap)
  assert all(model == "perceptive.onnx" for model, *_ in gap)
  assert len([k for k in gap if not PROFILES[k[2]].async_clock]) == 21
  assert all(k[2] not in ("open", "zero", "shuffle") for k in flat | gap)
  with pytest.raises(ValueError):
    list(acceptance_keys("flat", [11, 11, 29, 47]))


@pytest.mark.parametrize("field", ["seeds", "binary_sha256", "models", "commands", "profiles", "scene_sha256"])
def test_comparison_rejects_unmatched_inputs(field):
  a = dict(controller="reference", controller_flags=[], complete=True, mujoco="4", ort="1",
           seeds=[11, 29, 47], binary_sha256={"file": "1"}, runner_sha256="1", commands={"flat": .75},
           models={"actor": "1"}, scene_sha256={"flat": "1"}, profiles={"imu": asdict(PROFILES["imu"])})
  b = deepcopy(a)
  compatible(a, b, "reference")
  if field == "seeds":
    b[field].reverse()
  else:
    b[field][next(iter(b[field]))] = "changed"
  with pytest.raises(ValueError):
    compatible(a, b, "reference")


def test_long_probe_detects_late_drift_and_keeps_clean_contact_separate():
  fields = ("t x y yaw vx_heading survived stop trailing_ankle_x peak_ratio saturated policy_seq "
            "sensor_age_us action_age_us applied_age_us scan_age_us late_us estimated_y").split()
  data = np.zeros(15000, dtype=[(f, "f8") for f in fields])
  data["t"] = (np.arange(15000) + 1) / 500
  data["x"] = .75 * data["t"]
  data["vx_heading"] = .75
  data["survived"] = 1
  data["y"][3200:] = -.26
  scores = measure(data, PROFILES["imu"], .75)
  assert scores["first_outside_s"] == 6.402
  assert scores["windows"]["6"]["passed"] and not scores["windows"]["30"]["passed"]
  row = dict(scores["windows"]["6"], scene="gap", wall_contact_feet=["right"], pit_contact_feet=[], csv_sha256="1")
  assert brief(row)["passed"] and not brief(row)["clean_pass"]
  row["wall_contact_feet"] = []
  assert brief(row)["clean_pass"]
  row["pit_contact_feet"] = ["left"]
  assert not brief(row)["clean_pass"]


def test_calibration_includes_zero_and_reversed_bias_for_each_unseen_seed():
  probes = list(cases())
  assert len(probes) == len(set(probes)) == 24
  for name in ("blind", "perceptive"):
    for seed in (101, 307, 509):
      assert {np.sign(z) for n, s, z, noise in probes if n == name and s == seed and noise} == {-1, 0, 1}
  final = list(validation_cases())
  assert len(final) == len(set(final)) == 30
  assert {s for _, s, *_ in probes}.isdisjoint(s for _, s, *_ in final)
  assert all(noise for *_, noise in final)


def test_command_replay_never_gets_recorded_commands_or_actions():
  trace = dict(joint_names=np.array([f"joint{i}" for i in range(29)]),
               timestamp_us=np.array([0, 2000], dtype="<u8"))
  for k, d in (("projected_gravity", 3), ("imu_ang_vel", 3), ("q", 29), ("dq", 29), ("scan", 63)):
    trace[k] = np.zeros((2, d), dtype="<f4")
  before = sensor_bytes(trace, 2, 997)
  trace.update(cmd=np.ones((2, 4)), raw_action=np.ones((2, 29)), q_des=np.ones((2, 29)))
  assert before == sensor_bytes(trace, 2, 997)
  blind = sensor_bytes(trace, 2, 934)
  trace["scan"][0, 0] = -.6
  assert before != sensor_bytes(trace, 2, 997) and blind == sensor_bytes(trace, 2, 934)
  trace["timestamp_us"] = trace["timestamp_us"][::-1]
  with pytest.raises(ValueError):
    sensor_bytes(trace, 2, 997)
