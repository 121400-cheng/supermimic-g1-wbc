"""Independent receiver timing, packet selection and torque response checks."""

from hashlib import sha256
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("onnxruntime")
from cpp_deploy.verify_replay import pack_frames
from tools.verify_motor_traces import compare, motor_alpha, packet_schedule, verify_transport


def test_jitter_coalescing_and_late_arrivals():
  # Scalar MT19937 seed 11, delays 0..4 ticks. Absolute delivery ticks are
  # 0,1,2,6,6,5,9,11,10,9,12,12,12,17. Packet 6 overtakes packets 4 and 5.
  seq, dropped, rejected = packet_schedule(14, {"actuator_ms": 4, "jitter_ms": 4}, 11)
  np.testing.assert_array_equal(seq, [1, 2, 3, 3, 3, 6, 6, 6, 6, 10, 10, 10, 13, 13])
  np.testing.assert_array_equal(rejected, [0, 0, 0, 0, 1, 1, 2, 2, 2, 3, 4, 6, 7, 7])
  assert not dropped.any()
  seq, dropped, rejected = packet_schedule(
    14, {"actuator_ms": 4, "jitter_ms": 4, "drop_at_ms": 4, "drop_ms": 6}, 11)
  np.testing.assert_array_equal(seq, [1, 2, 2, 2, 2, 6, 6, 6, 6, 10, 10, 10, 13, 13])
  assert dropped[-1] == 3 and rejected[-1] == 5


def _burst_log():
  profile = {"actuator_ms": 4, "sensor_ms": 2, "drop_at_ms": 4, "drop_ms": 6}
  fields = ("t x saturated stop rx_fault packet_seq applied_seq policy_seq sensor_age_us "
            "action_age_us applied_age_us send_age_us dropped rejected").split()
  data = np.zeros(14, dtype=[(k, "f8") for k in fields])
  t = np.arange(len(data)) * 2000
  data["t"] = (t + 2000) * 1e-6
  data["sensor_age_us"][1:] = 2000
  data["packet_seq"] = [0, 0, 1, 2, 2, 2, 2, 6, 7, 8, 9, 10, 11, 12]
  data["dropped"] = [0, 0, 1, 2] + [3] * 10
  data["policy_seq"] = [1] * 10 + [2] * 4
  data["applied_seq"] = [0, 0] + [1] * 10 + [2, 2]
  data["action_age_us"] = t
  data["action_age_us"][10:] -= 18_000
  data["applied_age_us"][2:12] = t[2:12]
  data["applied_age_us"][12:] = [6000, 8000]
  data["send_age_us"] = [0, 2000, 4000, 4000, 6000, 8000, 10000] + [4000] * 7
  return data, np.maximum(0, t - 2000), profile


def test_burst_packet_validation():
  data, stamps, profile = _burst_log()
  ids, stats = verify_transport(data, stamps, profile, 11)
  assert ids[6] == 2 and ids[7] == 6
  assert stats["dropped_packets"] == 3 and stats["max_send_age_us"] == 10000
  assert stats["max_applied_age_us"] == 22000


@pytest.mark.parametrize(("field", "value"), [
  ("packet_seq", 8), ("packet_seq", 1), ("packet_seq", 3), ("packet_seq", 2.5),
  ("applied_age_us", 0), ("send_age_us", 0), ("applied_seq", 2), ("sensor_age_us", 0),
  ("action_age_us", 0), ("dropped", 2), ("rejected", 1),
])
def test_rejects_corrupted_receive_trace(field, value):
  data, stamps, profile = _burst_log()
  data[field][6] = value
  with pytest.raises(ValueError, match=field):
    verify_transport(data, stamps, profile, 11)


@pytest.mark.parametrize("tau", [-1, 101, float("nan"), float("inf")])
def test_invalid_motor_time_constant(tau):
  with pytest.raises(ValueError):
    motor_alpha(0.002, tau)


def test_logged_targets_are_held_clipped_then_filtered(tmp_path):
  # Hold state fixed so the applied torque sequence can be checked analytically.
  data, stamps, profile = _burst_log()
  profile["motor_tau_ms"] = 4
  config = np.zeros((4, 29), np.float32)
  config[2] = 1
  names = [str(i) for i in range(29)]
  state = SimpleNamespace(qpos=np.zeros(36), qvel=np.zeros(35), qfrc_applied=np.zeros(35))
  m = SimpleNamespace(opt=SimpleNamespace(timestep=.002), jnt_qposadr=np.arange(7, 36),
                      jnt_dofadr=np.arange(6, 35), actuator_trnid=np.arange(29)[:, None],
                      actuator_forcerange=np.tile([-1, 1], (29, 1)),
                      joint=lambda name: SimpleNamespace(id=int(name.split("/")[1])))
  torque = []
  mj = SimpleNamespace(MjData=lambda _: state, mj_forward=lambda m, d: None,
                       mj_step=lambda m, d: torque.append(d.qfrc_applied[6]))
  targets = np.zeros((len(data), 29), np.float32)
  targets[1:5, 0] = [4, -4, -4, -4]  # +4 clipped to +1, all negative commands dropped
  data["saturated"][3:7] = 1
  src = dict(timestamp_us=stamps, projected_gravity=np.tile([0, 0, -1], (len(data), 1)),
             imu_ang_vel=np.zeros((len(data), 3)), q=np.zeros_like(targets), dq=np.zeros_like(targets),
             cmd=np.zeros((len(data), 4)), q_des=targets)
  np.savez(tmp_path / "test.npz", **src)
  path = tmp_path / "test.csv"
  np.savetxt(path, data, header=",".join(data.dtype.names), delimiter=",", comments="")
  episode = dict(trace="test.npz", csv=path.name, profile="burst", seed=11,
                 csv_sha256=sha256(path.read_bytes()).hexdigest(),
                 replay={"sensor_frames_sha256": sha256(pack_frames(src, 934, names)).hexdigest()})
  report = compare(m, mj, episode, profile, tmp_path, (934, names, config))
  assert report["passed"] and report["saturated_joint_ticks"] == 4
  np.testing.assert_allclose(torque[3:7], 1 - np.exp(-np.arange(1, 5) / 2))
  np.testing.assert_allclose(torque[7:], torque[6] * np.exp(-np.arange(1, 8) / 2))
