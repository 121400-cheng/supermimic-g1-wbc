"""Trace parity checks without mjlab, external checkpoints, or a running simulator."""

import numpy as np
import pytest

from cpp_deploy.verify_replay import pack_frames, synthetic_trace
from tools import verify_actor_traces as replay


def _trace():
  default = np.arange(29, dtype=np.float32) * 0.01
  trace = synthetic_trace(default, n=106)  # includes an incomplete final period
  action = np.repeat(np.arange(1, 12, dtype=np.float32), 10)[:106]
  trace["raw_action"] = np.tile(action[:, None], (1, 29))
  trace["q_des"] = default + trace["raw_action"] * 0.5
  names = [f"joint_{i}" for i in range(29)]
  return trace, pack_frames(trace, 997, names), (997, names, default, np.full(29, 0.5, np.float32))


def test_replay_history_uses_previous_action_only():
  trace, frames, (_, _, default, _) = _trace()
  history = replay._history(frames, trace["raw_action"], default)
  assert history.shape == (11, 10, 93)
  np.testing.assert_array_equal(history[0], np.repeat(history[0, :1], 10, axis=0))
  np.testing.assert_array_equal(history[:, -1, 6:35], frames["q"][::10] - default)
  np.testing.assert_array_equal(history[:, -1, 64:], np.arange(11)[:, None].repeat(29, axis=1))
  np.testing.assert_array_equal(history[-1, :, 64], np.arange(1, 11))
  trace["raw_action"][9, 0] = 5.0
  with pytest.raises(ValueError, match="held"):
    replay._history(frames, trace["raw_action"], default)


def test_replay_checks_q_des_and_sensor_hash(monkeypatch, tmp_path):
  trace, frames, config = _trace()
  path = tmp_path / "example.npz"
  trace["q_des"][100, 2] += 0.125
  np.savez(path, **trace)
  ep = dict(
    trace=path.name, model="perceptive.onnx", scene="flat", profile="imu", seed=1,
    ticks=106, last_policy_seq=11,
    replay=dict(ticks=106, policy_ticks=11, model_sha256="model", sensor_frames_sha256=replay._sha(frames)),
  )
  monkeypatch.setattr(replay, "_predict", lambda actor, history, rows: history[:, -1, 64:] + 1)
  result = replay._episode(ep, path, None, config, "model")
  assert result["policy_frames"] == 11
  assert result["max_abs_raw_action"] == 0.0
  assert result["max_abs_q_des"] == pytest.approx(0.125)
  assert result["worst_q_des"] == {"tick": 100, "joint": "joint_2"}
  assert not result["passed"]
  trace["scan"][0, 0] += 0.1
  np.savez(path, **trace)
  with pytest.raises(ValueError, match="SHA-256"):
    replay._episode(ep, path, None, config, "model")
