"""Offline sensor replay contracts. The native binary is exercised separately in CI."""

import io

import numpy as np
import pytest

pytest.importorskip("onnxruntime")
from cpp_deploy.verify_replay import (
  NO_SCAN_TIMESTAMP, OUTPUT, compare, fault_cases, pack_frames, recorded_outputs, reference, synthetic_trace,
)


class CounterPolicy:
  """Predict a distinct constant each policy tick to expose history shifts."""

  def __init__(self, dim):
    self.shape = [1, dim]
    self.calls = 0

  def get_inputs(self):
    return [self]

  def run(self, outputs, inputs):
    assert outputs == ["actions"]
    assert list(inputs["obs"].shape) == self.shape
    self.calls += 1
    return [np.full((1, 29), self.calls, dtype=np.float32)]


@pytest.mark.parametrize("dim", (934, 997))
def test_replay_packs_term_history_and_holds_actions(dim):
  default_q = np.arange(29, dtype=np.float32) / 32
  scale = np.full(29, 0.25, dtype=np.float32)
  trace = synthetic_trace(default_q, n=111)
  trace["now_us"] = trace["timestamp_us"]
  trace["timestamp_us"] = np.maximum(0, trace["now_us"] - 8000)
  frames = pack_frames(trace, dim, [])
  policy = CounterPolicy(dim)
  output = list(reference(policy, frames, (default_q, scale)))
  assert policy.calls == 12
  np.testing.assert_array_equal(output[0][0][:30], np.tile(frames["projected_gravity"][0], 10))
  assert output[9][0] is None
  np.testing.assert_array_equal(output[9][2], default_q + scale)
  np.testing.assert_array_equal(output[10][2], default_q + scale * 2)

  obs = output[110][0]
  np.testing.assert_array_equal(obs[60:350].reshape(10, 29), frames["q"][20::10] - default_q)
  np.testing.assert_array_equal(obs[350:640].reshape(10, 29), frames["dq"][20::10])
  np.testing.assert_array_equal(obs[640:930], np.repeat(np.arange(2, 12), 29))
  np.testing.assert_array_equal(obs[930:934], frames["cmd"][110])
  if dim == 997:
    np.testing.assert_array_equal(obs[934:], frames["scan"][110])


def test_replay_rejects_incompatible_sensor_trace():
  trace = synthetic_trace(np.zeros(29))
  trace["joint_names"] = np.array(["a", "b"])
  with pytest.raises(ValueError, match="joint_names"):
    pack_frames(trace, 997, ["b", "a"])
  del trace["joint_names"], trace["scan"]
  with pytest.raises(ValueError, match="scan"):
    pack_frames(trace, 997, [])
  trace["timestamp_us"][3] = 0
  with pytest.raises(ValueError, match="monotone"):
    pack_frames(trace, 934, [])


@pytest.mark.parametrize("with_clock", [False, True])
def test_optional_scan_clock_and_independent_watchdogs(with_clock):
  trace = synthetic_trace(np.zeros(29), n=49)
  trace["now_us"] = trace["timestamp_us"]
  trace["timestamp_us"] = np.maximum(0, trace["now_us"] - 8000)
  if with_clock:
    trace["scan_timestamp_us"] = trace["now_us"] // 20_000 * 20_000
  else:
    del trace["scan_timestamp_us"]
  archive = io.BytesIO()
  np.savez(archive, **trace)
  archive.seek(0)
  with np.load(archive, allow_pickle=False) as saved:
    frames = pack_frames(saved, 997, [])
    blind_frames = pack_frames(saved, 934, [])
  np.testing.assert_array_equal(frames["timestamp_us"], trace["timestamp_us"])
  expected = trace.get("scan_timestamp_us", NO_SCAN_TIMESTAMP)
  np.testing.assert_array_equal(frames["scan_timestamp_us"], expected)
  assert frames.dtype.itemsize == 548
  assert frames.dtype.fields["scan_timestamp_us"][1] == 540
  assert "scan_timestamp_us" not in blind_frames.dtype.names
  assert "stale_scan" not in fault_cases(blind_frames[:1])

  faults = fault_cases(frames[:1])
  delayed, tick = faults["stale_scan"]
  assert tick == 41
  np.testing.assert_array_equal(delayed["timestamp_us"], delayed["now_us"])
  ages = delayed["now_us"] - delayed["scan_timestamp_us"]
  np.testing.assert_array_equal(ages[tick - 1:tick + 2], [80_000, 82_000, 0])
  stale_body, _ = faults["stale"]
  np.testing.assert_array_equal(stale_body["scan_timestamp_us"], stale_body["now_us"])


@pytest.mark.parametrize("bad", [
  [0, 2000], [0, 2000, -1], [0, 2000, 1000], [0, 2001, 4000], [0.0, 2000.0, 4000.0],
])
def test_reject_invalid_scan_timestamp(bad):
  trace = synthetic_trace(np.zeros(29), n=3)
  trace["scan_timestamp_us"] = np.array(bad)
  with pytest.raises(ValueError, match="scan_timestamp_us"):
    pack_frames(trace, 997, [])


def test_replay_detects_disagreement_between_policy_ticks():
  config = (np.zeros(29, dtype=np.float32), np.ones(29, dtype=np.float32))
  frames = pack_frames(synthetic_trace(config[0], n=2), 934, [])
  obs, action, target = next(reference(CounterPolicy(934), frames, config))
  good = np.array((1, 0, action, target), dtype=OUTPUT)
  bad = good.copy()
  bad["q_des"][8] = np.nan
  stream = io.BytesIO(good.tobytes() + obs.tobytes() + bad.tobytes())
  with pytest.raises(AssertionError, match=r"tick 1 q_des\[8\]"):
    compare(stream, CounterPolicy(934), frames, config, {})


@pytest.mark.parametrize("keys", [(), ("raw_action",), ("q_des",), ("raw_action", "q_des")])
def test_optional_recorded_outputs_checked_on_every_tick(keys):
  config = (np.ones(29, dtype=np.float32), np.ones(29, dtype=np.float32))
  trace = synthetic_trace(config[0], n=2)
  targets = {"raw_action": 1.0, "q_des": 2.0}
  for key in keys:
    trace[key] = np.full((2, 29), targets[key], dtype=np.float32)
    trace[key][1, -1] += 2e-6
  archive = io.BytesIO()
  np.savez(archive, **trace)
  archive.seek(0)
  with np.load(archive, allow_pickle=False) as saved:
    frames = pack_frames(saved, 934, [])
    recorded = recorded_outputs(saved, len(frames))
  obs, action, target = next(reference(CounterPolicy(934), frames, config))
  row = np.array((1, 0, action, target), dtype=OUTPUT).tobytes()
  data = row + obs.tobytes() + row
  errors = compare(io.BytesIO(data), CounterPolicy(934), frames, config, {}, recorded)
  assert {k for k in errors if k.startswith("recorded_")} == {f"recorded_{k}" for k in keys}
  for key in keys:
    assert 0 < errors[f"recorded_{key}"] < 1e-5
    recorded[key][1, 5] += 0.1
    with pytest.raises(AssertionError, match=rf"tick 1 recorded_{key}\[5\]"):
      compare(io.BytesIO(data), CounterPolicy(934), frames, config, {}, recorded)
    recorded[key][1, 5] = targets[key]


@pytest.mark.parametrize("bad", [
  np.zeros((2, 28), dtype=np.float32),
  np.zeros((2, 29), dtype=np.float64),
  np.full((2, 29), np.inf, dtype=np.float32),
])
def test_invalid_recorded_output_rejected(bad):
  with pytest.raises(ValueError, match="float32 raw_action"):
    recorded_outputs({"raw_action": bad}, 2)
