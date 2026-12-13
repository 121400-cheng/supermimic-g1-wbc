"""Small fixtures for split isolation and synchronized 2 ms command coverage."""
import numpy as np
import pytest

pytest.importorskip("onnxruntime")
pa = pytest.importorskip("pyarrow")
import pyarrow.parquet as pq
from tools import servo_coverage as sc


def test_no_response_queries_on_test_or_transfer(tmp_path):
  for name in ("g1-leg-single-joint-knee-multisine-pose-c-test.parquet",
               "g1-leg-multijoint-wave-chirp-pose-a-test.parquet"):
    with pytest.raises(ValueError, match="forbidden"):
      sc.signals(tmp_path / name, response_origin=0)


def test_label_projection_uses_exact_development_windows(tmp_path):
  path = tmp_path / "g1-leg-single-joint-knee-multisine-pose-b-test.parquet"
  clock = np.array([0, 1000, 29999, 30000, 32200, 61999, 62000, 64200, 94000, 96200, 125999, 126000]) * 10**6
  origin = 1700000000000000000
  names = [f"{j}/{k}" for j in sc.JOINTS for k in sc.COMMAND + sc.LABELS]
  table = pa.table({"time_ns": np.repeat(clock + origin, len(names)), "field": names * len(clock),
                    "value": np.tile(np.arange(len(names), dtype=float), len(clock))})
  pq.write_table(table, path)
  t, cmd = sc.signals(path)
  assert cmd.shape == (len(clock), 6, 1)
  times, labels = sc.signals(path, response_origin=origin)
  assert labels.shape == (4, 6, len(sc.LABELS))
  assert np.array_equal(times, t[[1, 2, 4, 5]])
  assert np.array_equal(np.concatenate(sc.windows(t, "b")), [1, 2, 4, 5])
  assert np.array_equal(np.concatenate(sc.windows(t, "c")), [7, 9, 10])


def test_delay_features_do_not_bridge_wide_gaps():
  t = np.array([0, 2, 20, 23, 60, 80]) * 10**6
  u = np.tile(np.arange(len(t))[:, None], (1, 6))
  x = sc.features(t, u)
  np.testing.assert_array_equal(x[:, 0], [[2, 2], [3, 2], [5, 1]])


def test_fixture_coverage_keeps_postures_separate():
  a = np.array([np.zeros((6, 2)), np.ones((6, 2))])
  b = a + 3
  x = np.zeros((4, 6, 2))
  x[1] = 3
  x[2] = 2
  x[3, 0] = [1, 3]  # Each feature individually in bounds, but never in the same posture.
  result = sc.coverage(x, [a, b])
  assert result["outside_by_feature"] == {"target": 6, "delta20": 6}
  assert result["outside_joint_box"] == 7
  assert result["outside_any_joint"] == 2


def test_fifo_reconstruction_indexes_actual_received_command():
  trace = np.zeros(12, dtype=sc.TRACE)
  trace["now_us"] = np.arange(12) * 2000
  trace["timestamp_us"] = np.maximum(0, np.arange(12) - 4) * 2000
  trace["q_des"][:, 6] = np.arange(12) + 50
  trace["q"][:, 6] = np.maximum(0, np.arange(12) - 4)
  packets = np.maximum(0, np.arange(12) - 3)
  t, u, q, _ = sc.align(trace, packets, 4, [6], np.zeros(29))
  assert len(t) == 8
  np.testing.assert_array_equal(q[:, 0], np.arange(8))
  np.testing.assert_array_equal(u[:, 0], [0, 0, 0, 0, 50, 51, 52, 53])
  packets[-1] -= 1
  with pytest.raises(ValueError, match="sequence"):
    sc.align(trace, packets, 4, [6], np.zeros(29))
