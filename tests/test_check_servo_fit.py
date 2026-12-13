"""Synthetic fixtures for the frozen V1 servo audit, without the external recordings."""
import json

import numpy as np
import pytest

from tools import check_servo_fit as audit


def test_windows_follow_irregular_clock_and_exclude_right_edge():
  t = np.array([0, 200, 999, 1000, 64200, 93999, 94000, 96200, 125999, 126000], dtype=np.int64) * 10**6
  cut, ids = audit.indices(t, "multisine")
  assert cut == 3
  np.testing.assert_array_equal(ids, [4, 5, 7, 8])
  np.testing.assert_array_equal(audit.indices(t, "multi")[1], np.arange(3, 10))
  with pytest.raises(ValueError, match="Missing C"):
    audit.indices(t[:-1], "multisine")
  with pytest.raises(ValueError, match="timestamps"):
    audit.indices(np.r_[t, t[-1]], "step")


def test_only_prefix_for_prediction_and_ensemble_before_scoring(monkeypatch):
  t = np.array([0, 200, 600, 1000, 1500], dtype=np.int64) * 10**6
  u = np.arange(5, dtype=float)
  q = np.array([123., 4., 5., 6., 8.])

  def predict(times, commands, prefix, params):
    np.testing.assert_array_equal(prefix, q[:3])
    assert not np.shares_memory(prefix, q)
    y = {a: commands[:, None] for a in audit.ARMS}
    for a in ("actuator", "residual"):
      y[a] = commands[:, None] + [0., 3., 6.]
    return y

  monkeypatch.setattr(audit.assess_servos, "predict", predict)
  errors = audit.residuals(t, u, q, "step", {}, {"taps": [1.] + [0.] * 20})
  np.testing.assert_array_equal(errors["legacy_fir"], [0., -1.])
  np.testing.assert_array_equal(errors["residual"], [0., -1.])
  np.testing.assert_array_equal(errors["residual_1701"], [-3., -4.])
  np.testing.assert_array_equal(errors["residual_9157"], [3., 2.])
  assert "legacy_fir" not in audit.residuals(t, u, q, "multi", {}, None)


def test_sample_and_trial_denominators_and_strict_paired_wins():
  x = {k: np.array([1.]) for k in audit.ARMS}
  y = {k: np.repeat(3., 3) for k in audit.ARMS}
  y["residual"] = np.repeat(-1., 3)
  out = audit.aggregate([x, y], True)
  assert out["samples"] == 4 and out["joint_trials"] == 2
  assert out["rmse"]["physics"] == pytest.approx(np.sqrt(7))
  assert out["macro_rmse"]["physics"] == 2
  assert out["p95_abs"]["residual"] == 1
  assert out["paired_wins"]["residual"]["physics"] == 1
  assert out["paired_wins"]["physics"]["actuator"] == 0
  for bad in ([], [x, {}], [x, dict(x, fir=np.ones(2))], [x, dict(x, fir=np.array([np.nan]))]):
    with pytest.raises(ValueError):
      audit.aggregate(bad)


def test_reject_test_file_in_development_set(tmp_path):
  pytest.importorskip("pyarrow")
  dev = [{"file": str(i)} for i in range(12)]
  held = [{"file": str(i)} for i in range(11, 50)]
  with pytest.raises(ValueError, match="overlapping"):
    audit.inventory(tmp_path, {"trials": dev}, held)


def test_reject_changed_frozen_manifest(tmp_path):
  (tmp_path / "models").mkdir()
  (tmp_path / "models" / "manifest.json").write_bytes(b"{}")
  with pytest.raises(ValueError, match="V1 manifest"):
    audit.frozen(tmp_path, tmp_path / "legacy.json")


def test_publish_only_verified_originals_and_never_replace(tmp_path):
  source, dest = tmp_path / "test", tmp_path / "review"
  source.mkdir()
  (source / "summary.json").write_bytes(b"{}")
  (source / "joint_scores.csv").write_bytes(b"header\n")
  result = dict(passed=True, max_csv_abs_error=0., summary_sha256=audit.sha(source / "summary.json"),
                scores_sha256=audit.sha(source / "joint_scores.csv"))
  with pytest.raises(ValueError, match="joint_scores.csv"):
    audit.publish(tmp_path, dest, dict(result, scores_sha256="bad"))
  assert not dest.exists()
  audit.publish(tmp_path, dest, result)
  audit.publish(tmp_path, dest, dict(result, max_csv_abs_error=1e-15))
  assert json.loads((dest / "audit.json").read_bytes()) == result
  (dest / "joint_scores.csv").write_bytes(b"tampered")
  with pytest.raises(ValueError, match="joint_scores.csv"):
    audit.publish(tmp_path, dest, result)
  assert (dest / "joint_scores.csv").read_bytes() == b"tampered"
