"""CPU-only causal, split and first-second adaptation checks without raw telemetry."""

import numpy as np
import pytest

from tools.anchor_history import (
  LAGS_MS, calibrated_history, delay_indices, lag_column, matches_text_hash, residuals, select_model, window,
)
from tools.fit_anchor_g1 import causal_indices


def test_prior_shift_reproduced_without_global_intercept_or_future_state():
  clock = np.arange(1400, dtype=np.int64) * 2_000_000
  clock[800:] += 27_000_000  # a genuine sampling gap, not a uniform lag grid
  command = np.sin(clock / 1e8)
  prefix = command[clock < 1_000_000_000] - 0.12
  aligned, x = calibrated_history(clock, command, prefix)
  column = lag_column(50)
  indices = causal_indices(clock)
  old = command[indices[:, column]] + 0.25
  mask = aligned < 1_000_000_000
  expected = old - np.mean(old[mask] - prefix[indices[mask, 0]])
  np.testing.assert_allclose(x[:, column], expected, atol=1e-14)
  command[850:] += 1e5
  _, changed = calibrated_history(clock, command, prefix)
  np.testing.assert_array_equal(changed[aligned < clock[850]], x[aligned < clock[850]])
  with pytest.raises(ValueError, match="first second"):
    calibrated_history(clock, command, command)


def test_distinct_frequencies_and_history_warmup_do_not_overlap():
  t = np.array([999, 1000, 29999, 30000, 32000, 32199, 32200, 62000,
                64000, 64199, 64200, 94000, 96199, 96200, 125999, 126000]) * 1_000_000
  assert np.flatnonzero(window(t, "fit")).tolist() == [1, 2, 6]
  assert np.flatnonzero(window(t, "test")).tolist() == [10, 13, 14]


def test_identifiable_linear_history_beats_single_shift_and_preserves_constant_angles():
  rng = np.random.default_rng(8)

  def trial():
    x = rng.normal(size=(300, len(LAGS_MS)))
    return x, x[:, 2] * 0.4 + x[:, 4] * 0.6

  model = select_model(trial(), trial(), 40)
  assert sum(model["taps"]) == pytest.approx(1.0)
  x, y = trial()
  err = residuals(x, y, model)
  assert np.mean(err["history"]**2) < np.mean(err["tuned_shift"]**2) / 100
  offset = residuals(x + 3, y + 3, model)
  np.testing.assert_allclose(offset["history"], err["history"], atol=1e-14)
  with pytest.raises(ValueError, match="Unexcited"):
    select_model((np.ones_like(x), y), trial(), 40)


def test_delayed_features_are_never_read_from_the_future():
  t = np.array([0, 2, 4, 16, 18, 20]) * 1_000_000
  scored = t >= 16_000_000
  assert delay_indices(t, scored, 4).tolist() == [2, 2, 3]
  with pytest.raises(ValueError, match="causal"):
    delay_indices(t, scored, -2)


def test_command_hold_obeys_update_clock_and_preserves_position_time():
  t = np.arange(1000, dtype=np.int64) * 2_000_000
  command = np.arange(len(t), dtype=float)
  prefix = command[:500]
  aligned, x = calibrated_history(t, command, prefix, hold_ms=20)
  block = np.flatnonzero(aligned == 1_000_000_000)[0]
  np.testing.assert_allclose(x[block:block + 10, 0], 504.5)
  assert x[block + 10, 0] == pytest.approx(514.5)
  assert x[aligned < 1_000_000_000, 0].mean() == pytest.approx(prefix[100:].mean())


def test_archive_hash_accepts_checkout_line_endings_but_not_content_changes(tmp_path):
  import hashlib

  path = tmp_path / "record.json"
  sha = hashlib.sha256(b"original\r\n").hexdigest()
  path.write_bytes(b"original\n")
  assert matches_text_hash(path, sha)
  path.write_bytes(b"modified\n")
  assert not matches_text_hash(path, sha)
