"""Paired delay comparisons are keyed by model and course, not output order."""

import pytest

from tools.ascent_delay import CELLS, METRICS, aggregate, check


def fixtures():
  cases = ((88, 47), (98, 63), (112, 47))
  rows = []
  for (x, v), outcomes in zip(cases, ((1, 0, 1, 0), (0, 1, 0, 0), (1, 1, 1, 1))):
    for (s, a), outcome in zip(CELLS, outcomes):
      row = dict(actor="initial", approach_cm=x, speed_cm_s=v, sensor_ms=s, actuator_ms=a)
      row.update({k: bool(outcome) for k in METRICS})
      rows.append(row)
  return rows, cases


def test_delay_aggregation_is_paired_and_order_independent():
  rows, cases = fixtures()
  summary = aggregate(rows[::-1], ("initial",), cases)
  assert summary["counts"]["passed"] == [2, 2, 2, 1]
  change = summary["paired"]["passed"]
  assert change["sensor_at_0"] == {"gained": 1, "lost": 1}
  assert change["actuator_at_0"] == {"gained": 0, "lost": 0}
  assert change["interaction_count"] == -1


def test_missing_or_repeated_cells_fail():
  rows, cases = fixtures()
  with pytest.raises(ValueError, match="Incomplete"):
    aggregate(rows[:-1], ("initial",), cases)
  with pytest.raises(ValueError, match="Duplicate"):
    aggregate(rows + rows[:1], ("initial",), cases)


def test_reject_modified_reference(tmp_path):
  path = tmp_path / "test.csv"
  path.write_bytes(b"changed")
  with pytest.raises(ValueError, match="Hash mismatch"):
    check(path, "0" * 64)
