"""Small synthetic host traces with a non-monotone series of policy waits."""

import pytest

from tools.extract_waits import waits


def trace(delay):
  rows = []
  for k in range(30):
    seq = int(k >= 2) + int(k >= 19) + int(k >= 23)
    applied = (rows[k-4]["policy_seq"] if k >= 4 else 0) if delay else seq
    rows.append(dict(k=k, now_us=100+2000*k, sample_us=99 if k <= delay else 100+2000*(k-delay),
                     policy_seq=seq, applied_seq=applied, stop=0, survived=1,
                     source_us=rows[10*(applied-1)]["sample_us"] if applied else 0))
  return rows


@pytest.mark.parametrize("delay", [0, 4])
def test_preserves_order_and_excludes_delivery_delay(delay):
  assert waits(trace(delay), delay) == [2, 9, 3]


@pytest.mark.parametrize("k,field,value", [(7, "k", 8), (11, "stop", 1), (5, "sample_us", 0),
                                           (19, "policy_seq", 3), (6, "applied_seq", 0),
                                           (15, "source_us", 7777)])
def test_rejects_invalid_traces(k, field, value):
  rows = trace(4)
  rows[k][field] = value
  with pytest.raises(ValueError):
    waits(rows, 4)


def test_rejects_missing_last_action_and_wrong_source_window():
  rows = trace(4)
  with pytest.raises(ValueError, match="Unmatched"):
    waits(rows[:20], 4)
  for row in rows:
    if row["applied_seq"] == 2:
      row["source_us"] = rows[0]["sample_us"]
  with pytest.raises(ValueError, match="skipped sample"):
    waits(rows, 4)
