from copy import deepcopy

import pytest

from tools.paired_campaign import aggregate, cases, flags
from tools.fixture_holdout import trials


def test_frozen_paired_matrix_is_balanced():
  plan=list(cases(500))
  assert plan==list(cases(500)) and len(set(c["seed"] for c in plan))==500
  assert sum(c["scene"]=="gap" for c in plan)==250
  assert len({c["drive"] for c in plan})==6
  assert len({c["course"] for c in plan if c["scene"]=="gap"})==5
  assert {c["seed"] for c in trials()}.isdisjoint(c["seed"] for c in plan)
  for case in plan:
    base, new=flags(case,0), flags(case,1)
    assert base==new[:len(base)]
    if case["scene"]=="flat":
      assert new[len(base):]==["--fixture-error-mrad","2"]
    else:
      assert new[len(base):]==["--masked-scan"] and "--occluded" in base


def test_paired_summary_counts_mixed_effects_and_rejects_duplicate():
  rows=[dict(pair=c["pair"],seed=c["seed"],scene=c["scene"],treatment=arm,
             passed=int((c["pair"]==1)==bool(arm)),fall=0,stop=0,contact=1,clean=0)
        for c in cases(4) for arm in (0,1)]
  summary=aggregate(rows)
  assert summary["gap"]["gained"]==1 and summary["gap"]["lost"]==1
  assert summary["gap"]["candidate"]["clean"]==0
  with pytest.raises(ValueError):
    aggregate(rows+rows[:1])
  changed=deepcopy(rows)
  changed[1]["seed"]+=1
  with pytest.raises(ValueError):
    aggregate(changed)
