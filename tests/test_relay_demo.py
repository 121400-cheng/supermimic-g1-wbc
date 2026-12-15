"""Selection uses scored, disjoint holdouts and never requires native rendering."""
import pytest

from tools import relay_demo as demo


def fixture():
    cases = demo.ev.matrix()
    gap = [c for c in cases if c["split"] == "holdout" and c["scene"] == "gap"]
    rows = []
    for name in demo.ev.NAMES:
        role, seed = name.split("_")
        for c in cases:
            passed = c["split"] == "regression" or (c == gap[2] and seed == "s1" and role == "relay")
            if c == gap[8] and seed == "s2":
                passed = role != "relay"
            rows.append(dict(c, actor=name, passed=passed, clean_pass=False, wall=True, pit=False))
    return cases, rows


def test_choose_opposites_per_seed_and_exclude_regressions():
    cases, rows = fixture()
    items = demo.candidates(dict(episodes=rows[::-1]), cases)
    assert len(items) == 30
    assert all(r["case"] not in demo.ev.REGRESS for r in items)
    picks = demo.choose(items)
    assert [r["profile"] for r in picks] == ["noise", "noise"]
    assert [r["seed"] for r in picks] == ["s1", "s2"]
    assert [r["delta_pass"] for r in picks] == [[1, 1], [-1, -1]]
    assert [demo.title(r) for r in picks] == ["仅 Relay 通过", "Lead 与 Horizon 通过"]
    for k in (0, 1):
        assert demo.paired(items, k)["passed"] == dict(gained=1, lost=1, unchanged=28)


def test_unanimous_results_and_contact_labels():
    no, yes = [False]*3, [True]*3
    assert demo.title(dict(passed=no, clean_pass=no)) == "三组均未通过"
    assert demo.title(dict(passed=yes, clean_pass=no)) == "三组均通过，均有接触"
    assert demo.title(dict(passed=yes, clean_pass=yes)) == "三组均无碰通过"
    assert demo.title(dict(passed=yes, clean_pass=[False, False, True])) == "仅 Relay 无碰通过"


def test_reject_duplicate_missing_or_mislabelled_tracks():
    cases, rows = fixture()
    row = next(r for r in rows if r["actor"] == "relay_s1" and r["scene"] == "gap" and r["split"] == "holdout")
    rows.remove(row)
    for extra in ([], [row, row], [dict(row, speed_cm_s=1)], [dict(row, clean_pass=True)]):
        with pytest.raises(ValueError):
            demo.candidates(dict(episodes=rows+extra), cases)
