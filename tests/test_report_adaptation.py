"""Matched results must preserve regressions, direction, seed and wait separation."""
import pytest
import numpy as np
from tools.adaptation_contacts import first_wall
from tools.report_adaptation import ARMS, SEEDS, compare, stage


def records():
    for seed in SEEDS:
        for arm in ARMS:
            for profile in ("wait", "combined"):
                ok = profile == "wait" or ((seed == "s1") == (arm == "robust"))
                yield dict(actor=arm+"_"+seed, case=profile, scene="stairs", profile=profile,
                           height_cm=8, passed=ok, fall=not ok, both_first=True, both_summit=ok,
                           stop=False, drop=False)


def test_no_net_change_can_hide_regression():
    r = compare(list(reversed(list(records()))))
    assert r["wait"]["robust"]["passed"] == 2
    assert r["main"]["robust"]["passed"] == 1
    assert r["main"]["robust_vs_control"]["passed"] == dict(
        added=1, removed=1, by_seed=dict(s1=1,s2=-1))
    assert r["stairs_8cm"]["robust"]["outcomes"] == {"between_first_and_summit":1, "pass":1}


def test_missing_and_duplicate():
    rows = list(records())
    with pytest.raises((ValueError,RuntimeError)):
        compare(rows[:-1])
    with pytest.raises((ValueError,RuntimeError)):
        compare(rows + rows[:1])


def test_wall_and_pit_can_coexist():
    r = dict(scene="gap", passed=False, stop=False, wall=True, pit=True)
    assert stage(r) == "pit_and_wall"
    r.update(passed=True, clean_pass=False)
    assert stage(r) == "pass"


def test_uninterrupted_bout_and_union_of_feet():
    gaps = [(1., 1.3), (2.5, 2.8)]
    x = np.zeros((6,9))
    x[:,0] = np.arange(1,7)*.002
    assert first_wall(x,gaps) == {"site":"no_wall", "total_ms":0}
    x[1:3,2] = x[2:4,1] = x[5,2] = 1
    x[:,3:5] = 2.47
    r = first_wall(x,gaps)
    assert r["side"] == "right" and r["site"] == "gap2"
    assert r["first_bout_ms"] == 6 and r["total_ms"] == 8 and r["remaining_ms"] == 8
    x[1,4] = 1.9
    with pytest.raises(ValueError):
        first_wall(x,gaps)


def test_simultaneous_feet_at_last_tick():
    x = np.array([[.002,1,1,1.,1.2,0.,.03,0.,1.]])
    r = first_wall(x,[(1.,1.3),(2.5,2.8)])
    assert r["site"] == "gap1" and r["side"] == "both"
    assert r["first_bout_ms"] == r["total_ms"] == 2
    assert r["remaining_ms"] == 0
