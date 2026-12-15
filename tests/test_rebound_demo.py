"""Pair selection and time alignment without MuJoCo, fonts, native logs or trained models."""
import numpy as np
import pytest

from tools import rebound_demo as demo


def fixture():
    cases = [dict(scene="gap", split="holdout", case=f"gap{i}_{p}", course=f"gap{i}",
                  profile="clean" if p == "clean" else "combined", stress=p == "noise", speed_cm_s=79+i)
             for i in range(5) for p in ("clean", "combined", "noise")]
    rows = []
    for seed in demo.SEEDS:
        for pos, case in enumerate(cases):
            for role in demo.ROLES:
                passed = (seed == "s1" and pos == 5 and role == "rebound"
                          or seed == "s2" and pos == 8 and role != "rebound")
                stop = pos == 5 and role == "timed" and seed == "s1"
                rows.append(dict(case, actor=role+"_"+seed, passed=passed, clean_pass=False, wall=True,
                                 pit=False, stop=stop, fall=not (passed or stop)))
    return rows, cases


def test_choose_only_matched_holdouts_with_visible_transitions():
    rows, cases = fixture()
    cases.append(dict(cases[0], case="old", split="regression"))
    items = demo.candidates(rows[::-1], cases[::-1])
    assert len(items) == 30
    a, b = demo.choose(items)
    assert demo.choose(items[::-1]) == [a, b]
    assert a["profile"] == b["profile"] == "noise"
    assert a["seed"] == "s1" and b["seed"] == "s2"
    assert a["delta_pass"] == [1, -1] and b["delta_pass"] == [-1, 1]
    assert demo.title(a) == "仅 Rebound 同步组通过"
    assert demo.title(b) == "Relay 同步组与时延组通过"
    assert demo.outcome(next(r for r in rows if r["stop"])) == "停机"


def test_unchanged_outcomes_and_incomplete_data():
    rows, cases = fixture()
    failed = [dict(r, passed=False, clean_pass=False, fall=False) for r in rows]
    picks = demo.choose(demo.candidates(failed, cases))
    assert all(demo.title(p) == "三组均未通过" for p in picks)
    assert demo.title(dict(passed=[True]*3, clean_pass=[True]*3)) == "三组均无碰通过"
    assert demo.title(dict(passed=[True]*3, clean_pass=[False]*3)) == "三组均通过，均有接触"
    for extra in ([], [rows[0]]*2, [dict(rows[0], speed_cm_s=1)], [dict(rows[0], clean_pass=True)],
                  [dict(rows[0], passed=True, stop=True)]):
        with pytest.raises(ValueError):
            demo.candidates(rows[1:]+extra, cases)
    with pytest.raises(ValueError):
        demo.candidates(rows, cases[:-1])


def test_timeline_matching_and_peak_age_excludes_idle_and_stop():
    row = dict(ticks=5, stop=True, fall=False, pit=False, wall=True)
    pose = np.zeros((6, 37))
    pose[:, 0] = np.arange(6)/500
    pose[:, 4] = 1
    fields = ("t", "x", "y", "z_pelvis", "survived", "stop", "left_wall", "right_wall",
              "left_pit", "right_pit", "applied_seq", "applied_age_us")
    data = np.zeros(5, dtype=[(k, "f8") for k in fields])
    data["t"] = pose[1:, 0]
    data["survived"] = 1
    data["stop"][-1] = 1
    data["left_wall"][1:3] = 1
    data["right_wall"][2:4] = 1
    data["applied_seq"] = [0, 1, 1, 2, 2]
    data["applied_age_us"] = [99000, 2000, 4000, 2000, 8000]
    q, wall, peak = demo.timeline(pose, data, row)
    assert q.shape == (6, 36) and wall.tolist() == [0, 0, 1, 2, 3, 3]
    assert peak.tolist() == [-1, -1, 2, 4, 4, 4]
    for key, value in (("x", 1.), ("t", .99), ("left_wall", 2.), ("stop", 1.),
                       ("right_pit", 1.), ("survived", 0.), ("applied_age_us", 5000.)):
        corrupt = data.copy()
        corrupt[key][1] = value
        with pytest.raises(ValueError):
            demo.timeline(pose, corrupt, row)
    with pytest.raises(ValueError):
        demo.timeline(pose[:-1], data, row)


def test_contact_and_applied_effects_reject_discarded_or_undelivered_proposals():
    d = np.zeros(9, dtype=[(k, "f8") for k in
                 ("tick", "now_us", "posted", "slot", "source_us", "adopted", "seq", "unload", "balance", "fallback")])
    d["tick"] = np.arange(9)
    d["now_us"] = d["tick"]*2000
    d["posted"][[0, 2, 4, 7]] = 1
    d["slot"][[0, 2, 4, 7]] = [1, 2, 3, 4]
    d["source_us"][[0, 2, 4, 7]] = [0, 2000, 4000, 8000]
    d["adopted"][[2, 6, 8]] = 1
    d["seq"][[2, 6, 8]] = [1, 3, 4]
    d["unload"][0] = .04
    d["balance"][[2, 7]] = .01
    d["fallback"][4] = 1
    log = np.zeros(9, dtype=[(k, "f8") for k in
                   ("stop", "applied_seq", "applied_age_us", "left_wall", "right_wall")])
    log["applied_seq"][3:] = [1, 1, 1, 1, 3, 0]
    log["applied_age_us"][3:] = [6000, 8000, 10000, 12000, 10000, 0]
    log["stop"][-1] = 1
    log["left_wall"][1] = log["right_wall"][1] = 1
    events = demo.applied_events(log, d)
    assert events.sum(0).tolist() == [1, 4, 0, 1]
    assert np.flatnonzero(events[:, 1]).tolist() == [3, 4, 5, 6]
    for field, value in (("applied_age_us", 0), ("applied_seq", 2)):
        corrupt = log.copy()
        corrupt[field][7] = value
        with pytest.raises(ValueError):
            demo.applied_events(corrupt, d)
