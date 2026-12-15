"""Test Pivot example selection and command-transport alignment without MuJoCo."""

import numpy as np
import pytest

from tools import pivot_demo as demo


def cases_and_trials():
    cases = [
        dict(case=f"gap{i}_{p}", course=f"gap{i}", scene="gap", speed_cm_s=80 + i,
             group="noise" if p == "noise" else "primary", profile="clean" if p == "clean" else "combined")
        for i in range(3) for p in ("clean", "combined", "noise")
    ]
    rows = []
    for seed in demo.SEEDS:
        for n, c in enumerate(cases):
            for role in demo.ROLES:
                passed = ((seed == "s1" and n == 2 and role == "pivot")
                          or (seed == "s2" and n == 5 and role != "pivot"))
                rows.append(dict(c, actor=role+"_"+seed, clean_pass=False, passed=passed,
                                 wall=True, pit=False, fall=not passed, stop=False))
    return cases, rows


def test_selection_is_matched_and_order_independent():
    cases, rows = cases_and_trials()
    cases.append(dict(cases[0], case="old_gap", group="regression"))
    cases.append(dict(cases[1], case="stairs", scene="stairs", group="nongap"))
    items = demo.candidates(rows[::-1], cases[::-1])
    assert len(items) == 18
    a, b = demo.choose(items)
    assert demo.choose(items[::-1]) == [a, b]
    assert a["delta_pass"] == 1 and b["delta_pass"] == -1
    assert a["profile"] == b["profile"] == "noise"
    assert demo.title(a) == "仅 Pivot 通过" and demo.title(b) == "Relay 与 阻抗组 通过"
    assert demo.title(dict(passed=[True]*3, clean_pass=[False]*3)) == "三组均通过，均有接触"
    for extra in ([], [rows[0]]*2, [dict(rows[0], speed_cm_s=91)], [dict(rows[0], passed=True, fall=True)]):
        with pytest.raises(ValueError):
            demo.candidates(rows[1:]+extra, cases)
    with pytest.raises(ValueError, match="Incomplete course matrix"):
        demo.candidates(rows, cases[1:])


def recordings():
    fields = ("applied_seq", "policy_seq", "packet_seq", "send_age_us", "stop", "left_wall", "right_wall")
    data = np.zeros(9, dtype=[(k, "f8") for k in fields])
    diag = np.zeros(9, dtype=[(k, "f8") for k in ("tick", "seq", "cut", "bias", "phase", "hit")])
    diag["tick"] = np.arange(9)
    diag["hit"] = -1
    diag["hit"][2] = 0
    diag["cut"][[0, 2, 3, 7]] = .12
    diag["bias"][[3, 4, 7]] = .007
    diag["phase"][3:8] = 2
    data["left_wall"][3:5] = 1
    data["right_wall"][4:6] = 1
    # Packet 1 has no active policy. Packet 3 is held twice. Packet 4 is lost.
    # Packet 8 would have both effects but is overridden by a latched stop.
    data["policy_seq"] = [0, 1, 1, 1, 1, 1, 1, 2, 2]
    diag["seq"] = data["policy_seq"]
    data["packet_seq"] = [0, 1, 2, 3, 3, 5, 6, 7, 8]
    data["applied_seq"] = [0, 0, 1, 1, 1, 1, 1, 1, 2]
    data["send_age_us"] = [0, 2000, 2000, 2000, 4000, 2000, 2000, 2000, 2000]
    data["stop"][-1] = 1
    return data, diag


def test_effects_follow_the_received_packet_instead_of_the_policy_clock():
    data, diag = recordings()
    events = demo.applied_events(data, diag)
    assert [np.flatnonzero(e).tolist() for e in events.T] == [[3, 4, 5], [3, 4], [5]]
    diag["cut"][2] = 1e-6
    diag["bias"][4] = 1e-6
    assert not demo.applied_events(data, diag)[:, 1:].any()
    for k, v in (("tick", 9), ("cut", .181), ("phase", 4), ("hit", 2), ("bias", np.nan)):
        bad = diag.copy()
        bad[k][2] = v
        with pytest.raises(ValueError):
            demo.applied_events(data, bad)
    for k, v in (("packet_seq", 0), ("packet_seq", 5), ("packet_seq", 2.5),
                 ("policy_seq", 7), ("send_age_us", 4000), ("applied_seq", 2)):
        bad = data.copy()
        bad[k][2] = v
        with pytest.raises(ValueError):
            demo.applied_events(bad, diag)
