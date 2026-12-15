"""Test Cadence paired selection and receiver-side overlap checks without MuJoCo."""

import json

import numpy as np
import pytest

from tools import cadence_demo as demo


def cases_and_trials():
    cases = [
        dict(
            case=f"gap{i}_{p}",
            course=f"gap{i}",
            scene="gap",
            speed_cm_s=80 + i,
            group="noise" if p == "noise" else "primary",
            profile="clean" if p == "clean" else "combined",
        )
        for i in range(3)
        for p in ("clean", "combined", "noise")
    ]
    rows = []
    for seed in demo.SEEDS:
        for n, c in enumerate(cases):
            for role in demo.ROLES:
                passed = (seed == "s1" and n == 2 and role == "cadence") or (
                    seed == "s2" and n == 5 and role != "cadence"
                )
                rows.append(
                    dict(
                        c,
                        actor=role + "_" + seed,
                        clean_pass=False,
                        passed=passed,
                        wall=True,
                        pit=False,
                        fall=not passed,
                        stop=False,
                    )
                )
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
    assert (
        demo.title(a) == "仅 Cadence 通过" and demo.title(b) == "Pivot 与 Stagger 通过"
    )
    assert (
        demo.title(dict(passed=[True] * 3, clean_pass=[False] * 3))
        == "三组均通过，均有接触"
    )
    for extra in (
        [],
        [rows[0]] * 2,
        [dict(rows[0], speed_cm_s=91)],
        [dict(rows[0], passed=True, fall=True)],
    ):
        with pytest.raises(ValueError):
            demo.candidates(rows[1:] + extra, cases)
    with pytest.raises(ValueError, match="Incomplete course matrix"):
        demo.candidates(rows, cases[1:])


def test_intervention_overlap_is_checked_at_receipt():
    activation = np.array([[1, 0, 0], [1, 1, 0], [0, 1, 1], [1, 0, 1]], dtype=bool)
    np.testing.assert_array_equal(
        demo.mark_overlap(activation, "pivot")[:, 3], [0, 0, 1, 0]
    )
    for arm in ("stagger", "cadence"):
        with pytest.raises(ValueError, match="overlap"):
            demo.mark_overlap(activation, arm)
        out = demo.mark_overlap(activation[[0, 1, 3]], arm)
        assert out[:, :3].tolist() == activation[[0, 1, 3]].tolist()
        assert not out[:, 3].any()
    with pytest.raises(ValueError, match="Wrong activity"):
        demo.mark_overlap(activation[:, :2], "pivot")
    with pytest.raises(ValueError, match="Wrong activity"):
        demo.mark_overlap(activation, "wrong")


def test_demo_rejects_incorrect_drive_and_gate(tmp_path, monkeypatch):
    from tools import pivot_demo

    monkeypatch.setattr(
        pivot_demo,
        "track",
        lambda *_: (
            dict(event_ms={}, event_first_ms={}),
            None,
            None,
            None,
            np.zeros((1, 3), dtype=bool),
        ),
    )
    drive = tmp_path / "drive.json"
    drive.write_text(
        json.dumps(dict(profile="nominal", joint_ticks=29, invalid_inputs=0))
    )
    diag = tmp_path / "diag.csv"
    diag.write_text(
        "raw,filtered,hit,handoff,pending,suppressed,prob_l,prob_r\n"
        "1,-1,-1,-1,0,0,0.1,0.2\n"
    )
    row = dict(
        actor="cadence_s1",
        dynamic=False,
        timed=False,
        ticks=1,
        drive_file=drive.name,
        drive_sha256=demo.sha(drive),
        diag=diag.name,
    )
    assert demo.track(tmp_path, row, [])[0]["event_ms"]["overlap"] == 0
    for field in ("dynamic", "timed"):
        with pytest.raises(ValueError, match="profile"):
            demo.track(tmp_path, dict(row, **{field: True}), [])
    with pytest.raises(ValueError, match="controller"):
        demo.track(tmp_path, dict(row, actor="stagger_s1"), [])
    drive.write_text("{}")
    with pytest.raises(ValueError):
        demo.track(tmp_path, row, [])
