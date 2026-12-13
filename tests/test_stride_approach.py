"""Synthetic causal windows and recovery of the archived stride diagnostics."""

import csv
import json
from pathlib import Path

import numpy as np
import pytest

from tools import stride_approach as stride
from tools.foothold_phase import FIELDS, SIDES

GAPS = np.array([[1.0, 1.2], [2.0, 2.24]])


def samples():
    names = ["t", "stop", "survived", "vx_heading"] + [s + "_" + f for f in FIELDS for s in SIDES]
    d = np.zeros(460, dtype=[(name, "f8") for name in names])
    d["t"] = (np.arange(len(d)) + 1) / 500
    d["survived"] = 1
    d["left_ankle_x"] = 1 + (np.arange(len(d)) - 300) * 0.004
    d["left_sole_z"] = 0.06
    d["right_ankle_x"] = 0.92
    load(d, "right", 260, 350, 0.999)
    return d


def load(d, side, begin, end, center):
    d[side + "_support_fz"][begin:end] = 120.0
    d[side + "_support"][begin:end] = 1.0
    d[side + "_support_x"][begin:end] = center


def test_post_entry_outcome_never_changes_entry_features():
    d = samples()
    prev = stride.entering(d, GAPS, 1)
    assert prev["eligible"] and not prev["both"]
    assert prev["stance_near_mm"] == pytest.approx(80.0)
    assert prev["required_mm"] == pytest.approx(310.0)
    assert prev["sole_mm"] == pytest.approx(60.0)
    assert prev["stance_center_mm"] == pytest.approx(1.0)
    d["left_sole_z"][301:] = -1.0
    load(d, "left", 350, 370, 1.23)
    load(d, "right", 400, 420, 1.4)
    new = stride.entering(d, GAPS, 1)
    assert new["both"] and new["both_ms"] == 238
    labels = {"swing_landed", "other_landed", "both", "both_ms"}
    assert all(prev[k] == new[k] for k in prev if k not in labels)


def test_both_requires_continuous_loaded_interior_before_contact():
    d = samples()
    load(d, "left", 350, 370, 1.23)
    load(d, "right", 400, 420, 1.4)
    d["right_wall"][419] = 1
    assert not stride.entering(d, GAPS, 1)["both"]
    d["right_wall"][419] = 0
    d["right_support_fz"][406] = 19.9
    assert not stride.entering(d, GAPS, 1)["both"]
    d["right_support_fz"][406] = 20.0
    d["left_support_x"][351] = 1.229
    assert not stride.entering(d, GAPS, 1)["both"]
    d["left_support_x"][351] = 1.97
    assert not stride.entering(d, GAPS, 1)["both"]


@pytest.mark.parametrize("field", ["right_wall", "left_pit", "stop", "loaded", "slow", "simultaneous"])
def test_pre_event_and_swing_filter(field):
    d = samples()
    if field == "loaded":
        load(d, "left", 300, 301, 1.0)
    elif field == "slow":
        d["left_ankle_x"] = 1 + (np.arange(len(d)) - 300) * 0.001
    elif field == "simultaneous":
        d["right_ankle_x"] = d["left_ankle_x"]
        d["right_support_fz"][:] = 0.0
    else:
        d[field][300] = 1
    assert not stride.entering(d, GAPS, 1)["eligible"]


def test_wall_event_labels_use_no_later_kinematics():
    d = samples()
    d["right_wall"][380] = 1
    result = stride.prewall(d, GAPS)
    assert len(result) == 4
    assert all(row["wall_s"] - row["time_s"] == pytest.approx(row["lead_ms"] / 1000) for row in result)
    d["right_ankle_x"][380:] = 20.0
    d["right_support_fz"][380:] = 100.0
    assert stride.prewall(d, GAPS) == result


def test_split_and_replay_inputs(tmp_path):
    d = samples()
    d["right_wall"][380] = 1
    scene = tmp_path / "deck.mjb"
    scene.write_bytes(b"synthetic")
    path = tmp_path / "trial.csv"
    np.savetxt(path, d, header=",".join(d.dtype.names), delimiter=",", comments="")
    cases = [
        dict(case=tag, split=tag, profile="fixed", scene="gap", course="deck")
        for tag in ("regression", "holdout")
    ]
    matrix = tmp_path / "matrix.json"
    matrix.write_text(
        json.dumps(
            dict(
                protocol=dict(physics_hz=500, cases=cases),
                scenes=dict(deck=dict(sha256=stride.sha(scene), gaps_m=GAPS.tolist())),
            )
        )
    )
    rows = [
        dict(
            **case,
            actor="stride_s1",
            csv=path.name,
            csv_sha256=stride.sha(path),
            ticks=len(d),
            wall=True,
            passed=False,
            clean_pass=False,
        )
        for case in cases
    ]
    summary = tmp_path / "summary.json"
    summary.write_text(
        json.dumps(
            dict(
                complete=True, matrix_sha256=stride.sha(matrix), models={"stride_s1": {}}, episodes=rows
            )
        )
    )
    result = stride.run([(None, summary, None)], tmp_path / "out")
    assert set(result["groups"]["stride"]["by_split"]) == {"regression", "holdout"}
    assert result["pooled"]["opening_1"]["eligible"] == 2
    with pytest.raises(FileExistsError):
        stride.run([(None, summary, None)], tmp_path / "out")
    path.write_text("changed")
    with pytest.raises(ValueError, match="hash"):
        stride.read_source(None, tmp_path, None)


def test_historical_comparisons_match_evidence():
    root = Path(__file__).resolve().parents[1] / "review/g1-stride/approach"
    report = json.loads((root / "summary.json").read_bytes())
    with (root / "entries.csv").open(encoding="utf-8", newline="") as f:
        rows = [row for row in csv.DictReader(f) if row["opening"] == "1" and row["eligible"] == "True"]
    entry = report["pooled"]["opening_1"]
    assert len(rows) == entry["eligible"]
    assert sum(row["both"] == "True" for row in rows) == entry["both"]["n"]
    for flag, key in (("True", "both"), ("False", "other")):
        vals = [float(row["sole_mm"]) for row in rows if row["both"] == flag]
        assert np.median(vals) == pytest.approx(entry[key]["median"]["sole_mm"])
