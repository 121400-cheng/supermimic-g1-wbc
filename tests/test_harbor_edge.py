"""Frozen CPU fixtures. No simulator, GPU, controller, or private training files."""

from copy import deepcopy
import json
from shutil import copyfile

import numpy as np
import pytest

from tools.harbor_edge import plan as p, poses, review as r
from tools.harbor_handoff.protocol import raw
from tools.harbor_timing.plan import csv_bytes


@pytest.fixture(scope="module")
def evidence():
    return r.inspect()


def originals():
    data = raw(p.OUT / "capture.json")
    return {
        row["variant"]: row
        for row in data["probes"]
        if row["start"] == row["inputs"] == "closed"
    }


def test_archive_is_reproducible_but_parity_fails(evidence):
    summary, probes, scan = evidence
    assert summary == raw(p.OUT / "summary.json")
    assert csv_bytes(probes) == (p.OUT / "probes.csv").read_bytes()
    assert csv_bytes(scan) == (p.OUT / "scan.csv").read_bytes()
    assert len(probes) == 42 and len(scan) == 160
    assert summary["isolated_2ms"] and not summary["window_parity"]
    assert sum(w["closed_over"] for w in summary["windows"]) == 21
    assert sum(w["matched_over"] for w in summary["windows"]) == 1
    assert summary["target_zero_force_points"] == dict(native=43, warp=43)
    assert r.run(strict=True) == 2


def test_replay_compares_evidence_not_host_load(tmp_path, evidence):
    for name in ("poses.npz", "poses.json", "capture.json"):
        copyfile(p.OUT / name, tmp_path / name)
    dest = tmp_path / "capture.json"
    report = raw(dest)
    report["resources"]["idle_fraction"] = 0.91
    dest.write_text(json.dumps(report), encoding="utf8")
    assert r.inspect(tmp_path) == evidence
    report["scan"][0]["native"]["ankle_rad_s"] += 0.001
    dest.write_text(json.dumps(report), encoding="utf8")
    with pytest.raises(ValueError, match="Replay differs"):
        r.inspect(tmp_path)


@pytest.mark.parametrize("inputs", p.INPUTS)
def test_loaded_pair_and_negative_controls(evidence, inputs):
    _, probes, _ = evidence
    rows = {(x["start"], x["variant"]): x for x in probes if x["inputs"] == inputs}
    base = rows["closed", "original"]
    assert base["warp_34_n"] == pytest.approx(63.482, abs=0.002)
    assert base["native_34_n"] == 0
    assert base["warp_34_ns"] == pytest.approx(0.126964, abs=5e-6)
    assert base["warp_35_n"] < 9
    assert rows["closed", "omit34"]["warp_35_n"] > 22
    assert abs(rows["closed", "omit34"]["ankle_delta_rad_s"]) < 5e-6
    assert rows["native", "original"]["native_34_n"] > 63
    assert rows["open", "original"]["warp_34_n"] == 0
    # Positive gap in an independent calculation does not imply an inactive solver row.
    assert rows["open", "down1"]["warp_gap34_nm"] > 0
    assert rows["open", "down1"]["warp_34_n"] > 63
    assert rows["native", "up1"]["peak_rad_s"] > 0.69
    assert rows["closed", "up1"]["peak_rad_s"] < p.LIMIT


def test_geometry_only_warning_keeps_false_positive(evidence):
    summary, _, scan = evidence
    assert [(x["side"], x["pre_ms"]) for x in scan if x["shadow"]] == [
        ("normal", 4468),
        ("child", 4442),
    ]
    assert [x["pre_ms"] for x in scan if x["matched_rad_s"] > p.LIMIT] == [4442]
    extra = next(x for x in scan if x["shadow"] and x["side"] == "normal")
    assert extra["native35_n"] == extra["warp35_n"] == 0
    assert summary["ordered_gap34_nm"]["native_nm"] > 0
    assert summary["ordered_gap34_nm"]["center_nm"] < 0
    assert all(not x["shadow"] for x in scan if x["pair"] == "262-half")


@pytest.mark.parametrize(
    "defect", ["impulse", "address", "row", "normal", "duplicate", "force"]
)
def test_reject_corrupt_force_record(defect):
    d = originals()["original"]["warp"]
    h = d["hits"][0]
    if defect == "impulse":
        h["impulse_ns"] *= 1000
    elif defect == "address":
        h["adr"] = d["nefc"]
    elif defect == "row":
        h["row_n"][0] += 1
    elif defect == "normal":
        h["foot_normal"] = [0, 0, 0]
    elif defect == "duplicate":
        d["hits"].append(deepcopy(h))
    else:
        h["normal_n"] = float("nan")
    with pytest.raises(ValueError):
        r.check_contact(d)


def test_multi_point_contacts_and_zero_load_are_distinct():
    rec = raw(p.OUT / "capture.json")
    example = next(x for x in rec["scan"] if len(x["warp"]["hits"]) == 4)
    assert r.active(example["warp"]) == [34, 34, 35, 35]
    sample = next(
        x["native"]
        for x in rec["scan"]
        if x["tick"] == 2234 and x["side"] == "normal" and x["pair"] == "267-half"
    )
    assert r.active(sample) == [35] and r.load(sample, 35) == 0


@pytest.mark.parametrize("defect", ["sham", "other_geom", "load", "start"])
def test_isolation_requires_matched_controls(defect):
    data = originals()
    if defect == "sham":
        data["sham"]["native"]["ankle_rad_s"] += 0.1
    elif defect == "other_geom":
        data["omit34"]["warp"]["others"] = "mismatch"
    else:
        data["omit34"]["state" if defect == "start" else "input"] = "mismatch"
    with pytest.raises(ValueError):
        r.ablation(data["original"], data["sham"], data["omit34"])


def test_omitting_a_probe_is_not_a_pass():
    with pytest.raises(ValueError, match="coverage"):
        r.probe_rows(raw(p.OUT / "capture.json")["probes"][:-1], [])


def test_window_gate_handles_missing_and_disagreeing_data(evidence):
    rows = deepcopy(evidence[2])
    with pytest.raises(ValueError, match="Incomplete"):
        r.decision(rows[:-1])
    for x in rows:
        x.update(active_diff=False, matched_rad_s=p.LIMIT, closed_rad_s=0.0)
    assert r.decision(rows)["window_parity"]
    rows[0]["active_diff"] = True
    assert not r.decision(rows)["window_parity"]
    rows[0].update(active_diff=False, closed_rad_s=p.LIMIT + 1e-9)
    assert not r.decision(rows)["window_parity"]
    rows[0]["matched_rad_s"] = float("nan")
    with pytest.raises(ValueError, match="invalid"):
        r.decision(rows)


def test_reject_swapped_inputs_or_geometry():
    row = originals()["original"]
    with np.load(p.BASE / "267-half.npz") as f:
        frame = f["child"][p.AT - 40].copy()
    with np.load(p.OUT / "poses.npz") as f:
        geom = f["267-half"][59].copy()
    r.check_row(row, frame, geom)
    geom[0, 1, 2] += 1e-5
    with pytest.raises(ValueError, match="geometry"):
        r.check_row(row, frame, geom)
    frame[114] += 1
    with pytest.raises(ValueError, match="force input"):
        r.check_row(row, frame, geom)
    assert poses.poses("267-half").shape == (95, 36)
