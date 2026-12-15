"""Recompute the committed decision offline, independent of the large runs/ directory."""
import csv
import hashlib
import json
from pathlib import Path
from statistics import median

import pytest

from tools import eval_fusion, report_fusion

HERE = Path(__file__).resolve().parents[1]/"review"/"g1-fusion"


def report(name):
    return json.loads((HERE/(name+".json")).read_bytes())


def digest(name):
    return hashlib.sha256((HERE/name).read_bytes()).hexdigest()


def records(name):
    with (HERE/(name+".csv")).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def test_review_rebuild_screen_without_sil_artifacts():
    summary, decision = report("summary"), report("decision")
    for name, expected in decision["sha256"].items():
        assert digest(name) == expected
    cases = {c["case"]: c for c in eval_fusion.matrix()}
    rows = records("scores")
    audit = summary["audit"]
    assert len(rows) == audit["episodes"] == 240
    assert sum(int(r["ticks"]) for r in rows) == audit["ticks"]
    assert audit["native_regenerated"] and audit["regression_matches"] == 64
    assert {r["case"] for r in rows} == cases.keys()
    for r in rows:
        case = cases[r["case"]]
        assert r["profile"] == ("noise" if case.get("stress") else case["profile"])
        assert all(r[k] == case[k] for k in ("scene", "split", "course"))
        for k in ("passed", "fall", "stop", "drop", "wall", "pit", "clean_pass"):
            r[k] = {"True": True, "False": False}[r[k]]
        if r["scene"] == "gap":
            r["wall_ms"] = int(r["wall_ms"])
            assert r["clean_pass"] == (r["passed"] and not (r["pit"] or r["wall"]))
        r.update(seed=case["seed"], speed_cm_s=case["speed_cm_s"])
    stats = report_fusion.summarize(rows)
    assert summary["stats"] == stats
    calculated = report_fusion.decide(stats, report("replay")["overall"])
    assert all(decision[k] == v for k, v in calculated.items())
    assert not decision["promote"]


def test_geometry_same_foot_same_frame():
    replay = report("replay")
    rows = records("targets")
    assert replay["targets_sha256"] == digest("targets.csv")
    assert len(rows) == replay["overall"]["reach_feet"]
    assert len({(t["actor"], t["case"], t["foot"], t["tick"]) for t in rows}) == len(rows)
    for key, info in replay["by_arm"].items():
        arm, split = key.split("_")
        group = [t for t in rows if t["actor"].startswith(arm+"_") and
                 (t["profile"] == "noise") == (split == "noise")]
        scores = info["targets"]
        assert len(group) == scores["n"]
        for k in ("edge", "filtered"):
            mae = sum(abs(float(t[k+"_error_mm"])) for t in group)/len(group)
            assert mae == pytest.approx(scores[k+"_mae_mm"])
        col = "filtered_margin_mm" if arm == "fusion" else "target_margin_mm"
        assert all(t["deployed_margin_mm"] == t[col] for t in group)
        assert sum(float(t[col]) < 0 for t in group) == scores["deployed_outside"]


def test_sources_are_from_one_experiment():
    summary = report("summary")["audit"]
    delay, replay, demo = report("delay"), report("replay"), report("demo")
    assert summary["summary_sha256"] == replay["summary_sha256"] == demo["summary_sha256"] == (
        delay["main_summary_sha256"]) == report("decision")["summary_sha256"] == report("latency")["eval_sha256"]
    assert summary["matrix_sha256"] == replay["matrix_sha256"] == demo["matrix_sha256"] == delay["main_matrix_sha256"]
    assert delay["native_runs_per_probe"] == 2 and delay["probes"] == 40
    assert digest("comparison.gif") == demo["files"]["comparison.gif"]
    assert report("pulse")["replay_sha256"] == digest("replay.json")
    assert report("pulse")["csv_sha256"] == digest("pulse.csv")
    assert report("pulse")["all"]["n"] == len(records("pulse")) == 20


def test_documented_response_is_paired_within_each_trajectory():
    rows = records("pulse")
    assert all(r["eligible"] == "True" and r["prior_hit"] == "False" and r["window_ms"] == "160" for r in rows)
    lag = [int(r["peak_ms"])-int(r["load_ms"]) for r in rows]
    assert sum(t > 0 for t in lag) == 19 and median(lag) == 41
    assert sum(r["peak_at_limit"] == "True" for r in rows) == 7
    actual = median(float(r["at_load_mm"]) for r in rows)
    assert actual == pytest.approx(report("pulse")["all"]["by_time"]["at_load_mm"]["median"])
