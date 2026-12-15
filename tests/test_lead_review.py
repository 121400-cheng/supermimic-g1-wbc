"""Verify the public trial table and the embedded offline viewer without local run artifacts."""
import csv
import json
from pathlib import Path
from statistics import median

import pytest

from tools import lead_review as viewer, report_lead as review

ROOT = Path(__file__).resolve().parents[1]/"review"/"g1-lead"


def doc(name):
    return json.loads((ROOT/(name+".json")).read_bytes())


def read(name):
    with (ROOT/(name+".csv")).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def test_rebuild_study_and_screen():
    report = doc("summary")
    decision = doc("decision")
    screen = json.loads(review.SCREEN.read_bytes())
    assert screen == decision["screen"]
    rows = read("scores")
    cases = {r["case"]: r for r in review.ev.matrix()}
    assert len(rows) == report["audit"]["episodes"] == 400
    assert {r["case"] for r in rows} == cases.keys()
    assert {r["actor"] for r in rows} == review.ev.ACTORS
    assert sum(int(r["ticks"]) for r in rows) == report["audit"]["ticks"]
    assert report["audit"]["regression_matches"] == 64 and report["audit"]["matrix_sha256"] == review.MATRIX
    for r in rows:
        c = cases[r["case"]]
        assert r["profile"] == ("noise" if c.get("stress") else c["profile"])
        assert all(r[k] == c[k] for k in ("scene", "split", "course"))
        for k in ("passed", "wall", "pit", "clean_pass", "drop", "fall", "stop"):
            r[k] = {"True": True, "False": False}[r[k]]
        if r["scene"] == "gap":
            r["wall_ms"] = int(r["wall_ms"])
            assert r["clean_pass"] == (r["passed"] and not (r["wall"] or r["pit"]))
    stats = review.summarize(rows, screen)
    assert stats == report["stats"]
    checked = review.decide(stats, doc("replay")["overall"], screen)
    assert all(decision[k] == v for k, v in checked.items())
    assert not decision["promote"]
    with pytest.raises(ValueError):
        review.paired(rows[:-1])


def test_transfer_counts_and_decisions():
    fit = doc("fit")
    assert fit["data"]["counts"]["regression"]["episodes"] == 138
    assert fit["data"]["counts"]["holdout"]["episodes"] == 70
    assert fit["data"]["index_sha256"] == doc("servo")["source"]["index_sha256"]
    replay = doc("replay")
    assert len(replay["episodes"]) == replay["overall"]["episodes"] == 192
    assert sum(r["frames"] for r in replay["episodes"]) == replay["overall"]["frames"]
    assert replay["overall"]["nongap_active_frames"] == 0
    events = read("targets")
    assert len(events) == replay["overall"]["reach_feet"]
    assert len({(r["case"], r["actor"], r["tick"], r["foot"]) for r in events}) == len(events)
    for r in events:
        a, q, u = (float(r[k]) for k in ("assist_rad", "request_rad", "correction_rad"))
        assert abs(a) <= .020001 and abs(u) <= .070001 and abs(a+q-u) < 1.e-6 and a*q >= -1.e-10
        if r["actor"].startswith(("plan_", "fusion_")):
            assert a == 0.
    for key, expected in doc("summary")["requests_10mrad"].items():
        name, group = key.split("_")
        selected = [r for r in events if r["actor"].startswith(name+"_")
                    and (r["profile"] == "noise") == (group == "noise")]
        assert review.meaningful_requests(selected) == expected


def test_pulse_pairs_and_offline_data():
    assert viewer.encode(ROOT) == (ROOT/"data.js").read_bytes()
    rows = read("pulse")
    assert len(rows) == len({(r["case"], r["actor"]) for r in rows}) == 80
    assert doc("pulse")["branch_repeats"] == 2
    for arm, group in doc("pulse")["by_arm"].items():
        eligible = [r for r in rows if r["actor"].startswith(arm+"_") and r["eligible"] == "True"]
        assert len(eligible) == group["eligible"]
        kept = [r for r in eligible if r["truncated"] == "False" and r["before_load_mm"]]
        metric = group["by_time"]["before_load_mm"]
        assert len(kept) == metric["n"]
        if kept:
            assert median(float(r["before_load_mm"]) for r in kept) == pytest.approx(metric["median"])
        for r in eligible:
            key = "assist_rad" if arm in ("lead", "servo") else "reach_rad"
            assert float(r[key]) == float(r["withdrawn_rad"])
