"""The public 720-case table is enough to reconstruct the paired factorial screen."""
import csv
import json
from pathlib import Path

import pytest

from tools import report_horizon as review
from tools import horizon_review as viewer
from tools.check_horizon import summarize as recompute
from tools.step_data import sha

ROOT = Path(__file__).resolve().parents[1]/"review"/"g1-horizon"


def doc(name):
    return json.loads((ROOT/(name+".json")).read_bytes())


def records():
    with (ROOT/"scores.csv").open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        for key in ("passed", "fall", "stop", "drop", "wall", "pit", "clean_pass"):
            assert row[key] in ("True", "False")
            row[key] = row[key] == "True"
        if row["scene"] == "gap":
            row["wall_ms"] = int(row["wall_ms"])
            assert bool(row["wall_ms"]) == row["wall"]
            assert row["clean_pass"] == (row["passed"] and not row["wall"] and not row["pit"])
    return rows


def test_rebuild_full_factorial():
    report = doc("summary")
    proof = report["audit"]
    decision = doc("decision")
    replay = doc("replay")
    assert sha(review.SCREEN) == review.SCREEN_SHA
    for name, digest in decision["sha256"].items():
        assert sha(ROOT/name) == digest
    assert proof["native_regenerated"] and proof["regression_matches"] == 64
    assert proof["matrix_sha256"] == replay["matrix_sha256"] == review.MATRIX
    assert proof["summary_sha256"] == replay["summary_sha256"]
    rows = records()
    assert sum(int(r["ticks"]) for r in rows) == proof["ticks"]
    assert proof["episodes"] == len(rows) == 720
    assert len(report["models"]) == 18 and sorted(report["models"]) == sorted(proof["actors"])
    assert replay["overall"]["episodes"] == len(replay["episodes"]) == 384
    assert replay["overall"] == recompute(replay["episodes"])
    for arm in review.ev.ROLES[1:]:
        for split in ("primary", "noise"):
            runs = [r for r in replay["episodes"] if r["actor"].startswith(arm+"_")
                    and (r["profile"] == "noise") == (split == "noise")]
            assert replay["by_arm"][arm+"_"+split] == recompute(runs)
    assert {(r["actor"], r["case"]) for r in replay["episodes"]} == {
        (r["actor"], r["case"]) for r in rows if r["split"] == "holdout" and not r["actor"].startswith("base_")}
    screen = json.loads(review.SCREEN.read_bytes())
    stats = review.summarize(rows[::-1], screen)
    assert stats == report["stats"] and decision["screen"] == screen
    assert decision["checks"]["unchanged_nongap"] and decision["checks"]["bounded"]
    assert decision["checks"]["slew"] and not decision["promote"]
    assert replay["overall"]["max_onnx_error"] == 0
    if replay["overall"]["divergent_frames"]:
        assert not decision["checks"]["coherent"] and not decision["further_validation"]
        assert any(r["max_actor_error"] > screen["max_action_error"] for r in replay["episodes"])
    for key, value in review.decide(stats, replay["overall"], screen).items():
        assert decision[key] == value
    for group in stats.values():
        gap = group["gap"]
        for i, name in enumerate(review.FACTORS_ORDER):
            effect = gap["factorial"][name]
            assert effect["n"] == gap["n"]*4
            pairs = effect["contexts"]
            assert len(set(pairs)) == 4
            for pair in pairs:
                on, off = pair.split("_vs_")
                assert "base" not in (on, off)
                flags = [a-b for a, b in zip(review.FACTORS[on], review.FACTORS[off], strict=True)]
                assert flags == [int(j == i) for j in range(3)]
            for metric in ("passed", "clean_pass", "fall"):
                for k in ("net", "gained", "lost"):
                    assert sum(gap["paired"][p][metric][k] for p in pairs) == effect[metric][k]


def test_unmatched_and_mislabeled_trials_fail_closed():
    rows = records()
    screen = json.loads(review.SCREEN.read_bytes())
    with pytest.raises(ValueError):
        review.summarize(rows[:-1], screen)
    with pytest.raises(ValueError):
        review.summarize([rows[1], *rows[1:]], screen)
    next(r for r in rows if r["profile"] == "noise")["profile"] = "combined"
    with pytest.raises(ValueError):
        review.summarize(rows, screen)


def test_public_evidence_is_from_one_campaign():
    summary, replay = doc("summary"), doc("replay")
    expected = summary["audit"]["summary_sha256"]
    for name in ("effort", "divergence", "demo", "pulse", "survival"):
        assert doc(name)["summary_sha256"] == expected
    assert doc("pulse")["impulse_sha256"] == doc("precision")["impulse_sha256"] == sha(ROOT/"impulse.json")
    assert doc("survival")["pulse_sha256"] == sha(ROOT/"pulse.json")
    assert doc("demo")["files"]["comparison.gif"] == sha(ROOT/"comparison.gif")
    assert doc("effort")["csv_sha256"] == sha(ROOT/"effort.csv")
    assert doc("divergence")["csv_sha256"] == sha(ROOT/"divergence.csv")
    traces = {(r["actor"], r["case"]): r["trace_sha256"] for r in replay["episodes"]}
    assert len(doc("pulse")["episodes"]) == 40
    for run in doc("pulse")["episodes"]:
        assert run["trace_sha256"] == traces[run["actor"], run["case"]]
    assert all(actor["onnx_sha256"] == summary["models"][key] for key, actor in doc("precision")["actors"].items())
    assert (ROOT/"index.html").read_bytes() == viewer.render(viewer.payload(ROOT), viewer.evidence(ROOT))


def test_only_genuine_primary_clean_gain_qualifies():
    screen = json.loads(review.SCREEN.read_bytes())
    stats = doc("summary")["stats"]
    # Isolate the clean-pass rule from the independent numerical checks.
    evidence = dict(nongap_active_frames=0, max_deployed_delta_rad=.07, max_excess_rad=0.,
                    max_inner_slew_rad=.04, max_actor_error=0., max_onnx_error=0.,
                    max_target_error_rad=0., max_deployed_error_rad=0.)
    for name in ("regression", "primary", "noise"):
        for ref in ("base", "lead"):
            pair = "horizon_vs_"+ref
            group = stats[name]
            effect = group["gap"]["paired"][pair]
            for k in ("passed", "fall", "stop", "clean_pass"):
                effect[k]["net"] = 0
            group["nongap"]["paired"][pair]["identical"] = group["nongap"]["n"]
    def eligible():
        return "horizon" in review.decide(stats, evidence, screen)["further_validation"]
    assert not eligible()
    for ref in ("base", "lead"):
        stats["primary"]["gap"]["paired"]["horizon_vs_"+ref]["clean_pass"]["net"] = 1
    assert eligible()
    evidence["max_actor_error"] = .00011
    assert not eligible()
    evidence["max_actor_error"] = 0.
    stats["noise"]["gap"]["paired"]["horizon_vs_lead"]["fall"]["net"] = 1
    assert not eligible()
