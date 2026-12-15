"""Anchor. Native confirmation edges, denied commands and paired studies."""

import json
import shutil
import subprocess

import numpy as np
import pytest

from tools import eval_anchor as ev, anchor_review as review, anchor_edge as edge
from tools import (
    anchor_check,
    anchor_trace,
    anchor_stress,
    anchor_split,
    anchor_bench,
    report_anchor as report,
)


def read(name):
    return json.loads((ev.REVIEW / (name + ".json")).read_bytes())


@pytest.mark.skipif(not shutil.which("g++"), reason="Needs a native C++20 compiler")
def test_boundary_and_invalidated_seed(tmp_path):
    cpp = tmp_path / "gate.cpp"
    cpp.write_text(
        """
    #include "confirm.hpp"
    #include <cassert>
    using namespace anchor;
    int main(){
        Seed draft;
        std::array<float,116> x{};
        Telemetry out;
        const auto admit=[&](int t=120,int leg=0,double eta=90.,int epoch=2) {
            out={};
            return draft.check(t,leg,eta,8.,epoch,x,out);
        };
        assert(admit()==Gate::absent);
        draft.tick=100;draft.epoch=2;draft.foot=0;draft.eta=130.f;
        assert(admit(99)==Gate::absent);
        assert(admit()==Gate::ready && out.prime_age==40 && out.discrepancy==0);
        assert(admit(103)==Gate::stale && admit(156)==Gate::stale);
        assert(admit(120,1)==Gate::opposite);
        assert(admit(120,0,114.)==Gate::ready && admit(120,0,114.1)==Gate::inconsistent);
        assert(admit(120,0,90.,3)==Gate::terrain);
        assert(admit(141,0,48.)==Gate::ready && admit(141,0,47.)==Gate::late);
        x[115]=52.f;assert(admit()==Gate::late);x[115]=0.f;
        x[15]=-11.f;assert(admit()==Gate::rapid);
        draft.clear();assert(admit()==Gate::absent);
    }
    """,
        encoding="ascii",
    )
    exe = tmp_path / "test_gate"
    subprocess.run(
        [
            "g++",
            "-std=c++20",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-I",
            "tools/anchor_rt",
            cpp,
            "-o",
            exe,
        ],
        check=True,
    )
    subprocess.run([exe], check=True)


def test_fresh_and_balanced_matrix():
    rows = ev.matrix()
    assert len(rows) == 40 and len(ev.ACTORS) == 18
    historical = ev.prior_stage.matrix()
    assert {c["case"] for c in rows if c["group"] == "regression"} == set(ev.BACK)
    extra = ev.read(ev.prior_stage.REVIEW / "priority.json")["protocol"]["cases"]
    old = {c["course"] for c in historical + extra}
    assert all(c["course"] not in old for c in rows if c["group"] != "regression")
    for g in ev.GROUPS[:6]:
        assert len({c["course"] for c in rows if c["group"] == g}) == 5


def test_separate_early_and_confirmed_alarms():
    rows = read("events")["episodes"]
    for r in rows:
        arm = r["actor"][:-3]
        if arm not in ev.DUAL:
            assert not r["decisions"]
            continue
        by_tick = {d["tick"]: d for d in r["decisions"]}
        for p in r["plans"]:
            v = by_tick[p["tick"]]
            assert v["gate"] == 1 and v["leg"] == p["side"]
            assert 8 <= p["prime_age"] <= 110 and abs(p["discrepancy"]) <= 24.00001
            prior = by_tick[p["tick"] - int(p["prime_age"] / 2)]
            assert prior["preview"] == 0 and prior["long_leg"] == p["side"]
            assert prior["preview_epoch"] == p["epoch"]
            assert (p["candidate"] % 100 >= 12) == bool(p["use_warm"])
            assert p["used_ms"] == p["lag_ms"]
            assert not p["advanced"]


def test_reference_identity_and_rollout_vs_local_avoidance():
    e = read("edge")
    stats = e["stats"]
    assert edge.aggregate(e["rows"]) == stats and stats["matched"] == 40
    for r in e["rows"]:
        for a in ev.DUAL:
            item = r["arms"][a]
            if item["first_send_ms"] is not None:
                assert item["first_send_ms"] >= r["pulse_ms"]
            if item["control"]:
                assert not item["control"]["long_only"]
    f = review.follow(e["rows"])
    assert f["anchor"] == dict(n=10, passed=5, fall=3, next_600=1)
    assert stats["pairs"]["anchor_vs_tide"]["missing"] == 7


def test_delay_stress_preserves_queue_and_budget():
    case = next(r for r in ev.matrix() if r["group"] == "both")
    for link, (delay, jitter) in anchor_stress.LINKS.items():
        a, b = [anchor_stress.definition(case, k, link) for k in ("orient", "anchor")]
        assert a == b and a["flags"] is not case["flags"]
        assert a["budget_ms"] == 8 and a["timing_case"] == case["timing_case"]
        for name, v in (("--actuator-ms", delay), ("--jitter-ms", jitter)):
            assert a["flags"][a["flags"].index(name) + 1] == str(v)
    d = read("stress")
    assert d["repeated"] and anchor_stress.aggregate(d["rows"]) == d["stats"]
    with pytest.raises(ValueError):
        anchor_stress.aggregate(d["rows"][:-1] + d["rows"][:1])


def test_gate_candidate_split():
    d = read("split")
    assert d["repeated"] and anchor_split.summarize(d["rows"]) == d["stats"]
    assert d["stats"]["confirm"]["warm"] > 0
    for r in d["rows"]:
        if not all(
            r["arms"]["lite"][k] == r["arms"]["confirm"][k] for k in anchor_split.FILES
        ):
            event = r["first_difference"]
            assert event["lite"]["gate"] == event["confirm"]["gate"] == 1
            assert event["lite"]["trigger"] == event["confirm"]["trigger"]


def test_independent_replication():
    d = read("replication")
    assert anchor_check.summarize(d["rows"]) == d["stats"]
    assert d["repeated"] and not d["promote"]
    cases = anchor_check.cases()
    assert len({c["course"] for c in cases}) == 4
    assert not {c["course"] for c in cases}.intersection(
        c["course"] for c in ev.matrix()
    )
    for a in anchor_check.ARMS:
        assert all(d["stats"][g][a]["n"] == 8 for g in anchor_check.CONDITIONS)
        v = d["stats"]["all"][a]
        assert (
            v["passed"] + v["lite_gains"] - v["lite_losses"]
            == d["stats"]["all"]["lite"]["passed"]
        )
    with pytest.raises(ValueError):
        anchor_check.summarize(d["rows"][1:] + d["rows"][1:2])


def test_posthoc_first_divergence_and_outcomes():
    t, ref = read("trace"), read("replication")
    assert t["stats"] == anchor_trace.summarize(t["rows"], ref["rows"])
    assert t["stats"]["all"]["gate"]["passed"] == 10
    losses = [
        r
        for r in t["rows"]
        if r["arms"]["short"]["passed"] and not r["arms"]["lite"]["passed"]
    ]
    assert len(losses) == 2 and all(r["group"] == "both" for r in losses)
    first, second = sorted(losses, key=lambda r: r["case"])
    assert first["diff"]["gate"]["after"]["gate_reason"] == "absent"
    assert first["diff"]["lite"] is None and first["arms"]["gate"]["fall"]
    assert second["arms"]["gate"]["passed"] and second["arms"]["lite"]["fall"]
    assert (
        second["diff"]["lite"]["before"]["veto"]
        and not second["diff"]["lite"]["after"]["veto"]
    )
    first["arms"]["short"]["pose_sha256"] = "modified"
    with pytest.raises(ValueError, match="Changed replication"):
        anchor_trace.summarize(t["rows"], ref["rows"])


def test_shadow_timing_mask():
    x = np.zeros((4, 8), dtype=np.uint64)
    x[:, 4] = [0, 128, 512 + 1 + 4, 512 + 1 + 4]
    x[:, 5] = [0, 128, 512, 512 + 1 + 4]
    z = anchor_bench.masks(x)
    assert z["quiet"].tolist() == [True, False, False, False]
    assert np.flatnonzero(z["preparation"]).tolist() == [1]
    assert np.flatnonzero(z["suppressed"]).tolist() == [2]
    assert np.flatnonzero(z["both_accepted"]).tolist() == [3]
    x[1, 5] += 1
    with pytest.raises(ValueError):
        anchor_bench.masks(x)


def test_portable_review_and_rejected_mixed_studies():
    files = {k: (ev.REVIEW / k).read_bytes() for k in review.FILES}
    assert review.render(files) == (ev.REVIEW / "index.html").read_bytes()
    summary = read("summary")
    assert not summary["meets_screen"] and not summary["promote"]
    assert report.decide(summary["stats"], read("edge"))["gates"] == summary["gates"]
    rep = read("replication")
    rep["criterion_met"] = not rep["criterion_met"]
    with pytest.raises(ValueError, match="Incorrect replication decision"):
        review.render(dict(files, **{"replication.json": json.dumps(rep).encode()}))
    files["scores.csv"] += b"\n"
    with pytest.raises(ValueError):
        review.render(files)
