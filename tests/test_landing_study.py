"""Physical timing, admissible fallback and exact provenance for G1 Landing."""

import json
import shutil
import subprocess
import numpy as np
import pytest
from tools import eval_landing as ev, landing_contact as contact
from tools import (
    landing_choice as choice,
    landing_phase as phase,
    landing_review as review,
)


def read(k):
    return json.loads((ev.REVIEW / (k + ".json")).read_bytes())


def test_distinct_heldout_routes_and_crossed_queue():
    grid = ev.matrix()
    routes = {x["course"] for x in grid if x["group"] in ev.GROUPS}
    extra = {x["course"] for x in choice.cases() if x["group"] in choice.LINKS}
    assert len(routes) == 5 and len(extra) == 4 and not routes.intersection(extra)
    for c in grid:
        if c["group"] != "stress":
            continue
        base = next(
            r for r in grid if r["group"] == "both" and r["course"] == c["course"]
        )
        assert (
            c["timed"]
            and c["dynamic"]
            and c["budget_ms"] == 8
            and c["timing_case"] == base["timing_case"]
        )
        flags = base["flags"].copy()
        for k, v in (("--jitter-ms", "4"), ("--actuator-ms", "12")):
            flags[flags.index(k) + 1] = v
        assert flags == c["flags"]


def test_historical_references_are_selected_by_actor_and_scenario():
    trials = {(c["case"], a) for c in ev.matrix() for a in ev.ACTORS}
    prior = {
        (r["case"], a + "_" + r["seed"])
        for r in ev.read(ev.prior_stage.REVIEW / "trace.json")["rows"]
        for a in r["arms"]
    }
    matched = {(case, actor) for actor, case in ev.references()} & trials
    assert len(matched) == 24 and len(prior & trials) == 18
    controls = {
        (c["case"], a) for c in ev.prior_stage.matrix() for a in ev.prior_stage.ACTORS
    } & trials
    assert len(controls) == 16 and not controls.intersection(matched)
    assert (
        len(controls | matched) == read("summary")["audit"]["historical_matches"] == 40
    )


def test_touchdown_requires_fresh_sustained_load():
    p = np.zeros(250)
    p[0:22] = 50
    p[30:34] = 50
    p[40:45] = 40
    assert contact.onset(p, 10) == 40
    assert contact.onset(p, 41) is None
    p[209:214] = 42
    assert contact.onset(p, 10) == 40
    p[40:45] = 0
    assert contact.onset(p, 10) == 209
    p[209:215] = 0
    p[210:215] = 42
    assert contact.onset(p, 10) is None


def test_window_is_heading_relative_and_no_zero_padding():
    p = {k: np.zeros(61) for k in contact.OBS}
    p["yaw"].fill(np.pi / 2)
    p["y"][:] = np.linspace(0, 0.12, 61)
    p["x"][10] = -0.034
    p["left_wall"][10:13] = 1
    p["right_wall"][11:14] = 1
    p["left_support_fz"][10:] = 70
    value = contact.window(p, 0, 120)
    assert value["drift_mm"] == 34 and value["advance_mm"] == 120
    assert value["wall_ms"] == 8 and value["unsupported_ms"] == 18
    assert contact.window(p, 1, 120) is None


def test_receipt_supersession_and_clock_consistency():
    p = dict(
        packet_seq=np.array([0, 1, 1, 3]),
        applied_seq=np.array([0, 10, 10, 12]),
        stop=np.zeros(4),
        send_age_us=np.array([0, 2000, 4000, 2000]),
    )
    d = dict(
        bias=np.ones(4),
        ff=np.zeros(4),
        actuator_ms=np.array([2] * 4),
        seq=np.arange(10, 14),
    )
    z = contact.packet_counts(p, d)
    assert z == dict(sent=4, received=2, active_ms=6, delay_sum_ms=4, delay_abs_ms=0)
    p["send_age_us"][2] = 2000
    with pytest.raises(ValueError):
        contact.packet_counts(p, d)


@pytest.mark.skipif(not shutil.which("g++"), reason="C++20 compiler required")
def test_missing_only_recovery_and_limits(tmp_path):
    src = tmp_path / "recover.cpp"
    src.write_text(
        """
#include "admission.hpp"
#include <cassert>
#include <limits>
int main(){
    std::array<float,116> x{};
    x[41]=-1; x[112]=1; x[111]=8; x[115]=8;
    auto ok=[&](double eta=54.,bool authorized=true,bool absent=true){
        return landing::recover(x,1,eta,8.,authorized,absent);
    };
    assert(ok() && !ok(53.99) && !ok(60.,false) && !ok(60.,true,false));
    x[115]=42;assert(!ok());x[115]=8;
    x[21]=-11;assert(!ok());x[21]=0;
    x[41]=-.94f;assert(!ok());x[41]=-1;
    x[75]=std::numeric_limits<float>::quiet_NaN(); assert(!ok());
}
""",
        encoding="ascii",
    )
    exe = tmp_path / "recover"
    subprocess.run(
        [
            "g++",
            "-std=c++20",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-I",
            "tools/landing_rt",
            src,
            "-o",
            exe,
        ],
        check=True,
    )
    subprocess.run([exe], check=True)


def test_intervention_before_divergence_and_repair():
    d = read("landing")
    assert d["stats"] == contact.aggregate(d["rows"])
    assert contact.decide(d["rows"], d["stats"]) == d["gates"] and not d["screen_pass"]
    assert {k for k, v in d["gates"].items() if not v} == {
        "gaps_short_falls",
        "gaps_rescue_falls",
    }
    for r in d["rows"]:
        for f in r["first"].values():
            if f and f["pose_ms"] is not None:
                assert f["pose_ms"] > f["ms"]
    with pytest.raises(ValueError):
        contact.aggregate(d["rows"][:-1] + d["rows"][:1])


def test_followup_arm_pairing():
    c = read("choice")
    actual = choice.summarize(c["rows"])
    assert (
        c["repeated"]
        and actual["stats"] == c["stats"]
        and actual["decisions"] == c["decisions"]
    )
    with pytest.raises(ValueError):
        choice.summarize(c["rows"][:-1])
    t = read("phase")
    assert t["repeated"] and phase.summarize(t["rows"]) == t["stats"]
    for r in t["rows"]:
        for name, parent in [("first", "drive"), ("later", "rescue")]:
            if r["switch_ms"][name] is None:
                assert (
                    r["arms"][name]["pose_sha256"] == r["arms"][parent]["pose_sha256"]
                )


def test_review_rejects_mixed_results():
    files = {k: (ev.REVIEW / k).read_bytes() for k in (*review.INPUTS, *review.EXTRA)}
    assert review.render(files) == (ev.REVIEW / "index.html").read_bytes()
    files["scores.csv"] += b"\\n"
    with pytest.raises(ValueError, match="Mixed reports"):
        review.render(files)
