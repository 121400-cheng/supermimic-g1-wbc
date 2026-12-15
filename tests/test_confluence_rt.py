"""Joint response, motion clocks, model isolation and adverse regressions."""

import csv
import io
import json
import shutil
import subprocess

import numpy as np
import pytest
from tools import confluence_review as cr, confluence_predict as cp

A = "gap246_offset99_v82_jitter/s1"
B = "gap250_offset99_v82_jitter/s1"


def test_same_echo_different_projection_and_repeated_sweep():
    arms = cr.group(cr.read("counter")["rows"])
    counter = arms["cfbase"]
    assert (
        counter[A]["requests"][0]["ack"]
        == counter[B]["requests"][0]["ack"]
        == [8, 16, 8, 3, 16]
    )
    assert counter[A]["preview"]["cfSignature"] != counter[B]["preview"]["cfSignature"]
    assert counter[A]["fall"] and counter[B]["passed"]
    sweep = cr.group(cr.read("sweep")["rows"])
    assert [j for j in range(7) if sweep["cfL" + str(j)][A]["passed"]] == [0, 1, 2]
    assert [j for j in range(7) if sweep["cfL" + str(j)][B]["passed"]] == [6]
    assert cr.guard_choice(arms["cfzero"][A]["preview"])
    assert not cr.guard_choice(arms["cfzero"][B]["preview"])
    assert B in cr.guard_fit(arms)["held_out"]["new_fall"]


def test_timing_audit_rejects_stale_and_forged_advance():
    r = cr.group(cr.read("counter")["rows"])["cfjoint"][A]
    cr.verify_decision(r, "cfjoint")
    r["events"][0]["age"] = 12
    with pytest.raises(ValueError, match="clock"):
        cr.verify_decision(r, "cfjoint")
    r["events"][0]["age"] = 6
    r["preview"]["cfMean"] += 0.1
    with pytest.raises(ValueError, match="Joint decision"):
        cr.verify_decision(r, "cfjoint")
    r["preview"]["cfMean"] -= 0.1
    r["requests"][1]["lead"] = 0
    with pytest.raises(ValueError, match="Second intervention"):
        cr.verify_decision(r, "cfjoint")


def test_weight_regeneration_and_no_future_features():
    model = cr.read("joint-model")
    cp.check_fit(model)
    assert cp.evaluate(model) == cr.read("joint-predictions")
    row = cp.samples(cr.read("routes"))[0]

    def prediction():
        return cp.forecast(
            model["models"]["joint"], row["requests"][0], row["preview"], "joint"
        )

    current = prediction()
    row["post"]["200"]["tilt"] += 100
    row["requests"][0]["drop"] = 9
    row["preview"]["cfSignature"] = 2345
    row["preview"]["cfLead"] = 0
    np.testing.assert_array_equal(prediction(), current)
    row["preview"]["referencevalid"] = 0
    assert prediction() is None
    row["preview"]["referencevalid"] = 1
    row["preview"]["referenceheight"] = float("nan")
    with pytest.raises(ValueError, match="Bad forecast input"):
        prediction()


def test_public_artifacts_and_no_silent_regression():
    data = cr.generate()
    for name, content in data.items():
        assert (cr.OUT / name).read_bytes() == content
    d = json.loads(data["summary.json"])
    assert d["logical_trials"] == 1290 and not d["default_enabled"]
    assert len(list(csv.DictReader(io.StringIO(data["scores.csv"].decode())))) == 1290
    metrics = d["panels"]["routes"]["vs"]["cfboth"]
    assert (
        len(metrics["avoided_fall"]) == 2
        and not metrics["new_fall"]
        and not metrics["screen"]
    )
    assert len(d["panels"]["rest"]["vs"]["cfboth"]["new_fall"]) == 6
    assert all(not v["changed"] for v in d["links"]["fixed"]["vs"].values())
    assert d["guard"]["counter"]["vs"]["cfguard"]["avoided_fall"]
    assert not d["calibration"]["held_out"]["screen"]


@pytest.mark.skipif(not shutil.which("g++"), reason="C++20 required")
def test_native_compare_guard(tmp_path):
    src = tmp_path / "decision.cpp"
    src.write_text(
        r"""
#include "confluence_rt/joint.hpp"
#include <cassert>
#include <limits>
int main(){
    using namespace confluence;
    bridge::Estimate e{8,16,8,3,16};
    Projection a{},b{};
    a.valid=b.valid=true;
    for(auto& x:a.trial)x.rms=2.;
    for(auto& x:b.trial)x.rms=1.;
    assert(compare(a,b,e,false).accept);
    assert(!compare(a,b,{},false).accept);
    assert(!active({8,8,1,0,8}) && !active({8,22,5,2,14}));
    b.trial[2].clearance=-.051;
    assert(!compare(a,b,e,false).accept && compare(a,b,e,true).accept);
    b.trial[2].clearance=0.;
    b.trial[2].wrench=1.5;
    assert(!compare(a,b,e,false).accept);
    b.trial[2].rms=std::numeric_limits<double>::quiet_NaN();
    assert(!compare(a,b,e,false).accept);
    b.valid=false;
    assert(!compare(a,b,e,true).accept);
}
""",
        encoding="utf8",
    )
    path = tmp_path / "test"
    subprocess.run(
        [
            "g++",
            "-std=c++20",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-Itools",
            src,
            "-o",
            path,
        ],
        check=True,
        timeout=60,
    )
    subprocess.run([path], check=True, timeout=12)


def test_parallel_publication_and_dropped_plans():
    data = cr.read("race")
    timing = cr.timing(data, True)
    assert timing["cfworker"]["raced"] == 4
    row = next(
        r for r in data["rows"] if r["actor"].startswith("cfworker_") and r["requests"]
    )
    row["requests"][0].update(paired=False, ready=False, lead=3)
    with pytest.raises(ValueError, match="Unpublished candidate"):
        cr.timing(data, True)
    data = cr.read("wall")
    req = next(q for r in data["rows"] for q in r["requests"] if q.get("admit"))
    req["wall_ms"] = 10.001
    with pytest.raises(ValueError, match="Late adoption"):
        cr.timing(data)
