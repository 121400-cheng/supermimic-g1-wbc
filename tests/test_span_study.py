"""Span admission, terrain state and release evidence."""

import shutil
import subprocess
import sys

import numpy as np
import pytest

from tools import eval_span as ev, report_span as rp
from tools import span_review as review


@pytest.mark.skipif(
    sys.platform != "linux" or not shutil.which("g++"), reason="C++20 Linux"
)
def test_lip_epoch_and_motion(tmp_path):
    source = tmp_path / "terrain.cpp"
    source.write_text(r"""
#include "control_span.hpp"
#include <cassert>
using namespace span;
int main(){
    Packet x{};
    x[41]=-1; x[42]=.81; x[109]=-.12; x[110]=.11; x[112]=1;
    for(int i:{0,6}){x[i]=-.35; x[i+3]=.7; x[i+4]=-.35;}
    Terrain t;
    assert(!t.valid());
    t.update(x,true); assert(t.valid() && t.epoch==1 && t.age()==0);
    t.latch();
    for(int j=0;j<111;++j)t.update(x,false);
    assert(!t.valid() && t.locked());
    for(int j=0;j<112;++j)t.update(x,j%10==0);
    assert(t.locked());
    x[110]=.9;
    t.update(x,true);assert(t.locked());
    for(int j=0;j<9;++j)t.update(x,false);
    t.update(x,true);assert(!t.locked() && t.epoch==2);
    x[110]=.11;
    for(int foot:{0,1}){
        for(bool lock:{true,false}){
            Planner planner;
            Info info{};
            auto start=planner.step(x,foot,80,8,true,true,lock,info);
            assert(start.stage==1 && start.side==foot && info.expected>.25 && info.section>0);
            bool hold=false,fall=false;
            for(int j=1;j<150;++j){
                auto m=planner.step(x,j==50?1-foot:-1,80,8,true,j%10==0,lock,info);
                if(j==50)assert(m.rejected==4 && m.side==foot);
                hold|=m.stage==2; fall|=m.stage==3;
                for(int axis=0;axis<12;++axis){
                    assert(std::abs(m.q[axis])<=.055001 && std::abs(m.dq[axis])<=2.063 && std::abs(m.ddq[axis])<=127.1);
                    if(axis/6!=foot)assert(!m.q[axis] && !m.dq[axis] && !m.ddq[axis]);
                }
            }
            assert(hold && fall);
            auto repeat=planner.step(x,foot,80,8,true,true,lock,info);
            assert(lock ? (repeat.rejected==5&&!repeat.stage) : repeat.stage==1);
            assert(!planner.step(x,-1,0,8,false,false,lock,info).stage);
            assert(!planner.step(x,-1,0,8,true,false,lock,info).stage);
            planner.reset();
            assert(planner.step(x,foot,80,8,true,false,lock,info).rejected==1);
            assert(planner.step(x,foot,80,8,true,true,lock,info).stage);
            x[7]=std::numeric_limits<float>::quiet_NaN();
            assert(!planner.step(x,-1,0,8,true,false,lock,info).stage);
            x[7]=0;
            assert(!planner.step(x,-1,0,8,true,true,lock,info).stage);
        }
    }
}
""")
    exe = tmp_path / "terrain"
    subprocess.run(
        [
            "g++",
            "-std=c++20",
            "-O2",
            "-Itools/span_rt",
            "-Itools/foresight_rt",
            "-Itools/cadence_rt",
            "-Itools/pivot_rt",
            "-Icpp_deploy/include",
            source,
            "-o",
            exe,
        ],
        check=True,
    )
    subprocess.run([exe], cwd=tmp_path, check=True)


def test_controller_gate_and_envelope():
    d = {k: np.zeros(3) for k in rp.prev.DIAG + rp.LIP}
    for k in ("fixed", "trigger", "adaptive", "leg"):
        d[k][:] = -1
    d["window"][:] = 80
    assert not rp.validate(d, "span", 0.70, 0).any()
    for k, val in (
        ("ff", 0.01),
        ("bias", 0.001),
        ("stage", 5),
        ("skip", 5),
        ("request", 0.056),
        ("epoch", -1),
    ):
        bad = {name: a.copy() for name, a in d.items()}
        bad[k][1] = val
        with pytest.raises(ValueError):
            rp.validate(bad, "span", 0.70, 0)


def test_coverage_screen():
    s = ev.read(ev.REVIEW / "summary.json")
    assert not s["meets_screen"] and not s["promote"]
    assert s["gates"]["repeat"] and not s["gates"]["avoidance"]
    assert s["stats"]["nongap"]["pairs"]["span_vs_relay"]["identical"] == 12
    assert s["stats"]["gaps"]["pairs"]["lock_vs_free"]["gains"] == 0
    assert ev.read(ev.REVIEW / "geometry.json")["empty"] == 2000
    with pytest.raises(ValueError):
        rp.aggregate([], [])


@pytest.fixture(scope="module")
def files():
    return {name: (ev.REVIEW / name).read_bytes() for name in review.FILES}


def test_review(files):
    page = review.render(files)
    assert page == (ev.REVIEW / "index.html").read_bytes()
    assert b"@@DATA@@" not in page


@pytest.mark.parametrize(
    "name", ["edge.json", "scores.csv", "events.json", "comparison.gif", "future.json"]
)
def test_unbound_attachment(files, name):
    with pytest.raises(ValueError):
        review.render({**files, name: files[name] + b" "})


def test_time_and_lip_bounds(files):
    import json

    events, edge, proj = [
        json.loads(files[k + ".json"]) for k in ("events", "edge", "projection")
    ]
    result = review.coverage(events, edge, proj)
    assert result == dict(
        n=31, median_ms=pytest.approx(3.7868652), timing=30, space=28, both=27
    )
    row = next(x for x in proj["rows"] if x["onset_ms"] is not None)
    row["onset_ms"] += 2
    with pytest.raises(ValueError, match="Changed contact"):
        review.coverage(events, edge, proj)


def test_only_vertical_reference_changes(files):
    import json
    from tools import span_vertical as v

    # Deck at +100 mm, nine mm deficit, pelvis descends 20 mm. No error
    # initially. Freezing the deck in the pelvis frame reverses the sign.
    a = v.difference(100, 0.85, 0.83, -0.75, -9)
    assert a["send_error_mm"] == pytest.approx(0)
    assert a["impact_error_mm"] == pytest.approx(-20)
    assert a["frozen_edge_mm"] == pytest.approx(11)
    assert v.difference(100, 0.85, 0.85, -0.75, -9)["frozen_edge_mm"] == pytest.approx(
        -9
    )
    edge = json.loads(files["edge.json"])
    doc = json.loads(files["vertical.json"])
    assert v.summarize(doc["rows"], edge) == doc["stats"]
    assert doc["stats"]["reversed"] == doc["stats"]["n"] == 31
    doc["rows"][0]["deck_m"] -= 0.001
    with pytest.raises(ValueError, match="Changed vertical"):
        v.summarize(doc["rows"], edge)
