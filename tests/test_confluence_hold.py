"""Independent checks for the powered controller and the passive fixture boundary."""

import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
import pytest

from tools import confluence_hold as c


def saved():
    return json.loads(c.OUT.read_bytes())


def test_report_reduction_and_counterexamples():
    doc = saved()
    c.verify(doc)
    assert doc["protocol"]["branches"] == 148
    assert not doc["protocol"]["promote"]
    totals = doc["summary"]["all"]["combined"]["arms"]
    for arm in ("bridge", "straight", "align", "lower", "partial"):
        s = totals[arm]
        assert s["n"] == s["failure"] == 16
        assert s["bounded"] == s["physical"]["peak_line_n"]["max"] == 0
    trial = totals["partial"]
    assert trial["powered"] == 16 and trial["recovered"] == 8
    assert trial["loss_ms"]["median"] == 1137
    pair = doc["summary"]["all"]["combined"]["pairs"]["partial_vs_straight"]
    assert pair["height_loss_500_mm"]["lower"] == 16
    assert pair["other_20ms_ns"]["lower"] == 9
    assert pair["loss_ms"]["lower"] == 3
    assert totals["sling"]["failure"] < totals["bridge"]["failure"]
    assert totals["sling"]["physical"]["lift_end_n"]["min"] > 0
    assert (
        totals["align"]["first_half_s_drop_mm"]["median"]
        < totals["straight"]["first_half_s_drop_mm"]["median"]
    )
    assert totals["align"]["powered"] < totals["straight"]["powered"]
    assert doc["summary"]["degraded"]["late_loss"]["failure"] > 0
    assert totals["lower"]["loss_ms"]["median"] < totals["bridge"]["loss_ms"]["median"]
    doc["episodes"][0]["quiet"]["bridge"]["pose_sha256"] = "altered"
    with pytest.raises(ValueError, match="Physical source"):
        c.verify(doc)


def test_stair_trace_has_full_clocks_load_and_endpoints():
    doc = saved()
    row = next(r for r in doc["episodes"] if "history" in r)
    c.check_trace(row)
    for arm, table in row["history"].items():
        assert len(table) == 225
        assert table[124][0] == 25000 and table[-1][0] == 27000
        if arm in ("bridge", "straight", "partial", "align", "lower"):
            assert all(t[6] == 0 for t in table)
    row["history"]["sling"][-1][6] = 0
    with pytest.raises(ValueError, match="Trace mismatch"):
        c.check_trace(row)


def test_fall_and_support_cannot_be_relabelled():
    doc = saved()
    for f in c.b.FAULTS:
        for ms in c.INJECT:
            t = doc["negative"][f"{f}_{ms}"]
            assert t["active_ms"] == ms and not t["bounded"]
            assert t["reason"] == c.tide.NEGATIVE[f]
    for row in doc["episodes"]:
        for group in ("pulse", "quiet", "stress"):
            for arm, t in row[group].items():
                assert t["passive"] == (arm in ("sling", "caught", *c.STRESS))
                assert t["active_ms"] <= 25000
                assert t["bounded"] == c.bounded(t)
                if t["bounded"]:
                    assert t["passive"]
                    assert t["first_failure_ms"] is None
                    assert t["contact"]["speed_end_mps"] <= 0.05
                    assert not t["post_meter"]["over_ticks"]
    doc["episodes"][0]["pulse"]["sling"]["passive"] = False
    with pytest.raises(ValueError, match="Invalid passive"):
        c.verify(doc)


@pytest.mark.skipif(
    not shutil.which("g++") or sys.platform != "linux", reason="Linux C++20 required"
)
def test_terminal_and_passive_fixture_no_mujoco(tmp_path):
    # The real fixture fragment is evaluated against a rigid torso moving
    # vertically. Forces, unilateral slack, cap and disabled line are distinct.
    src = tmp_path / "fixture.cpp"
    src.write_text(
        r"""
#include <algorithm>
#include <cassert>
#include <cmath>
#include <iostream>
#include <string>
#include "confluence_hold/terminal.hpp"
struct Owner {
    int owner_ticks=0; float dp=0,dr=0,extension=0; float q[12]{};
};
struct State {float projected_gravity[3]{0,0,-1};};
struct Feet {float confidence=1,weight=.5f,vx=0,vy=0;};
struct Contact{int geom[2]{};};
struct Model{int geom_bodyid[1]{},body_weldid[1]{};};
struct Data{
    double xfrc_applied[6]{}, xpos[3]{}, xipos[3]{}, xmat[9]{1,0,0,0,1,0,0,0,1};
    int ncon{}; Contact contact[1]{};
};
void mju_mulMatVec3(double *v,const double*,const double *b){
    std::copy(b,b+3,v);
}
void mju_cross(double *v,const double *a,const double *b){
    for(int j=0;j<3;j++)v[j]=a[(j+1)%3]*b[(j+2)%3]-a[(j+2)%3]*b[(j+1)%3];
}
auto mju_sqrt(double x){return std::sqrt(x);}
void mj_contactForce(Model*, Data*, int, double*) {}
struct Fixture {
    Model m;Data d; Model* m_=&m;Data* d_=&d;
    int torso_id_=0,la_id_=1,ra_id_=2;
    #include "confluence_hold/sling.inc"
};
int main(){
    confluence::Terminal ctl; Owner a;State s; Feet f;
    a.q[3]=.28f;a.q[9]=.36f;
    ctl.update("align",a,s,f);assert(ctl.settled==0);
    ++a.owner_ticks;
    for(int i=0;i<79;++i)ctl.update("align",a,s,f);
    assert(ctl.ticks==0);
    ctl.update("align",a,s,f);assert(ctl.ticks==1);
    f.vx=.08f; ctl.update("align",a,s,f);assert(ctl.ticks==1 && !ctl.settled);
    f.vx=0;
    for(int i=0;i<1000;++i)ctl.update("align",a,s,f);
    assert(ctl.ticks==750 && std::abs(a.extension-.22f)<.00001);
    Fixture rig{};
    rig.sling(11250,"sling");
    rig.d.xpos[2]=-.02;rig.sling(11251,"sling");
    assert(!rig.lift);
    rig.d.xpos[2]=-.032;rig.sling(11252,"sling");
    assert(rig.lift==550);
    rig.sling(11253,"sling");
    assert(std::abs(rig.lift-84)<.0001 && std::abs(rig.d.xfrc_applied[3])<1e-8);
    rig.sling(11254,"single");
    assert(!rig.tension[1] && rig.d.xfrc_applied[3]<0);
    rig.sling(12800,"late_loss");
    for(double v:rig.d.xfrc_applied)assert(v==0);
    rig.d.xpos[2]=0;rig.sling(12801,"caught");
    assert(!rig.lift);
}
""",
        encoding="utf8",
    )
    exe = tmp_path / "probe"
    subprocess.run(
        [
            "g++",
            "-std=c++20",
            "-O2",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-Itools",
            src,
            "-o",
            exe,
        ],
        check=True,
        timeout=60,
    )
    subprocess.run([exe], check=True, timeout=10)


@pytest.mark.skipif(
    os.getenv("CONFLUENCE_HOLD_REPLAY") != "1",
    reason="Historical assets and native MuJoCo build",
)
def test_native_panel():
    with tempfile.TemporaryDirectory(prefix="confluence-check-") as work:
        root = Path(work)
        with c.b.scenes(root):
            panel = c.fixtures()
            c.simulate(root, c.compile_bench(root), list(c.jobs(panel)))
            assert c.report(*c.study(root, panel)) == saved()
