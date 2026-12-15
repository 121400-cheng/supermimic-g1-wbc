"""Harbor SIL transfer, contact assumptions and negative controls."""

import json
import os
import shutil
import subprocess
import sys

import pytest

from tools import harbor_stop as hs


def saved():
    return json.loads(hs.OUT.read_bytes())


def test_stop_panel_and_outcomes():
    doc = saved()
    hs.verify(doc)
    assert doc["protocol"]["branches"] == 122 and not doc["protocol"]["promote"]
    group = doc["summary"]["all"]["combined"]
    a = group["arms"]
    assert a["missing"]["failures"] == a["missing"]["n"] == 16
    assert a["passive"]["preloaded"] == a["seat"]["controlled"] == 0
    assert a["cradle"]["preloaded"] == 16 and a["cradle"]["controlled"] == 0
    assert a["cradle"]["powered"] < a["passive"]["powered"]
    pair = group["pairs"]["cradle_vs_passive"]
    assert pair["passive_drop_mm"]["lower"] == pair["descent_mps"]["lower"] == 16
    assert group["pairs"]["cradle_vs_seat"]["torso_deg"]["lower"] == 16
    assert a["cradle"]["rest"]["torso_deg"]["min"] > 20
    dual = a["dual"]
    assert dual["powered"] == dual["controlled"] == dual["complete"] == 16
    assert dual["recovered"] == 8 and dual["post_over_ticks"] == 0
    assert doc["summary"]["remaining"]["combined"]["arms"]["dual"]["complete"] == 12
    assert dual["rest"]["pre_mean_n"]["min"] >= 130
    assert dual["rest"]["torso_deg"]["max"] <= 20
    assert dual["rest"]["speed_end_mps"]["max"] <= 0.05
    # Constrain the claim to externally assisted recovery. The horizontal
    # restraint applied force before the original deadline on all push trials.
    assert all(
        row["pulse"]["dual"]["rest"]["first_guide_ms"] < 25000
        for row in doc["episodes"]
    )
    assert group["pairs"]["dual_vs_cradle"]["torso_deg"]["lower"] == 16
    assert group["pairs"]["dual_vs_cradle"]["descent_mps"]["higher"] == 16
    stress = doc["summary"]["stress"]
    assert stress["loss"]["failures"] == 8
    assert stress["offset"]["controlled"] == stress["deep"]["preloaded"] == 0


def test_tampered_history_and_unavailable_support():
    row = next(r for r in saved()["episodes"] if r["case"].startswith("h6_"))
    t = row["pulse"]["cradle"]
    t["trace"][124][4] = 0
    with pytest.raises(ValueError, match="History mismatch"):
        hs.check_trace(t)
    t = row["pulse"]["missing"]
    t["rest"]["pad_peak_n"] = 100
    with pytest.raises(ValueError, match="fixture load"):
        hs.validate(t, "missing", True)
    t = row["pulse"]["passive"]
    t["controlled"] = True
    with pytest.raises(ValueError, match="Misclassified"):
        hs.validate(t, "passive", True)
    row["stress"]["loss"]["prefix_sha256"]["25600"] = "broken"
    with pytest.raises(ValueError, match="Mismatched prefix"):
        hs.h.h.prefix(row["stress"]["loss"], row["pulse"]["cradle"], 25600)


def test_latches_before_and_during_transfer():
    doc = saved()
    for arm, times in hs.INJECT.items():
        for name in hs.b.FAULTS:
            for ms in times:
                t = doc["negative"][f"{arm}_{name}_{ms}"]
                assert t["active_ms"] == ms and t["reason"] == hs.tide.NEGATIVE[name]
                assert not t["controlled"] and not t["bounded"]
                assert (t["rest"]["pre_mean_n"] > 0) == (ms == 24600)
    doc["negative"]["cradle_nan_24600"]["reason"] = "deadline"
    with pytest.raises(ValueError, match="Unauthorized transition"):
        hs.verify(doc)


@pytest.mark.skipif(
    not shutil.which("g++") or sys.platform != "linux", reason="Linux C++20 required"
)
def test_actual_contacts_and_qualification(tmp_path):
    source = tmp_path / "test.cpp"
    source.write_text(
        r"""
#include <algorithm>
#include <cassert>
#include <cmath>
#include <iostream>
#include <string>
#include "harbor_stop/settle.hpp"
struct Owner {int owner_ticks=0;float dp=0,dr=0,extension=0;};
struct State {float projected_gravity[3]{0,0,-1};};
struct Feet {float confidence=1,weight=.5f,vx=0,vy=0;};
struct Data {
    double xpos[6]{},xipos[6]{},xfrc_applied[12]{};
    double xmat[18]{1,0,0,0,1,0,0,0,1,1,0,0,0,1,0,0,0,1};
};
void mju_mulMatVec3(double* v,const double*,const double* x){
    std::copy(x,x+3,v);
}
void mju_cross(double* v,const double* a,const double* b){
    for(int i=0;i<3;++i)v[i]=a[(i+1)%3]*b[(i+2)%3]-a[(i+2)%3]*b[(i+1)%3];
}
struct Fixture {
    int pelvis_id_=0,torso_id_=1;Data d;Data* d_=&d;
    #include "harbor_stop/pad.inc"
    void sample(int tick,const std::string& arm,double dz,double dx=0.){
        d.xfrc_applied[0]=d.xfrc_applied[1]=0;
        d.xpos[2]=dz;d.xpos[0]=dx;
        cushion(tick,arm);
    }
};
int main(){
    harbor::Settle q;Owner a;State s;Feet f;
    for(int i=0;i<100;i++)q.update("cradle",a,s,f);
    assert(q.ticks==0);
    a.owner_ticks=1;
    for(int i=0;i<79;++i)q.update("cradle",a,s,f);
    assert(!q.ticks);
    q.update("cradle",a,s,f);assert(q.ticks==1);
    f.vx=.07f;q.update("cradle",a,s,f);assert(!q.settled && q.ticks==1);
    f.vx=0;
    for(int i=0;i<900;i++)q.update("cradle",a,s,f);
    assert(q.ticks==600 && std::abs(a.extension+.28f)<1e-6);
    Fixture x;
    x.sample(11250,"cradle",0);
    x.sample(11251,"cradle",-.007);
    assert(x.d.xfrc_applied[2]==0);
    x.sample(11252,"cradle",-.018);
    assert(x.d.xfrc_applied[2]==4*180);
    x.sample(11253,"cradle",-.018);
    assert(std::abs(x.d.xfrc_applied[2]-248)<1e-8);
    assert(std::abs(x.d.xfrc_applied[4])<1e-8);
    x.sample(11254,"cradle",-.018,.005);
    assert(x.d.xfrc_applied[0]<0 && x.slip<=.55*248+1e-8);
    x.sample(11255,"cradle",-.018,.40);
    x.sample(11256,"cradle",-.018);
    assert(!x.d.xfrc_applied[2] && !x.elastic);
    Fixture y;
    y.sample(11250,"dual",0);
    y.d.xpos[3]=.017;
    y.sample(11251,"dual",0);
    assert(y.guide_force>0 && y.d.xfrc_applied[6]<0 && y.d.xfrc_applied[8]==0);
    Fixture z;
    z.sample(11250,"loss",0);
    z.d.xpos[3]=.050;
    z.sample(12799,"loss",-.015);
    assert(z.guide_force>0 && z.d.xfrc_applied[2]>0);
    z.sample(12800,"loss",-.018);
    for(auto force:z.d.xfrc_applied)assert(force==0);
}
""",
        encoding="utf8",
    )
    exe = tmp_path / "stop"
    subprocess.run(
        [
            "g++",
            "-std=c++20",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-Itools",
            source,
            "-o",
            exe,
        ],
        check=True,
        timeout=60,
    )
    subprocess.run([exe], check=True, timeout=10)


@pytest.mark.skipif(
    os.getenv("HARBOR_STOP_REPLAY") != "1",
    reason="Historical MuJoCo assets and C++ fixture build required",
)
def test_native_replay(tmp_path):
    out = tmp_path / "replayed.json"
    subprocess.run(
        [sys.executable, "-m", "tools.harbor_stop", "--out", out], check=True
    )
    assert json.loads(out.read_bytes()) == saved()
