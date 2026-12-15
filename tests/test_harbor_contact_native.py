"""Synthetic deterministic C++ stream. No model downloads or MuJoCo required."""

import shutil
import subprocess
from pathlib import Path

import pytest


@pytest.mark.skipif(not shutil.which("g++"), reason="C++20 compiler unavailable")
def test_sil_taper_reset_authority_and_fault_containment(tmp_path):
    # The synthetic bank only assigns mass to double support. The zero
    # short network emits 1/4, so an accidental swap of the arms is visible.
    bank = [0] * 17 + [1] * 101
    pack = (
        "constexpr double width=.2,cut=.5;\n"
        "constexpr double scales[]={" + ",".join(["1"] * 60) + "};\n"
        "constexpr double bank[]={" + ",".join(map(str, bank)) + "};\n"
        "constexpr float pack[8604]{};\n"
    )
    (tmp_path / "harbor_pack.inc").write_text(pack)
    harness = tmp_path / "test.cpp"
    harness.write_text(
        r"""
#include "feedback.hpp"
#include <cassert>
#include <limits>

struct Frame {
    int planAdmit{};
    struct {int stage{1}, side{1}; double millis{},rise_ms{64};} plan;
    struct {double deck{};} lip;
    struct {double scores[2]{},window_ms{};} steady,early,adaptive;
    double score[2]{},risk[2]{};
    double chosen{90}, supportProb{.5}, dz{}, peak_speed{}, tilt_rad{},
           drift_mm{}, hazard{}, vx600{}, slow{}, pair_p{}, next_risk{},
           fore{}, chosenZ{}, extension{}, used_ms{}, age{};
    harbor::Audit h{};
    explicit Frame(int k) {planAdmit=k==0;plan.millis=2*k;}
};
int main() {
    harbor::Taper t;
    for(double p:{.5,.9,.49,.7,.8}) assert(t.advance(p,true)==1);
    assert(t.advance(.5,true)<1);
    double prev=1;
    for(int i=0;i<30;i++){
        const double now=t.advance(0.,true);
        assert(now>=.8 && now<=prev && prev-now<=.025);
        prev=now;
    }
    assert(prev==.8);
    harbor::Window w;
    for(auto mode:{"hlong","hwatch","hblend","hshort"}){
        for(int k=0;k<120;k++){
            Frame f(k);
            w.step(mode,80+k,true,f);
            if(k<96){
                assert(f.h.hLocal==k && f.h.hLong==1.);
                assert(f.h.hShort==.25 && f.h.hBlend==.4375);
            } else assert(f.h.hLocal==-1);
            assert(!f.h.hReject);
            const bool on=std::string_view(mode)=="hlong" && k>=2;
            assert(f.h.hLatch==on && (f.h.hScale<1.)==on);
            if(on && k>=13)assert(f.h.hScale==.8);
        }
        Frame end(120);
        end.plan.stage=0;
        w.step(mode,200,true,end);
        assert(end.h.hScale==1 && !end.h.hLatch);
    }
    for(int fault=0;fault<5;fault++){
        for(int k=0;k<6;k++){
            Frame f(k);
            if(k==4){
                if(fault==0) f.age=std::numeric_limits<double>::quiet_NaN();
                if(fault==1) f.plan.side=0;
                if(fault==2) f.plan.millis=9;
            }
            w.step("hlong", k+(fault==3 && k==4), !(fault==4 && k==4), f);
            if(k==3) assert(f.h.hLatch && f.h.hScale<1.);
            if(k==4) assert(f.h.hReject==(fault!=4));
            if(k>=4) assert(f.h.hScale==1. && !f.h.hLatch);
        }
    }
    Frame bad(0); bad.chosen=201;
    w.step("hlong",0,true,bad);
    assert(bad.h.hReject && bad.h.hScale==1.);
}
"""
    )
    binary = tmp_path / "check"
    subprocess.run(
        [
            "g++",
            "-std=c++20",
            "-O2",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-I",
            str(Path("tools/harbor_contact").resolve()),
            "-I",
            str(tmp_path),
            str(harness),
            "-o",
            str(binary),
        ],
        check=True,
        timeout=90,
    )
    subprocess.run([str(binary)], check=True, timeout=10)
