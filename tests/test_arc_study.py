"""Arc evidence and controller contract tests, also usable without historical raw traces."""

import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from tools import report_arc as rp


def test_nearest_foot_and_end_inclusive():
    wall = np.zeros((170, 2), bool)
    wall[[19, 39, 60, 169], 0] = True
    wall[[49, 53], 1] = True
    events = rp.onsets(wall)
    assert events == [[40, 0, 42], [100, 1, 10], [122, 0, 2], [340, 0, 2]]

    def alarm(t, side=0):
        return rp.match(events, [[t, side, None, 69, 80]], "fixed")

    assert list(alarm(0)) == [0]
    assert list(alarm(40, 1)) == [1]
    assert not alarm(2) and not alarm(40)
    assert list(alarm(42)) == [2]
    assert not alarm(218) and list(alarm(220)) == [3]
    assert list(alarm(300)) == [3] and not alarm(302)


def test_clock_and_unreceived_pulses():
    trials = [
        dict(
            events=[[120, 1, 10], [220, 0, 12]],
            pulse=[],
            fixed=[[0, 1, 8, 96, 80], [100, 0, None, 88, 80]],
            adaptive=[[20, 1, 104, 88, 92], [120, 1, None, 80, 64]],
        )
    ]
    stats = rp.forecasts(trials)
    assert stats["fixed"]["hits"] == 2 and stats["fixed"]["received"] == 1
    assert stats["fixed"]["timely"] == 1 and stats["adaptive"]["timely"] == 0
    assert stats["adaptive"]["precision"] == stats["adaptive"]["recall"] == 0.5
    assert stats["common"] == dict(n=1, fixed=24, adaptive=12)
    assert stats["pulse"]["precision"] is None
    with pytest.raises((ValueError, RuntimeError)):
        rp.match([], [[0, 0, 2, 70, 80], [98, 1, 99, 89, 80]], "fixed")


def test_contract_fails_closed():
    d = {k: np.zeros(3) for k in rp.DIAG}
    for k in ("adaptive", "fixed", "trigger", "leg"):
        d[k][:] = -1
    d["window"][:] = 80
    assert not rp.validate(d, "arc", 0.7, 0).any()
    for k, val in (
        ("bias", 0.001),
        ("ff", 3),
        ("stage", 4),
        ("window", 109),
        ("trigger", 0),
    ):
        bad = {name: x.copy() for name, x in d.items()}
        bad[k][1] = val
        with pytest.raises((ValueError, RuntimeError)):
            rp.validate(bad, "arc", 0.7, 0)


def test_geometry_reference():
    ref = json.loads((rp.ev.REVIEW / "geometry.json").read_bytes())
    assert ref["n"] == 1000
    assert ref["header_sha256"] == rp.sha(Path("tools/arc_rt/swing.hpp"))
    assert max(ref["max_abs_height_m"]) < 1e-7
    assert max(ref["max_abs_jacobian_m_rad"]) < 1e-6


@pytest.mark.skipif(
    sys.platform != "linux" or not shutil.which("g++"), reason="Linux C++20"
)
def test_native_replanning(tmp_path):
    src = tmp_path / "probe.cpp"
    src.write_text(r"""
#include "control_arc.hpp"
#include <cassert>
int main() {
    using namespace arc;
    assert(room(95,1,100)==0 && room(95,-1,100)==1);
    assert(room(-89,-2,100)==.5f && room(-89,2,100)==1);
    for(double d:{.044,.064,.096}) {
        auto start=fifth(0,d),end=fifth(d,d);
        assert(!start.p && !start.v && !start.a && end.p==1 && !end.a && !end.v);
    }
    for(int side:{0,1}) for(float eta:{40,65,90,120}) {
        Swing plan;
        foresight::Signals x{};
        x[41]=-1;x[111]=8;
        for(int j:{0,6}) {
            x[j]=-.35; x[j+3]=.7; x[j+4]=-.35;
        }
        bool rise=false,hold=false,release=false;
        for(int i=0;i<110;i++) {
            auto m=plan.step(x,i==0?side:i==1?1-side:-1,eta,8,true);
            if(i==0)assert(m.stage==1 && m.achievable_mm>.25 && m.rise_ms==std::clamp(eta-20.f,44.f,96.f));
            if(i==1)assert(m.rejected==4 && m.side==side);
            if(i>=99)assert(!m.stage);
            rise|=m.stage==1;hold|=m.stage==2;release|=m.stage==3;
            for(int j=0;j<12;j++) {
                assert(std::abs(m.q[j])<=.04 && std::abs(m.dq[j])<1.71 && std::abs(m.ddq[j])<=120.);
                if(j/6!=side || (j%6!=0 && j%6!=3 && j%6!=4))
                    assert(!m.q[j] && !m.dq[j] && !m.ddq[j]);
            }
        }
        assert(rise && hold && release);
        assert(plan.step(x,side,39,8,true).rejected==1);
        assert(plan.step(x,side,121,8,true).rejected==1);
        assert(plan.step(x,side,90,8,true).stage);
        assert(!plan.step(x,-1,0,8,false).stage);
        assert(!plan.step(x,-1,0,8,true).stage);
        assert(plan.step(x,side,90,8,true).stage);
        x[41]=std::numeric_limits<float>::quiet_NaN();
        assert(!plan.step(x,-1,0,8,true).stage);
        x[41]=-1;
        x[6*(1-side)]=-1; x[6*(1-side)+3]=2; x[6*(1-side)+4]=-1;
        assert(plan.step(x,side,90,8,true).rejected==2);
    }
}
""")
    exe = tmp_path / "probe"
    subprocess.run(
        [
            "g++",
            "-std=c++20",
            "-O2",
            "-Itools/arc_rt",
            "-Itools/foresight_rt",
            "-Itools/cadence_rt",
            "-Itools/pivot_rt",
            "-Icpp_deploy/include",
            src,
            "-o",
            exe,
        ],
        check=True,
    )
    subprocess.run([exe], check=True, cwd=tmp_path)
