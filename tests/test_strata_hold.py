"""Strata support, load measurements and unconditional damping regressions."""

import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import pytest
from tools import strata_hold as h

native = pytest.mark.skipif(
    sys.platform != "linux" or not shutil.which("g++"), reason="Linux C++20 required"
)


def saved():
    return json.loads(h.OUT.read_bytes())


@native
@pytest.mark.skipif(
    os.getenv("STRATA_HOLD_REPLAY") != "1",
    reason="Requires archived models and MuJoCo scenes",
)
def test_full_replay(tmp_path):
    assert h.report(h.study(tmp_path)) == saved()


def test_sources_conditions_and_prefixes():
    d = saved()
    assert d["tempo_sha256"] == h.PRIOR == h.sha(h.prior.OUT)
    assert (
        d["controller_sha256"]
        == hashlib.sha256(h.local_override().encode()).hexdigest()
    )
    assert all(h.sha(Path(k)) == v for k, v in d["source_sha256"].items())
    assert h.aggregate(d["episodes"]) == d["summary"]
    orig = {h.prior.key(t): t for t in json.loads(h.prior.OUT.read_bytes())["episodes"]}
    count = 0
    for row in d["episodes"]:
        ref = orig.pop(h.prior.key(row))
        assert (h.prior.key(row) in h.DEV) == row["development"]
        assert ("damp" in row) == ("lateral" in ref)
        base = ref["forward"]["tempo"]
        if "damp" in row:
            count += 1
            assert row["damp"]["pose_sha256"] == base["pose_sha256"]
            assert row["damp"]["csv_sha256"] == base["csv_sha256"]
            assert row["damp"]["meter"] is None
        for load in h.LOADS:
            if load not in row:
                continue
            for mode in h.ARMS:
                count += 1
                t = row[load][mode]
                h.verify_prefix(t, base)
                assert (
                    t["prefix_sha256"]["18000"]
                    == row["forward"][mode]["prefix_sha256"]["18000"]
                )
                assert t["active_ms"] == 21000 and t["observation_ms"] == 2000
                assert (
                    t["max_request_ratio"] <= 0.285002
                    and t["max_request_nm"] <= 19.0001
                )
                assert (
                    t["meter"]["ticks"] == 3000 and t["damping_meter"]["ticks"] == 1000
                )
                assert t["progress"] == (1000 if mode == "strata" else 0)
                assert t["first_failure_ms"] == 21000 + t["loss_after_stop_ms"]
                assert t["settled"] and not t["stop_censored"]
    assert (
        not orig
        and count + len(d["negative"]) + 1 == d["protocol"]["new_branches"] == 109
    )


def test_negative_controls():
    d = saved()
    ref = d["fault_control"]
    assert ref["settled"] and len(d["negative"]) == 12
    for key, t in d["negative"].items():
        code, stamp = key.rsplit("_", 1)
        assert t["reason"] == h.tide.NEGATIVE[code] and t["active_ms"] == int(stamp)
        assert t["prefix_sha256"][stamp] == ref["prefix_sha256"][stamp]
        assert not t["live_to_deadline"]
        assert (t["progress"] == 1000) == (stamp == "18050")
        assert t["damping_meter"]["ticks"] * 2 == 23000 - int(stamp)


def test_actuator_indices_and_simultaneous_thresholds():
    x = np.zeros(
        7, dtype=[(k, float) for k in ("peak_j", "peak_nm", "ratio_j", "shaft_ratio")]
    )
    x["peak_nm"][2:4] = [24, 21]
    x["peak_j"][2:4] = [2, 4]
    x["shaft_ratio"][3:5] = [0.34, 0.35]
    x["ratio_j"][3:5] = [9, 10]
    m = h.load_meter(x, 1, 6)
    assert m["over_ticks"] == 3 and m["over_ratio_ticks"] == m["over_nm_ticks"] == 2
    assert (m["peak_joint"], m["peak_ms"], m["ratio_joint"], m["ratio_ms"]) == (
        2,
        6,
        10,
        10,
    )
    assert h.load_meter(x, 1, 1) is None


def test_power_tradeoff_and_exceedance_reported():
    d = saved()["summary"]
    q = d["forward"]["all"]["paired"]
    assert q["steady_nm2"]["n"] == 28 and q["steady_nm2"]["lower"] == 26
    assert q["steady_nm2"]["delta"]["median"] < 0 < q["work_j"]["delta"]["median"]
    assert d["forward"]["remaining"]["paired"]["steady_nm2"]["n"] == 24
    for key in ("down", "up"):
        assert d[key]["all"]["strata"]["recovered"] == 8
    assert d["up"]["all"]["strata"]["over_ratio_ticks"] == 11


@native
def test_gate_pause_continuity_and_caps(tmp_path):
    src = tmp_path / "test.cpp"
    src.write_text("""
#include "strata_hold/rest.hpp"
#include <cassert>
using namespace supermimic;
struct Support {float weight=.5f, confidence=1.f, vx=0.f, vy=0.f;};
int main(){
 setenv("STRATA_ARM","strata",1);
 setenv("LANDING_ARM","tempo",1);
 setenv("LANDING_SCALE","2",1);
 strata::Rest x;
 Support f;
 G1LowState s{};
 G1LowCmd c{};
 G1RealtimeController::Config cfg{};
 cfg.torque_limit.fill(50);
 s.projected_gravity[2]=-1;
 s.q[3]=s.q[9]=.20f;
 c.kp.fill(120);c.kd.fill(8);
 c.tau_total[1]=4;c.tau_total[7]=-2;
 for(int i=4900;i<5000;++i)x.collect(s,c,f,i);
 const auto reference=x.q, bias=x.bias;
 for(int t=7400;t<8800;++t){
    f.confidence=(t==7550)?.5f:1.f;
    G1LowCmd out{};
    assert(x.rest(out,s,cfg,t,f));
    assert(x.q==reference && x.bias==bias);
    assert(x.ratio<=.28501f);
    if(t<7500) assert(x.progress==0);
    if(t>=7549 && t<7650)assert(x.progress==50);
    if(t==7650)assert(x.progress==51);
    if(t==8799){
      assert(x.progress==1000 && std::abs(x.extension-.06f)<1e-5f);
      assert(std::abs(out.kp[1]*out.q_des[1]-1.6f)<1e-4f);
      assert(std::abs(out.kp[7]*out.q_des[7]-.4f)<1e-4f);
    }
 }
}
""")
    exe = tmp_path / "test"
    subprocess.run(
        [
            "g++",
            "-std=c++20",
            "-Wall",
            "-Werror",
            "-O2",
            "-I",
            "tools",
            "-I",
            "cpp_deploy/include",
            src,
            "-o",
            exe,
        ],
        check=True,
    )
    subprocess.run([exe], check=True)
