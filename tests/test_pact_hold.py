"""Regression and provenance checks for the powered Pact handoff."""

import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import pytest

from tools import pact_hold as h


native = pytest.mark.skipif(
    sys.platform != "linux" or not shutil.which("g++"), reason="Linux C++20 required"
)


def saved():
    return json.loads(h.OUT.read_bytes())


@native
@pytest.mark.skipif(
    os.getenv("PACT_HOLD_REPLAY") != "1",
    reason="Archived models and MuJoCo scenes required",
)
def test_full_replay(tmp_path):
    assert h.report(h.study(tmp_path)) == saved()


def test_matched_prefix_and_controls():
    d = saved()
    assert d["strata_sha256"] == h.PRIOR == h.sha(h.prior.OUT)
    assert (
        d["controller_sha256"]
        == hashlib.sha256(h.local_override().encode()).hexdigest()
    )
    assert all(h.sha(Path(k)) == v for k, v in d["source_sha256"].items())
    assert d["summary"] == h.aggregate(d["episodes"])
    prev = {
        h.prior.prior.key(x): x
        for x in json.loads(h.prior.OUT.read_bytes())["episodes"]
    }
    count = 0
    for row in d["episodes"]:
        ref = prev.pop(h.prior.prior.key(row))
        assert row["development"] == ref["development"]
        for key in h.LOADS:
            assert (key in row) == (key in ref)
            if key not in row:
                continue
            a = row[key]
            assert a["tempo"] == ref[key]["tempo"]
            if key == "up":
                assert all(
                    a["strata"][k] == v
                    for k, v in ref[key]["strata"].items()
                    if k != "audit_sha256"
                )
                assert a["oldcap"]["max_ankle_request_ratio"] <= 0.285002
                count += 2
            else:
                assert a["strata"] == ref[key]["strata"]
            t = a["pact"]
            h.verify_prefix(t, a["strata"])
            h.verify_prefix(t, row["forward"]["pact"], 18000)
            assert t["extension_rad"] == 0 and t["max_ankle_request_ratio"] <= 0.260002
            assert t["max_request_ratio"] <= 0.285002 and t["max_request_nm"] <= 19.0001
            assert t["meter"]["ticks"] * 2 == t["active_ms"] - 15000
            assert t["damping_meter"]["ticks"] * 2 == t["observation_ms"]
            count += 1
        if "down" in row:
            x = row["forward"]["column"]
            count += 1
            h.verify_prefix(x, row["forward"]["pact"])
            assert x["extension_rad"] <= 0.190001
            assert x["observation_ms"] + x["active_ms"] == 24000
    assert not prev and count == 68
    assert count + 1 + len(d["negative"]) == d["protocol"]["new_branches"] == 81


def test_fault_priority_and_no_rearm():
    d = saved()
    control = d["fault_control"]
    assert control["live_to_deadline"] and len(d["negative"]) == 12
    for name, t in d["negative"].items():
        fault, stamp = name.rsplit("_", 1)
        assert t["reason"] == h.tide.NEGATIVE[fault]
        assert t["active_ms"] == int(stamp)
        assert not t["live_to_deadline"] and not t["settled"]
        assert t["damping_meter"]["ticks"] * 2 == 23000 - int(stamp)
        h.verify_prefix(t, control, int(stamp))


def test_signed_impulses_and_drop_times():
    e = np.zeros(11500, dtype=[("fx", float), ("fy", float)])
    e["fx"][6000:6050] = 36
    e["fy"][6000:6050] = -48
    e["fx"][9000:9050] = -45
    e["fy"][9000:9050] = -60
    h.check_load(e, 60, -75)
    with pytest.raises(ValueError):
        h.check_load(np.roll(e, 1), 60, -75)
    with pytest.raises(ValueError):
        h.check_load(e, 60, 75)
    p = np.ones(
        400,
        dtype=[
            (v, float)
            for v in ("h_rel", "pelvis_tilt_deg", "left_support", "right_support")
        ],
    )
    p["h_rel"][170:] = 0.94
    p["pelvis_tilt_deg"][200:] = 20
    p["left_support"][110:] = 0
    p["right_support"][120:] = 0
    r = h.withdrawal(p, 100)
    assert r["first_height_loss_50mm"] == 142 and r["height_loss_mm"]["250"] == 60
    assert r["first_tilt_20deg"] == 202 and r["first_loss_both_feet"] == 42


def test_joint_denominator_and_observed_cases():
    d = saved()
    for key, n in (("forward", 28), ("down", 8), ("up", 8)):
        a = d["summary"][key]["all"]
        for ref in ("strata", "tempo"):
            both = [
                (x[key][ref], x[key]["pact"])
                for x in d["episodes"]
                if key in x
                and x[key][ref]["live_to_deadline"]
                and x[key]["pact"]["live_to_deadline"]
            ]
            m = a["vs_" + ref]
            assert m["joint"]["pairs"] == len(both) <= n
            assert m["joint"]["both_lower"] == sum(
                y["powered"]["work_abs_j"] < x["powered"]["work_abs_j"]
                and y["powered"]["integral_nm2_s"] < x["powered"]["integral_nm2_s"]
                for x, y in both
            )
        assert a["pact"]["ticks"] == sum(
            r[key]["pact"]["meter"]["ticks"] for r in d["episodes"] if key in r
        )
    assert d["summary"]["up"]["all"]["strata"]["over_ratio_ticks"] == 11


def test_qualified_power_and_exit_windows_are_distinct():
    d = saved()
    rows = [r[k]["pact"] for r in d["episodes"] for k in h.LOADS if k in r]
    assert len(rows) == 44
    assert sum(t["meter"]["ticks"] for t in rows) == 132000
    assert all(t["stable_last_s"] and t["meter"]["over_ticks"] == 0 for t in rows)
    assert (
        sum(
            r["forward"]["pact"]["pre_meter"]["over_ratio_ticks"] for r in d["episodes"]
        )
        == 4
    )
    assert all(t["damping_meter"]["over_ratio_ticks"] > 0 for t in rows)
    assert sum(t["damping_meter"]["over_nm_ticks"] > 0 for t in rows) == 31
    assert all(
        t["first_causes"] == ["fail_height"] and 0 < t["loss_after_stop_ms"] <= 1000
        for t in rows
    )
    assert all(
        t["withdrawal"]["first_height_loss_50mm"] < t["withdrawal"]["first_tilt_20deg"]
        for t in rows
    )
    s = d["summary"]
    assert s["reserve"]["oldcap"]["over_ratio_ticks"] == 8
    assert s["reserve"]["vs_oldcap"]["settle_ms"]["delta"]["median"] == 7
    assert s["forward"]["all"]["vs_tempo"]["joint"]["both_lower"] == 26
    assert s["forward"]["remaining"]["vs_tempo"]["joint"]["both_lower"] == 23
    assert s["forward"]["all"]["vs_strata"]["joint"]["both_lower"] == 2
    assert s["exit_probe"]["column"]["censored"] == 0
    assert s["exit_probe"]["column"]["lost_by_1s"] == 1


@native
def test_native_bias_conservation_and_reserve(tmp_path):
    src = tmp_path / "balance.cpp"
    src.write_text("""
#include "pact_hold/balance.hpp"
#include <cassert>
using namespace supermimic;
struct Support {float weight=.5f, confidence=1.f, vx=0.f, vy=0.f;};
int main(){
 setenv("LANDING_ARM","tempo",1);
 setenv("LANDING_SCALE","2",1);
 for(auto mode:{"pact","oldcap"}){
    setenv("STRATA_ARM",mode,1);
    pact::Balance x;
    Support f;
    G1LowState s{};
    G1LowCmd c{};
    G1RealtimeController::Config cfg{};
    cfg.torque_limit.fill(50);
    s.projected_gravity[2]=-1;
    s.q[3]=s.q[9]=.30f;
    c.kp.fill(120);c.kd.fill(8);
    for(int j=0;j<6;++j){c.tau_total[j]=4; c.tau_total[j+6]=-2;}
    for(int i=4900;i<5000;++i)x.collect(s,c,f,i);
    const auto ref=x.q,bias=x.bias;
    auto torque=[&](const G1LowCmd& cmd,int k){return cmd.kp[k]*(cmd.q_des[k]-s.q[k]);};
    for(int t=7400;t<8900;++t){
       f.confidence=(t==7550)?.5f:1.f;
       G1LowCmd out{};
       assert(x.rest(out,s,cfg,t,f));
       assert(x.q==ref && x.bias==bias && x.extension==0);
       if(t<7500)assert(x.progress==0);
       if(t>=7549 && t<7650)assert(x.progress==50);
       if(t==7650)assert(x.progress==51);
       for(int j=0;j<6;++j){
          assert(std::abs(torque(out,j)+torque(out,j+6)-2)<.001f);
          if(x.progress==1000) assert(std::abs(torque(out,j)-1)<.001f);
       }
    }
    x.bias[4]=x.bias[10]=30;
    G1LowCmd sat{};
    assert(x.rest(sat,s,cfg,8900,f));
    float cap=x.arm=="pact"?13.f:14.25f;
    for(int j:{4,10})assert(std::abs(torque(sat,j)-cap)<.0001f);
    assert(cfg.torque_limit[4]==50);
 }
 setenv("STRATA_ARM","unsupported",1);
 pact::Balance reject;
 G1LowState s{};
 G1LowCmd c{};
 G1RealtimeController::Config cfg{};
 assert(!reject.rest(c,s,cfg,7500,Support{}));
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
