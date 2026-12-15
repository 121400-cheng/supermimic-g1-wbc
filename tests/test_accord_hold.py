"""Frozen preauthorization, load diagnostics and fault invariants."""

import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import pytest

from tools import accord_hold as h

native = pytest.mark.skipif(
    sys.platform != "linux" or not shutil.which("g++"), reason="Linux C++20 required"
)


def saved():
    return json.loads(h.OUT.read_bytes())


@native
@pytest.mark.skipif(
    os.getenv("ACCORD_HOLD_REPLAY") != "1",
    reason="Requires archived scenes and ONNX policies",
)
def test_full_replay(tmp_path):
    assert h.report(h.study(tmp_path)) == saved()


def test_frozen_reference_and_denominators():
    d = saved()
    assert d["pact_sha256"] == h.PRIOR == h.sha(h.previous.OUT)
    assert all(h.sha(Path(k)) == v for k, v in d["source_sha256"].items())
    assert (
        d["controller_sha256"]
        == hashlib.sha256(h.local_override().encode()).hexdigest()
    )
    assert h.aggregate(d["episodes"]) == d["summary"]
    prev = {
        h.base.prior.key(x): x
        for x in json.loads(h.previous.OUT.read_bytes())["episodes"]
        if "up" in x
    }
    n = 0
    for r in d["episodes"]:
        old = prev.pop(h.base.prior.key(r))
        ref = r["damp"]
        assert ref == old["forward"]["pact"]
        assert ("stop_replay" in r) == r["development"]
        if "stop_replay" in r:
            n += 1
            stop = r["stop_replay"]
            assert stop["pose_sha256"] == ref["pose_sha256"]
            assert stop["csv_sha256"] == ref["csv_sha256"]
            assert stop["active_ms"] == 21000 and stop["meter"] is None
        for k in h.LOADS:
            for m in h.MODES:
                n += 1
                t = r[k][m]
                h.prefix(t, ref)
                h.prefix(t, r["quiet"][m], 23000)
                assert t["prefix_meter"] == ref["meter"]
                assert t["meter"]["ticks"] * 2 == t["active_ms"] - 21000
                assert t["active_ms"] + t["observation_ms"] == 27000
                assert (
                    t["max_request_ratio"] <= 0.285002
                    and t["max_ankle_ratio"] <= 0.260002
                )
                assert t["post_meter"]["ticks"] * 2 == t["observation_ms"]
                assert (
                    t["support"]["qualified"]
                    == t["support"]["qualified_both"]
                    + t["support"]["qualified_not_both"]
                )
                if m == "pact":
                    assert t["first_shift_ms"] is None and t["x_nm"] == t["y_nm"] == 0
                else:
                    assert abs(t["x_nm"]) <= 0.850001 and abs(t["y_nm"]) <= 0.250001
    assert not prev and n + len(d["negative"]) == d["protocol"]["new_branches"] == 46
    for k in h.LOADS:
        z = d["summary"][k]
        assert z["all"]["accord"]["n"] == 8 and z["remaining"]["accord"]["n"] == 6
        for ref in ("work_j", "effort_nm2_s", "loss_ms"):
            assert z["all"]["paired"][ref]["n"] <= 8


def test_fault_latch_and_equivalent_input():
    d = saved()
    ctrl = next(
        r["pulse"]["accord"] for r in d["episodes"] if r["case"].startswith("h6_")
    )
    assert len(d["negative"]) == 12
    for name, t in d["negative"].items():
        fault, stamp = name.rsplit("_", 1)
        assert t["reason"] == h.tide.NEGATIVE[fault] and t["active_ms"] == int(stamp)
        assert not t["live"] and not t["settled"] and not t["powered"]
        assert t["post_meter"]["ticks"] * 2 + int(stamp) == 27000
        h.prefix(t, ctrl, int(stamp))


def test_pulse_clock_and_support_window():
    e = np.zeros(13500, dtype=[("fx", float), ("fy", float)])
    e["fx"][6000:6050] = 36
    e["fy"][6000:6050] = -48
    e["fx"][11500:11550] = 45
    e["fy"][11500:11550] = 60
    h.check_load(e, 75)
    with pytest.raises(ValueError):
        h.check_load(np.roll(e, 1), 75)
    with pytest.raises(ValueError):
        h.check_load(e, 0)
    a = np.zeros(7, dtype=[("sure", float), ("ramp", float)])
    p = np.zeros(7, dtype=[("left_support_fz", float), ("right_support_fz", float)])
    a["sure"][1:5] = 100
    a["ramp"][2:4] = [1, 2]
    a["ramp"][4:] = 2
    p["left_support_fz"][:] = 40
    p["right_support_fz"][2:] = 40
    p["right_support_fz"][3] = 39.99
    assert h.support(a, p, 1, 6) == dict(
        ticks=5,
        both=3,
        qualified=4,
        qualified_both=2,
        qualified_not_both=2,
        motion_ticks=2,
        motion_not_both=1,
    )


@native
def test_shift_prefers_confirmed_stance_and_uses_past_request(tmp_path):
    src = tmp_path / "test.cpp"
    src.write_text("""
#include "accord_hold/shift.hpp"
#include <cassert>
using namespace supermimic;
struct Support {float weight=.5f,confidence=1.f,vx=0.f,vy=0.f;};
int main(){
 setenv("LANDING_ARM","tempo",1);
 setenv("LANDING_SCALE","2",1);
 setenv("STRATA_ARM","pact",1);
 setenv("ACCORD_ARM","accord",1);
 accord::Shift x;
 Support f;
 G1LowState s{};
 G1LowCmd c{};
 G1RealtimeController::Config cfg{};
 cfg.torque_limit.fill(50);
 s.projected_gravity[2]=-1;
 c.kp.fill(120);c.kd.fill(8);
 c.tau_total[4]=c.tau_total[10]=4;
 c.tau_total[5]=c.tau_total[11]=-7;
 for(int t=4900;t<5000;++t)x.collect(s,c,f,t);
 const auto bias=x.bias;
 const float expected=.2f*4.f*(1.f-std::pow(.97f,100));
 for(int t=10400;t<=11200;++t){
   f.weight=t==10525?.25f:.5f;
   G1LowCmd out{};
   assert(x.rest(out,s,cfg,t,f));
   assert(x.bias==bias);
   if(t<10500)assert(x.ramp==0);
   if(t==10500)assert(std::abs(x.target_x-expected)<1e-5f && x.target_y==-.25f);
   if(t>=10524 && t<10625)assert(x.ramp==25);
   if(t==10625)assert(x.ramp==26);
 }
 assert(x.ramp==500 && std::abs(x.x-expected)<1e-5f && x.y==-.25f);
}
""")
    exe = tmp_path / "native"
    subprocess.run(
        [
            "g++",
            "-std=c++20",
            "-O2",
            "-Wall",
            "-Werror",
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


def test_transient_proxy_does_not_look_ahead():
    import runpy

    classify = runpy.run_path(str(h.HERE / "bearing.py"))["classify"]
    w = np.full(210, 0.5)
    conf = np.ones(210)
    left = np.full(210, 40.0)
    right = np.full(210, 40.0)
    right[98:101] = 39.0
    w[104] = 0.25
    x = classify(w, conf, left, right)
    assert x["raw"] == dict(tp=206, tn=0, fp=3, fn=1)
    assert x["persistent"] == dict(tp=9, tn=1, fp=2, fn=198)


def test_reported_support_and_post_damping_boundaries():
    d = saved()
    for k in h.LOADS:
        x = d["summary"][k]["all"]
        assert x["accord"]["ticks"] == 16000
        assert x["accord"]["support"]["both"] == 16000
        assert x["accord"]["support"]["motion_ticks"] == 4000
        assert x["accord"]["over_ticks"] == 0
        assert x["accord"]["first_height"] == 8
        assert x["accord"]["post_over_trials"] == 8
        assert x["paired"]["effort_nm2_s"]["lower"] == 8
    assert d["summary"]["quiet"]["all"]["paired"]["work_j"]["higher"] == 8
    assert d["summary"]["pulse"]["all"]["paired"]["both_lower"] == 5
