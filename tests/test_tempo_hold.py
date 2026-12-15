"""Tempo transfer, disturbance registration and fail-closed regression."""

import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import numpy as np
import pytest
from tools import tempo_hold as h

NATIVE = pytest.mark.skipif(
    sys.platform != "linux" or not shutil.which("g++"), reason="Requires Linux C++20"
)


def saved():
    return json.loads(h.OUT.read_bytes())


@NATIVE
@pytest.mark.skipif(
    os.getenv("TEMPO_HOLD_REPLAY") != "1",
    reason="Uses archived models and MuJoCo scenes",
)
def test_full_replay(tmp_path):
    assert h.report(h.study(tmp_path)) == saved()


def test_inputs_matched_arms_and_scores():
    d = saved()
    assert h.sha(h.old.OUT) == h.PRIOR == d["landing_sha256"]
    assert h.sha(h.scan.OUT) == h.SCAN == d["recovery_sha256"]
    assert all(h.sha(Path(k)) == v for k, v in d["source_sha256"].items())
    assert (
        d["controller_sha256"]
        == hashlib.sha256(h.local_override().encode()).hexdigest()
    )
    refs = {h.key(r): r for r in json.loads(h.old.OUT.read_bytes())["episodes"]}
    older = {h.key(r): r for r in json.loads(h.scan.OUT.read_bytes())["episodes"]}
    rows = d["episodes"]
    assert len(rows) == 28 and sum(r["development"] for r in rows) == 1
    summary = h.aggregate(rows)
    summary["stair_sweep"] = h.sweep_stats(d["stair_sweep"])
    assert d["summary"] == summary
    count = 0
    for r in rows:
        ref = refs.pop(h.key(r))
        assert r["quiet"]["guard"] == ref["quiet"]["guard"]
        assert (
            r["forward"]["guard"]["pose_sha256"] == ref["pulse"]["guard"]["pose_sha256"]
        )
        assert (
            r["forward"]["guard"]["csv_sha256"] == ref["pulse"]["guard"]["csv_sha256"]
        )
        count += 2
        if "lateral" in r:
            prior = older.pop(h.key(r))
            assert r["reverse"]["guard"] == prior["reverse"]["90"]["guard"]
            assert r["forward"]["local"]["adaptation"]["peak_shift_nm"] == 0
            assert r["forward"]["silent"]["adaptation"]["peak_hip_nm"] == 0
            count += 6
        for k in ("quiet", "forward", "reverse", "lateral"):
            if k not in r:
                continue
            for mode, t in r[k].items():
                assert (
                    t["prefix_sha256"]["10000"]
                    == ref["quiet"]["guard"]["prefix_sha256"]["10000"]
                )
                if mode in ("guard", "tempo"):
                    assert (
                        t["prefix_sha256"]["12000"]
                        == r["quiet"][mode]["prefix_sha256"]["12000"]
                    )
                if mode != "guard":
                    assert (
                        t["max_request_ratio"] <= 0.285002
                        and t["adaptation"]["peak_command_nm"] <= 19.0001
                    )
                    assert t["over_any_ticks"] >= max(
                        t["over_30pct_ticks"], t["measured_over_20_ticks"]
                    )
                    assert t["local_inferences"] == 165
                    assert t["survived"] == (
                        t["active_ms"] == 15000
                        and (
                            t["first_failure_ms"] is None
                            or t["first_failure_ms"] > 15000
                        )
                    )
    assert not refs and not older
    assert count + len(d["negative"]) == 116
    assert (
        count + len(d["negative"]) + 2 * len(d["stair_sweep"]) + len(d["reserve_probe"])
        == 137
        == d["protocol"]["new_branches"]
    )


def test_stair_challenge_and_diagnostic_kept_separate():
    d = saved()
    stair = next(r for r in d["episodes"] if r["development"])
    assert stair["case"].startswith("h6_") and not stair["forward"]["guard"]["survived"]
    assert stair["reverse"]["guard"]["response"]["settle_ms"] is None
    for k in ("forward", "reverse", "lateral"):
        assert (
            stair[k]["tempo"]["settled"]
            and stair[k]["tempo"]["response"]["settle_ms"] is not None
        )
    for k in ("local", "silent"):
        assert not stair["forward"][k]["survived"]
    assert len(d["stair_sweep"]) == 8
    assert {(r["x_n"], r["y_n"]) for r in d["stair_sweep"]} == (
        {(x, 0) for x in h.STAIR_X} | {(0, y) for y in h.STAIR_Y}
    )
    for x in d["stair_sweep"]:
        for arm in ("guard", "tempo"):
            assert (
                x[arm]["prefix_sha256"]["12000"]
                == stair["quiet"][arm]["prefix_sha256"]["12000"]
            )
    assert len(d["reserve_probe"]) == 5
    for x in d["reserve_probe"]:
        assert (
            x["tight"]["prefix_sha256"]["10000"] == x["tempo"]["prefix_sha256"]["10000"]
        )
        assert x["tight"]["max_request_ratio"] <= 0.270002
        if x["cohort"] == "earlier_noisy":
            assert x["tempo"]["over_any_ticks"] > 0


def test_fault_injections_return_to_damping():
    d = saved()
    ref = next(
        r["forward"]["tempo"]
        for r in d["episodes"]
        if r["case"].startswith("flat")
        and r["actor"] == "relay_s1"
        and r["cohort"] == "historical"
    )
    assert len(d["negative"]) == 12
    for key, t in d["negative"].items():
        ms, code = key.split("_", 1)
        assert int(ms) == t["active_ms"] and t["reason"] == h.tide.NEGATIVE[code]
        assert t["prefix_sha256"][ms] == ref["prefix_sha256"][ms]
        assert not t["survived"] and not t["adaptation"]["low_gain_at_end"]
        assert t["complete_transfer"] == (ms == "12050")


def test_load_axes_and_onset():
    x = np.zeros(8000, dtype=[("fx", float), ("fy", float)])
    x["fy"][6000:6050] = 75
    h.validate_pulse(x, 75)
    for code in (60, -90, 55, 65, -75, 0):
        with pytest.raises(ValueError):
            h.validate_pulse(x, code)
    with pytest.raises(ValueError):
        h.validate_pulse(np.roll(x, 1), 75)


@NATIVE
def test_ramp_recovery_and_symmetric_redistribution(tmp_path):
    path = tmp_path / "catch.cpp"
    path.write_text("""
#include "catch.hpp"
#include <cassert>
using namespace supermimic;
struct Foot{float vx=0,vy=0,weight=.5f,confidence=1;};
int main(){
    setenv("LANDING_ARM","tempo",1);
    setenv("LANDING_SCALE","2",1);
    tempo::Catch ctl;
    G1LowState s{};
    G1LowCmd c{};
    s.projected_gravity[2]=-1;
    G1RealtimeController::Config cfg{};
    cfg.torque_limit.fill(50);
    Foot f{};
    assert(!ctl.adapt(c,s,cfg,5500,f));
    c.kp.fill(360); c.kd.fill(16);
    for(int i=4900;i<5000;i++)ctl.collect(s,c,f,i);
    assert(ctl.captured==100 && ctl.qualified);
    for(int side:{4,10}){
        auto trial=ctl;
        trial.bias[side]=25;
        G1LowCmd cmd{};
        assert(trial.adapt(cmd,s,cfg,5500,f));
        assert(std::abs(trial.shared-7)<1e-5);
        assert(std::abs(cmd.kp[side]*cmd.q_des[side]-14.25f)<1e-4);
        int other=side==4?10:4;
        assert(std::abs(cmd.kp[other]*cmd.q_des[other]-7.f)<1e-4);
    }
    for(int t=5500;t<6000;t++){
        G1LowCmd cmd{};
        f.vy=t<5520?.2f:0.f;
        float before=ctl.boost;
        assert(ctl.adapt(cmd,s,cfg,t,f));
        assert(ctl.boost-before<.05001 && ctl.boost-before>-.00401);
        assert(ctl.peak<=19 && ctl.ratio<.28501);
        if(t==5519 || t==5620)assert(ctl.boost==1);
        if(t>=5900)assert(ctl.boost==0 && std::abs(cmd.kp[3]-198)<1e-4);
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
            h.HERE,
            "-I",
            "cpp_deploy/include",
            path,
            "-o",
            exe,
        ],
        check=True,
    )
    subprocess.run([exe], check=True)
