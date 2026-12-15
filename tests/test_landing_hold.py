"""Verify handoff state, matched releases, authority and impulse timing."""

import hashlib
import json
from pathlib import Path
import os
import shutil
import subprocess
import sys
import numpy as np
import pytest
from tools import landing_hold as hold


NATIVE = pytest.mark.skipif(
    sys.platform != "linux" or not shutil.which("g++"), reason="Requires Linux C++20"
)


def saved():
    return json.loads(hold.OUT.read_bytes())


@NATIVE
@pytest.mark.skipif(
    os.getenv("LANDING_HOLD_REPLAY") != "1",
    reason="Requires archived Cadence and Relay assets",
)
def test_full_replay(tmp_path):
    assert hold.report(hold.study(tmp_path)) == saved()


def test_frozen_priors_and_independent_pressures():
    doc = saved()
    assert all(hold.sha(Path(p)) == h for p, h in doc["source_sha256"].items())
    assert (
        doc["controller_sha256"]
        == hashlib.sha256(hold.local_override().encode()).hexdigest()
    )
    assert doc["anchor_sha256"] == hold.sha(hold.anchor.OUT) == hold.PRIOR
    priors = json.loads(hold.anchor.OUT.read_bytes())
    rows = {
        (r["cohort"], r["actor"], r["case"]): r["trials"]
        for r in priors["episodes"]
        if r["selected"]
    }
    episodes = doc["episodes"]
    assert (
        doc["protocol"]["branches"] == len(episodes) * 6 + len(doc["negative"]) == 180
    )
    assert len(episodes) == len(rows) == 28
    assert sum(t["development"] for t in episodes) == 2
    assert doc["summary"] == hold.aggregate(episodes)
    for r in episodes:
        old = rows.pop((r["cohort"], r["actor"], r["case"]))
        prefix = old["rise"]["prefix_sha256"]["10000"]
        assert prefix == old["rise_free"]["prefix_sha256"]["10000"]
        assert r["direct"] == dict(
            damp=old["rise"]["withdrawal_to_failure_ms"],
            free=old["rise_free"]["withdrawal_to_failure_ms"],
        )
        for mode in hold.MODES:
            quiet, pulse = (r[k][mode] for k in ("quiet", "pulse"))
            assert quiet["prefix_sha256"]["12000"] == pulse["prefix_sha256"]["12000"]
            assert quiet["response"] is None
            assert pulse["response"]["status"] in {
                "prior_exit",
                "early_exit",
                "complete",
            }
            for sample in (quiet, pulse):
                assert sample["prefix_sha256"]["10000"] == prefix
                assert sample["local_inferences"] == 165 and sample["captured"] == 100
                assert sample["survived"] == (
                    sample["active_ms"] == 15000
                    and (
                        sample["first_failure_ms"] is None
                        or sample["first_failure_ms"] > 15000
                    )
                )
                assert bool(sample["steady"]) == sample["survived"]
                if sample["withdrawal_ms"] is not None:
                    assert sample["survived"] and 0 < sample["withdrawal_ms"] <= 1000
                if sample["complete_transfer"]:
                    assert sample["qualified"] and mode != "anchor"
                    assert sample["knee_kp_after"] == pytest.approx(360 * 0.55)
                    assert sample["knee_kd_after"] == pytest.approx(
                        16 * np.sqrt(0.55), abs=0.001
                    )
                if mode != "anchor":
                    assert sample["max_request_ratio"] <= 0.300002
                if mode != "guard":
                    assert sample["pitch_cap_nm"] == sample["roll_cap_nm"] == 0
    assert not rows


def test_stop_during_fade_and_disturbance():
    data = saved()
    normal = next(
        r["pulse"]["guard"]
        for r in data["episodes"]
        if r["actor"] == "relay_s1"
        and r["development"]
        and r["case"].startswith("flat")
    )
    assert len(data["negative"]) == 12
    for k, r in data["negative"].items():
        phase, fault = k.split("_", 1)
        assert phase in ("10500", "12050")
        assert r["prefix_sha256"][phase] == normal["prefix_sha256"][phase]
        assert int(phase) == r["active_ms"] and r["reason"] == hold.tide.NEGATIVE[fault]
        assert r["complete_transfer"] == (phase == "12050")
        assert not r["survived"] and r["withdrawal_ms"] is None


def test_no_early_or_replayed_impulse():
    a = np.zeros(8000, dtype=[("fx", float), ("fy", float)])
    a["fx"][6000:6050] = 36
    a["fy"][6000:6050] = -48
    hold.validate_pulse(a, 60)
    assert np.hypot(a["fx"].sum(), a["fy"].sum()) * 0.002 == pytest.approx(6)
    with pytest.raises(ValueError):
        hold.validate_pulse(np.roll(a, 1), 60)
    with pytest.raises(ValueError):
        hold.validate_pulse(a, 0)


@NATIVE
def test_native_capture_ramp_and_bounded_ankle(tmp_path):
    src = tmp_path / "seat.cpp"
    src.write_text("""
#include "seat.hpp"
#include <cassert>
struct Proxy {float weight=.5f,confidence=1,vx=0,vy=0;};
using namespace supermimic;
int main(){
    setenv("LANDING_ARM","guard",1);
    setenv("LANDING_SCALE","0.55",1);
    landing::Seat seat;
    G1LowState s{};
    s.projected_gravity[2]=-1;
    G1LowCmd c{};
    c.kp.fill(360); c.kd.fill(16);
    G1RealtimeController::Config cfg{};
    cfg.torque_limit.fill(40);
    Proxy proxy{};
    assert(!seat.apply(c,s,cfg,5000));
    landing::Seat missing;
    for(int i=0;i<5000;++i) {
        seat.collect(s,c,proxy,i);
        Proxy wrong{};
        if(i==4970) wrong.weight=.98f;
        missing.collect(s,c,wrong,i);
    }
    assert(!missing.apply(c,s,cfg,5000));
    assert(seat.captured==100 && seat.qualified);
    for(int t=5000;t<=5600;++t){
        auto cmd=c;
        if(!seat.old(t)) cmd={};
        const float prev=seat.pitch;
        s.projected_gravity[0]=.2;
        assert(seat.apply(cmd,s,cfg,t));
        assert(seat.pitch>=prev && seat.pitch-prev<=.80001f && seat.pitch<=12);
        if(t==5000) assert(cmd.kp[3]==360);
        if(t==5250) assert(std::abs(cmd.kp[3]-279)<1e-4f);
        if(t>=5500) assert(!seat.old(t) && std::abs(cmd.kp[3]-198)<1e-4f);
    }
    s.q.fill(.5f);
    s.dq.fill(4.f);
    cfg.torque_limit[0]=100;
    auto cmd=G1LowCmd{};
    assert(seat.apply(cmd,s,cfg,5601) && seat.clips==29);
    for(int j=0;j<29;++j){
        float torque=cmd.kp[j]*(cmd.q_des[j]-s.q[j])-cmd.kd[j]*s.dq[j];
        assert(std::abs(std::abs(torque)-(j==0?20.f:12.f))<.0001f);
    }
}
""")
    dst = tmp_path / "test"
    subprocess.run(
        [
            "g++",
            "-std=c++20",
            "-O2",
            "-Wall",
            "-Werror",
            "-I",
            hold.HERE,
            "-I",
            "cpp_deploy/include",
            src,
            "-o",
            dst,
        ],
        check=True,
    )
    subprocess.run([dst], check=True)


def test_reversed_direction_scan_preserves_trajectories():
    from tools import landing_recover as reverse

    scan = json.loads(reverse.OUT.read_bytes())
    base = saved()
    assert hold.sha(hold.OUT) == scan["prior_sha256"] == reverse.PRIOR
    assert scan["source_sha256"] == hold.sha(Path("tools/landing_recover.py"))
    assert scan["controller_sha256"] == base["controller_sha256"]
    lookup = {(r["actor"], r["case"], r["cohort"]): r for r in base["episodes"]}
    rows = scan["episodes"]
    assert len(rows) == 8
    assert len({(r["cohort"], r["actor"], r["dynamic"]) for r in rows}) == 8
    assert sum(not r["forward"]["guard"]["survived"] for r in rows) == 1
    for r in rows:
        ref = lookup[r["actor"], r["case"], r["cohort"]]
        assert set(r["reverse"]) == {"60", "90"}
        for arm in reverse.ARMS:
            before = r["forward"][arm]
            assert before == ref["pulse"][arm]
            for variant in r["reverse"].values():
                x = variant[arm]
                assert before["prefix_sha256"]["12000"] == x["prefix_sha256"]["12000"]
                assert before["pre_impulse"] == x["pre_impulse"]
                assert before["fade"] == x["fade"]
    for f in (60, 90):
        samples = [r["reverse"][str(f)] for r in rows]
        result = scan["summary"][f"reverse_{f}"]
        assert result["guard_vs_anchor"] == hold.compare(samples, "anchor")
        for arm in reverse.ARMS:
            assert result["arms"][arm] == hold.stats([r[arm] for r in samples])
