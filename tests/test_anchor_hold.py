"""Anchor handoff tests. Set ANCHOR_HOLD_REPLAY=1 to rerun physical branches."""

import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import pytest
from tools import anchor_hold as h

NATIVE = pytest.mark.skipif(
    sys.platform != "linux" or not shutil.which("g++"), reason="Needs Linux C++20"
)


def report():
    return json.loads(h.OUT.read_bytes())


@NATIVE
@pytest.mark.skipif(
    os.getenv("ANCHOR_HOLD_REPLAY") != "1",
    reason="Uses archived Linux models and scenes",
)
def test_full_replay(tmp_path):
    assert h.report(h.study(tmp_path)) == report()


def test_all_histories_and_motion_equivalence():
    d = report()
    assert all(h.sha(Path(k)) == v for k, v in d["source_sha256"].items())
    assert (
        hashlib.sha256(h.local_override().encode()).hexdigest()
        == d["controller_sha256"]
    )
    assert h.sha(h.reach.OUT) == d["reach_sha256"] == h.REACH_SHA
    prior = json.loads(h.reach.OUT.read_bytes())
    refs = {(t["cohort"], t["actor"], t["case"]): t for t in prior["initial"]}
    rows = d["episodes"]
    assert d["summary"] == h.aggregate(rows)
    assert len(rows) == 48 and sum(r["selected"] for r in rows) == 28
    assert sum(r["development"] for r in rows) == 4
    assert sum(not r["prior_tide_handoff"] for r in rows) == 24
    assert (
        sum(len(r["trials"]) for r in rows) + len(d["negative"])
        == d["protocol"]["branches"]
        == 203
    )
    for r in rows:
        ref = refs.pop((r["cohort"], r["actor"], r["case"]))
        assert r["selected"] == ref["coast"]["settled_active_end"]
        trials = r["trials"]
        assert set(trials) == (set(h.MODES) if r["selected"] else {"normal"})
        for mode, t in trials.items():
            assert t["prefix_sha256"]["5000"] == ref["coast"]["prefix_sha256"]["5000"]
            assert (
                0 <= t["peak_ratio"] <= 0.800001 and t["drive_peak_ratio"] <= 1.000001
            )
            assert t["post_zero_ticks"] == (
                1000 if h.MODES[mode][1] == "free" and t["reason"] == "deadline" else 0
            )
            motion = t["motion"]
            assert motion["bilateral_ticks"] <= motion["progress_ticks"] <= 1250
            if motion["finish_ms"] is not None:
                assert motion["start_ms"] >= 5000
                assert motion["finish_ms"] - motion["start_ms"] >= 2500
            if t["survived"]:
                assert t["active_ms"] == 10000
                end = t["endpoint"]
                assert end["powered"]["work_abs_j"] == pytest.approx(
                    end["transfer"]["work_abs_j"] + end["steady"]["work_abs_j"],
                    abs=2e-6,
                )
                assert not t["observed_at_12s"] or t["first_failure_ms"] is None
                if t["post_zero_ticks"]:
                    assert (
                        end["first_200ms"]["work_abs_j"]
                        == end["first_200ms"]["mean_nm2"]
                        == 0
                    )
        if r["selected"]:
            for a, b in (
                ("normal", "free"),
                ("rise", "rise_free"),
                ("fold", "fold_free"),
            ):
                assert trials[a]["audit_sha256"] == trials[b]["audit_sha256"]
                assert (
                    trials[a]["prefix_sha256"]["10000"]
                    == trials[b]["prefix_sha256"]["10000"]
                )
                if trials[a]["survived"]:
                    assert (
                        trials[a]["endpoint"]["powered"]
                        == trials[b]["endpoint"]["powered"]
                    )
    assert not refs


def test_explicit_stop_preempts_all_transfers():
    data = report()
    assert len(data["negative"]) == 15
    flat = next(
        r["trials"]["rise"]
        for r in data["episodes"]
        if r["cohort"] == "historical"
        and r["actor"] == "relay_s1"
        and r["case"].startswith("flat")
    )
    for key, t in data["negative"].items():
        header, fault = key.split("_", 1)
        when = (
            0
            if fault == "deny"
            else 3100
            if fault.startswith("blend")
            else int(header[5:])
        )
        assert t["reason"] == h.tide.NEGATIVE[fault] and t["active_ms"] == when
        assert not t["survived"] and not t["post_zero_ticks"]
        if when:
            assert t["prefix_sha256"][str(when)] == flat["prefix_sha256"][str(when)]
        else:
            assert t["local_inferences"] == 0
        if when == 6250:
            assert 0 < t["motion"]["progress_ticks"] < 1250
        if when == 9250:
            assert t["motion"]["progress_ticks"] == 1250


def test_actuator_measures_distinguish_motion_and_holding():
    x = np.zeros(
        500,
        dtype=[
            (k, float) for k in ("positive", "negative", "nm2", "knee_nm2", "peak_nm")
        ],
    )
    x["nm2"] = 9
    x["peak_nm"] = 3
    assert h.power(x)["work_abs_j"] == 0 and h.power(x)["integral_nm2_s"] == 9
    x["positive"][:250] = 4
    x["negative"][250:] = 4
    v = h.power(x)
    assert v["work_abs_j"] == 4 and v["positive_j"] == v["negative_abs_j"] == 2
    assert h.first_ms(np.zeros(7, bool)) is None
    assert h.first_ms(np.array([0, 1, 0], bool)) == 4


@NATIVE
def test_native_gate_pause_and_trajectory(tmp_path):
    source = tmp_path / "park.cpp"
    source.write_text("""
#include "park.hpp"
#include <cassert>
int main(){
    using namespace supermimic;
    anchor::Park p;
    G1LowState s{};
    s.q[3]=s.q[9]=1.f;
    s.q[4]=s.q[10]=-.65f;
    s.projected_gravity[2]=-1;
    struct Support {float weight=.5f,confidence=1.f,vx=0,vy=0;} f;
    G1LowCmd cmd{};
    for(int k=0;k<2500;k++) p.apply(cmd,s,f,k,.62f);
    assert(p.first<0 && p.progress==0);
    f.weight=.99f;
    p.apply(cmd,s,f,2500,.62f);
    assert(p.first<0 && p.progress==0);
    f.weight=.5f;
    for(int k=2501;k<2550;k++) p.apply(cmd,s,f,k,.62f);
    assert(p.progress==0);
    p.apply(cmd,s,f,2550,.62f);
    assert(p.first==2550 && p.progress==1);
    f.vx=.3f;
    p.apply(cmd,s,f,2551,.62f);
    assert(p.progress==1);
    f.vx=0;
    anchor::Park q;
    for(int t=2552;t<4300;t++){
        cmd={};
        q.apply(cmd,s,f,t,-.40f);
        assert(q.shift<=0 && q.shift>-.35f);
        cmd={};
        p.apply(cmd,s,f,t,.62f);
        assert(std::abs(cmd.q_des[0]+cmd.q_des[3]+cmd.q_des[4])<1e-6);
        assert(std::abs(cmd.q_des[3]-cmd.q_des[9])<1e-6);
    }
    assert(q.progress==1250 && p.progress==1250);
    assert(std::abs(p.shift-.62f)<1e-6);
}
""")
    exe = tmp_path / "test"
    subprocess.run(
        [
            "g++",
            "-std=c++20",
            "-Wall",
            "-Werror",
            "-I",
            h.HERE,
            "-I",
            "cpp_deploy/include",
            source,
            "-o",
            exe,
        ],
        check=True,
    )
    subprocess.run([exe], check=True)


def test_elapsed_time_does_not_override_pause_or_enable():
    sensor = np.zeros(
        3752,
        dtype=[
            ("progress", float),
            ("ready", float),
            ("phase", "S8"),
            ("first", float),
            ("shift", float),
        ],
    )
    ground = np.ones(len(sensor), dtype=[("left_support", int), ("right_support", int)])
    sensor["phase"] = b"hold"
    sensor["first"][:2500] = -1
    sensor["first"][2500:] = 2500
    sensor["ready"][2500:] = 50
    sensor["ready"][3137] = 0
    sensor["progress"] = np.minimum(1250, np.cumsum(sensor["ready"] == 50))
    u = sensor["progress"] / 1250
    sensor["shift"] = 0.62 * u**3 * (10 + u * (-15 + 6 * u))
    result = h.movement(sensor, ground, 0.62, 3752)
    assert result["finish_ms"] == 7502
    assert result["bilateral_ticks"] == result["progress_ticks"] == 1250
    ground["left_support"][3122] = 0
    result = h.movement(sensor, ground, 0.62, 3752)
    assert result["bilateral_ticks"] == 1249
    with pytest.raises(ValueError, match="Unqualified"):
        h.movement(sensor, ground, 0.62, 3750)
    sensor["ready"][3122] = 0
    with pytest.raises(ValueError, match="Unqualified"):
        h.movement(sensor, ground, 0.62, 3752)


def test_free_label_never_overrides_early_estop():
    n = 6000
    active = 3125
    a = np.zeros(
        n,
        dtype=[
            ("phase", "S8"),
            ("reason", "S32"),
            ("network_calls", int),
            ("abs_nm", float),
            ("age_us", int),
            ("max_ratio", float),
        ],
    )
    p = np.zeros(n, dtype=[("packet_seq", int), ("stop", int)])
    e = np.zeros(
        n,
        dtype=[("free", int), ("positive", float), ("negative", float), ("nm2", float)],
    )
    a["reason"][:active] = b"none"
    a["reason"][active:] = b"external_estop"
    a["phase"][active:] = b"damp"
    p["stop"][active:] = 1
    assert h.check_trace(a, p, e, 0.62, "free", "estop", 6250) == (
        active,
        "external_estop",
    )
    e["free"][5000:] = 1
    with pytest.raises(ValueError, match="release mismatch"):
        h.check_trace(a, p, e, 0.62, "free", "estop", 6250)
