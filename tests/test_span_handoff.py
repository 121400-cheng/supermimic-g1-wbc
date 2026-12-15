"""Span active transfer, physical lineage and fail-closed evidence."""

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest
from tools import span_handoff as span

NATIVE = pytest.mark.skipif(
    sys.platform != "linux" or not shutil.which("g++"), reason="Requires Linux C++20"
)


def report():
    return json.loads(span.OUT.read_bytes())


def test_paired_continuity_and_origin():
    s = report()
    assert span.sha(span.arc.OUT) == span.ARC_SHA == s["arc_sha256"]
    assert all(span.sha(Path(k)) == v for k, v in s["source_sha256"].items())
    assert s["protocol"]["blackout_start_ms"] == span.SETS
    assert s["protocol"]["observation_ms"] == 11000
    assert (
        s["summary_sha256"] == span.parent.SUMMARY
        and s["matrix_sha256"] == span.parent.MATRIX
    )
    old = json.loads(span.arc.OUT.read_bytes())
    refs = {(r["actor"], r["case"]): r for r in old["episodes"]}
    assert s["blind_sha256"] == old["blind_sha256"]
    assert set(s["sets"]) == set(span.SETS)
    for key, group in s["sets"].items():
        assert len(group["episodes"]) == 24
        assert {(r["actor"], r["case"]) for r in group["episodes"]} == set(refs)
        for r in group["episodes"]:
            ref = refs[r["actor"], r["case"]]
            span.check_pair(
                {m: r[m] for m in span.MODES}, ref if key == "historical" else None
            )
            assert (r["hold"]["prefix_sha256"]["0"] == ref["blind5"]["pre_sha256"]) == (
                key == "historical"
            )
        assert group == span.summarize_set(group["episodes"])


def test_transfer_is_active_and_withdrawal_is_observed():
    s = report()
    for group in s["sets"].values():
        for trial in group["episodes"]:
            for name in span.MODES:
                r = trial[name]
                assert r["active_ms"] <= s["protocol"]["deadline_ms"][name]
                assert r["peak_local_ratio"] <= 0.800001 and r["max_age_us"] <= 18000
                assert r["peak_output_ratio_full"] <= 1.000001
                assert (
                    0
                    <= r["hold_saturated"]
                    <= r["active_saturated"]
                    <= r["full_saturated"]
                )
                for stamp, w in r["windows"].items():
                    assert w["survived"] == (
                        r["first_failure_ms"] is None
                        or r["first_failure_ms"] > int(stamp)
                    )
                    assert not w["settled"] or w["survived"]
                if r["handoff_ms"] is not None:
                    assert name == "hold" and r["start_ms"] >= 3000
                    assert r["handoff_ms"] == r["start_ms"] + 300
                    assert r["hold_ms"] == r["active_ms"] - r["handoff_ms"]
                    assert r["local_inferences"] * 20 == r["handoff_ms"]
                    assert r["hold_mean_abs_sum_nm"] > 0
                    assert (
                        r["gate"]["speed"] <= 0.65
                        and r["gate"]["gyro"] <= 0.50
                        and r["gate"]["tilt"] >= 0.966
                    )
                else:
                    assert r["hold_ms"] == 0 and r["hold_mean_abs_sum_nm"] is None
    old = s["sets"]["historical"]["modes"]
    assert old["cut"]["windows"]["3000"]["survived"] == 16
    assert old["cut"]["windows"]["5000"]["survived"] == 0
    assert old["hold"]["transferred_and_alive_10000"] == 16
    assert old["hold"]["windows"]["11000"]["survived"] == 0
    for group_name, transfers in (("historical", 16), ("earlier_noisy", 8)):
        group = s["sets"][group_name]
        measured = group["modes"]["hold"]
        assert measured["transferred_alive"] == transfers
        assert measured["transferred_and_alive_10000"] == transfers
        assert measured["failed_after_deadline"] == transfers
        assert measured["windows"]["11000"]["survived"] == 0
        assert group["hold_vs_10000"]["cut"] == {"gained": transfers, "lost": 0}
        assert group["hold_vs_10000"]["net"] == {"gained": 0, "lost": 0}
        for trial in group["episodes"]:
            if trial["hold"]["handoff_ms"] is not None:
                assert trial["hold"]["local_inferences"] == 165
                assert trial["net"]["local_inferences"] == 500
                assert 10000 < trial["hold"]["first_failure_ms"] <= 11000


def test_faults_interrupt_blend_and_hold():
    s = report()
    old = json.loads(span.arc.OUT.read_bytes())

    def flat(rows, mode):
        return next(
            r[mode]
            for r in rows
            if r["actor"] == "relay_s1" and r["case"].startswith("flat")
        )

    normal = flat(s["sets"]["historical"]["episodes"], "hold")
    neg = s["negative"]
    assert set(neg) == set(span.FAULTS)
    assert (
        neg["deny"]["prefix_sha256"]["5000"]
        == flat(old["episodes"], "damp")["pose_sha256"]
    )
    assert neg["deny"]["active_ms"] == neg["deny"]["local_inferences"] == 0
    for name, row in neg.items():
        if name == "deny":
            continue
        early = name.startswith("blend_")
        t = 3100 if early else 4500
        assert row["active_ms"] == t
        assert row["prefix_sha256"][str(t)] == normal["prefix_sha256"][str(t)]
        assert row["hold_ms"] == (0 if early else 1200)
        assert row["reason"] == {
            "estop": "external_estop",
            "blend_stop": "external_estop",
            "revoke": "revoked",
            "bus_stop": "upstream_estop",
        }.get(name, "sensor")


def test_audit_detects_stale_commands_unlogged_inference_and_rearm():
    rows = []
    for t in range(5500):
        phase = (
            "net"
            if t < 1500
            else "blend"
            if t < 1650
            else "hold"
            if t < 5000
            else "damp"
        )
        rows.append(
            dict(
                phase=phase,
                reason="deadline" if phase == "damp" else "none",
                gate_start=-1 if t < 1500 else 1500,
                gyro=0.2,
                speed=0.1,
                tilt=0.98,
                network_calls=min(t // 10 + 1, 165),
                age_us=t % 10 * 2000 if t < 1650 else 0,
                max_ratio=0.5,
                projected=0,
                abs_nm=2,
            )
        )
    assert span.verify_local(rows, "hold") == (5000, 1500, 1650, "deadline")
    for i, change in (
        (1499, dict(age_us=20000)),
        (1500, dict(gyro=0.6)),
        (1500, dict(speed=0.8)),
        (1500, dict(tilt=0.95)),
        (1649, dict(phase="hold")),
        (1650, dict(network_calls=166)),
        (1650, dict(age_us=2000)),
        (1660, dict(max_ratio=0.81)),
        (5001, dict(phase="hold")),
    ):
        bad = rows.copy()
        bad[i] = dict(bad[i], **change)
        with pytest.raises(ValueError):
            span.verify_local(bad, "hold")


@NATIVE
def test_native_gate_and_effort_blend(tmp_path):
    src = tmp_path / "gate.cpp"
    src.write_text("""
#include "local.hpp"
#include <cassert>
using namespace span_handoff;
int main(){
    G1LowState s{};
    G1LowCmd c{};
    c.kp.fill(50);
    c.kd.fill(2);
    c.q_des.fill(.2f);
    c.tau_total.fill(4);
    Balance b;
    for(int i=0;i<79;++i) b.observe(s,c);
    assert(!b.capture(1500));
    s.projected_gravity[2]=-.95f;
    b.observe(s,c);
    assert(!b.capture(1500));
    s.projected_gravity[2]=-1;
    s.imu_ang_vel[1]=.6f;
    for(int i=0;i<80;++i) b.observe(s,c);
    assert(!b.capture(1500));
    s.imu_ang_vel[1]=0;
    s.dq.fill(.70f);
    for(int i=0;i<80;++i) b.observe(s,c);
    assert(!b.capture(1500));
    s.dq.fill(0);
    for(int i=0;i<80;++i) b.observe(s,c);
    assert(b.capture(1510) && !b.capture(1520));
    assert(!b.holding(1659) && b.holding(1660));
    for(int t:{1510,1585,1660}){
        auto mixed=c;
        b.mix(mixed,s,t);
        float torque=mixed.kp[4]*mixed.q_des[4];
        assert(std::abs(torque-(t==1510?10:t==1585?7:4))<1e-4f);
    }
    G1LowCmd held{};
    s.imu_ang_vel[1]=1;
    b.mix(held,s,1660);
    assert(held.kp[4]*held.q_des[4]>18 && held.kp[4]*held.q_des[4]<20);
}
""")
    exe = tmp_path / "test"
    subprocess.run(
        [
            "g++",
            "-std=c++20",
            "-O2",
            "-Wall",
            "-Werror",
            "-I",
            span.HERE,
            "-I",
            "cpp_deploy/include",
            src,
            "-o",
            exe,
        ],
        check=True,
    )
    subprocess.run([exe], check=True)


@NATIVE
@pytest.mark.skipif(
    os.getenv("SPAN_HANDOFF_REPLAY") != "1",
    reason="Requires archived Relay, Cadence and blind model inputs",
)
def test_full_physical_replay(tmp_path):
    assert span.report(span.study(tmp_path)) == report()
