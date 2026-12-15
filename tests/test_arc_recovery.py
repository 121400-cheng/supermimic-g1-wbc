"""Check local-only stabilization evidence and injected failures."""

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

from tools import arc_recovery as arc

NATIVE = pytest.mark.skipif(
    sys.platform != "linux" or not shutil.which("g++"), reason="Requires Linux C++20"
)


def report():
    return json.loads(arc.OUT.read_bytes())


def test_baseline_and_coverage():
    s = report()
    assert all(arc.sha(Path(k)) == v for k, v in s["source_sha256"].items())
    assert arc.sha(arc.parent.OUT) == s["watch_sha256"]
    old = json.loads(arc.parent.OUT.read_bytes())
    references = {
        (r["actor"], r["case"]): r["drive"] for r in old["physical"]["episodes"]
    }
    assert len(s["episodes"]) == len(references) == 24
    for r in s["episodes"]:
        ref = references.pop((r["actor"], r["case"]))
        assert r["damp"]["first_800_sha256"] == ref["pose_sha256"]
        assert (
            len({r[m]["first_1700_sha256"] for m in ("blind", "blind3", "blind5")}) == 1
        )
        assert r["blind3"]["first_3000_sha256"] == r["blind5"]["first_3000_sha256"]
        assert all(r[a]["pre_sha256"] == ref["shared_prefix_sha256"] for a in arc.MODES)
        assert r["damp"]["windows"]["800"]["saturated"] == ref["saturated_joint_ticks"]
    assert s["modes"]["damp"]["windows"]["800"]["failed"] == 21


def test_no_hold_renewal_and_time_windows():
    s = report()
    for arm in arc.MODES:
        rows = [r[arm] for r in s["episodes"]]
        assert arc.summarize(rows) == s["modes"][arm]
        for r in rows:
            assert 0 <= r["active_ms"] <= s["protocol"]["local_deadline_ms"][arm]
            assert 0 <= r["age_us"] <= 18000
            assert 0 <= r["peak_local_ratio"] <= 0.800001
            assert r["peak_output_ratio_full"] <= 1.000001
            assert r["reason"] != "none"
            prior = 0
            for t in arc.WINDOWS:
                w = r["windows"][str(t)]
                assert w["survived"] == (
                    r["first_failure_ms"] is None or t < r["first_failure_ms"]
                )
                assert not w["settled"] or w["survived"]
                assert w["saturated"] >= prior
                prior = w["saturated"]


def test_revoke_stale_sensor_and_emergency_latch():
    s = report()
    flat = next(
        x
        for x in s["episodes"]
        if x["actor"] == "relay_s1" and x["case"].startswith("flat")
    )
    assert set(s["negative"]) == set(arc.FAULTS)
    assert s["negative"]["deny"]["pose_sha256"] == flat["damp"]["pose_sha256"]
    for fault, reason in (
        ("nan", "sensor"),
        ("imu", "sensor"),
        ("bus_stop", "upstream_estop"),
        ("stale", "sensor"),
        ("estop", "external_estop"),
        ("revoke", "revoked"),
    ):
        row = s["negative"][fault]
        assert row["reason"] == reason and row["active_ms"] == 100
        assert row["first_100_sha256"] == flat["blind"]["first_100_sha256"]


@NATIVE
def test_project_and_freshness(tmp_path):
    src = tmp_path / "test.cpp"
    src.write_text("""
#include "local.hpp"
#include <cassert>
int main(){
    using namespace arc_recovery;
    G1LowState s{};
    Config cfg{};
    cfg.torque_limit.fill(20.f);
    G1LowCmd c{};
    c.kp.fill(100.f);
    c.kd.fill(2.f);
    c.q_des[0]=-2.f;
    c.q_des[1]=.01f;
    s.timestamp_us=2000;
    assert(valid(s,2000) && !valid(s,2001) && !valid(s,1999));
    assert(project(c,s,cfg)==1);
    assert(std::abs(c.tau_total[0]+16.f)<1e-5 && c.kp[1]==100.f);
    s.dq[1]=NAN;
    assert(!valid(s,2000) && project(c,s,cfg)<0);
    s.dq[1]=0;
    s.projected_gravity[2]=0;
    assert(!valid(s,2000));
    auto stop=damping(4.f);
    assert(stop.estop_active && stop.kp[0]==0 && stop.kd[0]==4);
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
            arc.HERE,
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
    os.getenv("ARC_RECOVERY_REPLAY") != "1",
    reason="Requires historical Cadence inputs and blind ONNX",
)
def test_all_muJoCo_branches(tmp_path):
    actual = arc.study(tmp_path)
    s = report()
    for k, v in actual.items():
        assert s[k] == v


def test_expiry_cannot_reenable_or_hide_aged_local_commands():
    n = arc.WINDOWS[-1] // 2
    rows = [
        dict(
            survived=1,
            pelvis_tilt_deg=1,
            h_rel=0.74,
            vx_heading=0,
            left_support=1,
            right_support=0,
            torso_tilt_deg=2,
            saturated=0,
            peak_ratio=0.2,
            left_wall=0,
            right_wall=0,
        )
        for _ in range(n + arc.TRIP)
    ]
    local = [
        dict(
            local=int(i < 850),
            age_us=18000,
            max_ratio=0.8,
            projected=0,
            reason="local_deadline",
        )
        for i in range(n)
    ]
    good = arc.measure(rows, local, "blind")
    assert good["active_ms"] == 1700 and good["windows"]["5000"]["settled"]
    for index, changes in (
        (849, dict(age_us=20000)),
        (850, dict(local=1)),
        (851, dict(local=1)),
        (1, dict(max_ratio=0.81)),
    ):
        bad = local.copy()
        bad[index] = dict(bad[index], **changes)
        with pytest.raises(ValueError):
            arc.measure(rows, bad, "blind")
    rows[arc.TRIP + 399]["survived"] = 0
    failed = arc.measure(rows, local, "blind")
    assert failed["windows"]["400"]["settled"]
    assert not failed["windows"]["800"]["survived"]
    assert not failed["windows"]["5000"]["settled"]


def test_withdrawal_observation_windows():
    s = report()
    assert s["protocol"]["observation_ms"] == 5000
    for r in s["episodes"]:
        for k in ("400", "800", "1200", "1600"):
            assert (
                r["blind"]["windows"][k]
                == r["blind3"]["windows"][k]
                == r["blind5"]["windows"][k]
            )
        for k in ("2000", "2500", "3000"):
            assert r["blind3"]["windows"][k] == r["blind5"]["windows"][k]
        assert (r["blind5"]["active_ms"] == 5000) == (
            r["blind5"]["reason"] == "observation_end"
        )
