"""Counterfactual early stabilization and independent support challenge checks."""

import json
from pathlib import Path
import os
import shutil
import subprocess
import sys

import numpy as np
import pytest
from tools import reach_hold as reach

NATIVE = pytest.mark.skipif(
    sys.platform != "linux" or not shutil.which("g++"), reason="Requires Linux C++20"
)


def report():
    return json.loads(reach.OUT.read_bytes())


@NATIVE
@pytest.mark.skipif(
    os.getenv("REACH_HOLD_REPLAY") != "1",
    reason="Requires archived Cadence, Relay models and geometry",
)
def test_full_replay(tmp_path):
    actual = reach.report(reach.study(tmp_path))
    assert actual == report()


def test_source_pairing_and_all_previous_failures():
    data = report()
    old = json.loads(reach.span.OUT.read_bytes())
    refs = {
        (name, r["actor"], r["case"]): r["hold"]
        for name, g in old["sets"].items()
        for r in g["episodes"]
    }
    controls = json.loads(reach.tide.OUT.read_bytes())
    successful = {
        (r["cohort"], r["actor"], r["case"]): r["trials"]["0"]["tide"]
        for r in controls["episodes"]
    }
    assert reach.sha(reach.tide.OUT) == data["tide_sha256"] == reach.TIDE_SHA
    assert reach.sha(reach.span.OUT) == data["span_sha256"] == reach.tide.SPAN_SHA
    assert all(reach.sha(Path(k)) == v for k, v in data["source_sha256"].items())
    assert len(data["initial"]) == 48 and len(data["challenge"]) == 24
    assert (
        data["protocol"]["trial_count"]
        == 2 * 48 + 3 * 24 + len(data["negative"])
        == 183
    )
    assert sum(r["development"] for r in data["initial"]) == 12
    assert sum(r["brace_dev"] for r in data["challenge"]) == 3
    assert data["summary"] == reach.aggregate(data["initial"], data["challenge"])
    assert data["protocol"]["response_arms"] == ["tide", "brace"]
    assert {"tide", "brace"} <= data["summary"]["impulses"]["peak_mm"].keys()
    quiet = {}
    for row in data["initial"]:
        k = row["cohort"], row["actor"], row["case"]
        prior = refs.pop(k)
        assert (
            row["previous_handoff"]
            == (prior["handoff_ms"] is not None)
            == (k in successful)
        )
        assert (
            row["coast"]["prefix_sha256"]["0"]
            == row["tide"]["prefix_sha256"]["0"]
            == prior["prefix_sha256"]["0"]
        )
        assert (
            row["tide"]["prefix_sha256"]["5000"]
            == successful.get(k, prior)["prefix_sha256"]["5000"]
        )
        if k in successful:
            quiet[k] = row
    for row in data["challenge"]:
        k = row["cohort"], row["actor"], row["case"]
        ref = successful.pop(k)
        for name, baseline in (("tide", "tide"), ("brace", "quiet")):
            assert row[name]["prefix_sha256"]["3300"] == ref["prefix_sha256"]["3300"]
            assert (
                row[name]["prefix_sha256"]["4820"]
                == quiet[k][baseline]["prefix_sha256"]["4820"]
            )
            assert row[name]["local_inferences"] == 165
            assert row[name]["max_extra_nm"] <= (5 if name == "brace" else 0)
        assert row["tide"]["load_sha256"] == row["brace"]["load_sha256"]
    assert not refs and not successful


def test_injection_timing_and_damping():
    data = report()
    assert len(data["negative"]) == 15
    for key, t in data["negative"].items():
        arm, fault = key.split("_", 1)
        stamp = (
            0
            if fault == "deny"
            else 100
            if arm == "coast"
            else 3100
            if fault.startswith("blend_")
            else 4870
        )
        assert t["active_ms"] == stamp
        assert t["reason"] == reach.tide.NEGATIVE[fault]
        normal = next(
            r[arm]
            for r in data["initial" if arm == "coast" else "challenge"]
            if r["actor"] == "relay_s1"
            and r["case"].startswith("flat")
            and r["cohort"] == "historical"
        )
        assert t["prefix_sha256"][str(stamp)] == normal["prefix_sha256"][str(stamp)]
        assert not t["survived_active_end"]
    for group, arms, limit in (
        ("initial", ("tide", "coast"), 5000),
        ("challenge", ("tide", "brace"), 14500),
    ):
        for r in data[group]:
            for m in arms:
                t = r[m]
                assert (
                    t["peak_ratio"] <= 0.800001 and t["peak_output_ratio"] <= 1.000001
                )
                assert 0 <= t["initial_request_m_s"] <= (0.9 if m == "coast" else 0)
                assert t["active_ms"] <= limit
                first = t["first_failure_ms"]
                assert t["survived_active_end"] == (
                    t["active_ms"] == limit and (first is None or first > limit)
                )
                if t["withdrawal_to_failure_ms"] is not None:
                    assert (
                        t["survived_active_end"]
                        and 0 < t["withdrawal_to_failure_ms"] <= 1000
                    )


def test_support_counts_are_distinct_from_force_labels():
    sensors = np.array([(1,), (-1,), (1,), (1,), (0,), (-1,)], dtype=[("side", int)])
    contacts = np.array(
        [(1, 0), (1, 1), (0, 0), (0, 1), (1, 0), (0, 1)],
        dtype=[("left_support", int), ("right_support", int)],
    )
    assert reach.support_quality(sensors, contacts) == dict(
        ticks=6,
        single=4,
        declared=5,
        correct_single=2,
        loaded=3,
        declared_on_flight=1,
        bilateral=1,
    )
    with pytest.raises(ValueError):
        reach.support_quality(sensors, contacts[1:])


def test_no_schedule_leaks_and_pulse_norms():
    n = 7750
    d = np.zeros(
        n, dtype=[("tick", int), ("mass", float), ("fx", float), ("fy", float)]
    )
    d["tick"] = np.arange(n) + 815
    d["mass"] = reach.tide.MASS_KG
    for t, x, y in reach.PULSES:
        assert x * x + y * y == pytest.approx(1)
        d["fx"][t // 2 : t // 2 + 50] = x * 110
        d["fy"][t // 2 : t // 2 + 50] = y * 110
    reach.check_load(d, 815, 110, 14500)
    d["fx"][2409] = 1
    with pytest.raises(ValueError):
        reach.check_load(d, 815, 110, 14500)


@NATIVE
def test_native_decay_support_sign_and_bounded_action(tmp_path):
    source = tmp_path / "support.cpp"
    source.write_text("""
#include "support.hpp"
#include <cassert>
int main(){
    std::array<std::string,29> names{};
    const std::string axes[]{"hip_pitch","hip_roll","hip_yaw","knee","ankle_pitch","ankle_roll"};
    for(int j=0;j<12;j++)names[j]=(j<6?"left_":"right_")+axes[j%6]+"_joint";
    reach::Support p(names);
    p.confidence=1;
    p.vx=1;
    assert(p.stop(0,.4f)==.4f);
    assert(p.stop(150,.4f)==.2f);
    assert(p.stop(300,.4f)==0 && p.stop(301,.4f)==0);
    p.vx=-1;
    assert(p.stop(0,.4f)==0);
    p.vx=6;
    assert(p.stop(0,.4f)==.9f);
    supermimic::G1LowState s{};
    supermimic::G1LowCmd c{};
    c.kp.fill(100);
    struct Rest{float gy=0;} rest;
    p.weight=1;
    p.vy=2;
    for(int j=0;j<25;j++) {
        auto trial=c;
        auto prev=p.extra;
        p.brace(trial,s,rest,1);
        assert(p.extra-prev<=.50001f && p.extra<=5);
        assert(trial.q_des[1]>trial.q_des[7]);
        assert(trial.q_des[3]<0 && trial.q_des[9]>0);
    }
    assert(p.extra==5);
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
            reach.HERE,
            "-I",
            "cpp_deploy/include",
            source,
            "-o",
            exe,
        ],
        check=True,
    )
    subprocess.run([exe], check=True)
