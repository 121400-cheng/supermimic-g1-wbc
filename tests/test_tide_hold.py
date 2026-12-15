"""Tide causal active balance and MuJoCo replay evidence."""

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import pytest

from tools import tide_hold as tide

NATIVE = pytest.mark.skipif(
    sys.platform != "linux" or not shutil.which("g++"), reason="Requires Linux C++20"
)


def test_pulse_identity_and_mass():
    data = np.zeros(
        11500, dtype=[("tick", int), ("mass", float), ("fx", int), ("fy", int)]
    )
    data["tick"] = np.arange(len(data)) + 815
    data["mass"] = tide.MASS_KG
    for i, field in enumerate(("fx", "fy", "fx", "fy")):
        start = 2500 + 2000 * i
        data[field][start : start + 50] = 90 if i < 2 else -90
    tide.check_load(data, 815, 90)
    for k, value in (("fx", 0), ("fy", 90), ("mass", 1), ("tick", 0)):
        bad = data.copy()
        bad[k][2500] = value
        with pytest.raises(ValueError):
            tide.check_load(bad, 815, 90)


def test_complete_recovery_needs_contiguous_support_after_release():
    ok = np.zeros(1000, bool)
    ok[:149] = True
    assert tide.recovery_ms(ok) is None
    ok[149] = True
    assert tide.recovery_ms(ok) == 200
    ok[149] = False
    ok[900:] = True
    assert tide.recovery_ms(ok) == 1900
    post = np.zeros(3500, dtype=[(k, float) for k in tide.PLANT])
    post["power_W"] = 10
    post["left_support"] = 1
    post["x"][2500:2550] = 0.02
    row = tide.response(post, 5000, 3500, None)
    assert row["peak_mm"] == 20 and row["residual_mm"] == 0 and row["abs_work_j"] == 20
    assert row["settle_ms"] == 220 and row["settled_end"]
    assert tide.response(post, 5000, 3500, 7000) == {"status": "early_exit"}
    assert tide.response(post, 5000, 3499, None) == {"status": "early_exit"}
    assert tide.response(post, 5000, 2500, None) == {"status": "prior_exit"}
    assert tide.response(post, 5000, 3500, 4998) == {"status": "prior_exit"}


def test_missing_observations_do_not_count_as_fast_recoveries():
    full = dict(
        status="complete",
        peak_mm=20.0,
        residual_mm=4.0,
        peak_tilt_deg=7.0,
        abs_work_j=10.0,
        settle_ms=400,
        settled_end=True,
    )
    censored = dict(status="early_exit")
    p = tide.pair_stats(
        [
            (full, censored),
            (censored, full),
            (full, dict(full, settle_ms=None)),
            (full, dict(full, settle_ms=300)),
        ]
    )
    assert p["attempted"] == 4 and p["paired_complete"] == 2
    assert p["recovered"] == [2, 1] and p["paired_recovered"] == 1
    assert p["settle_ms"]["median_change"] == -100


def test_lineage_negative_controls_and_repeatable_aggregate():
    data = json.loads(tide.OUT.read_bytes())
    old = json.loads(tide.span.OUT.read_bytes())
    assert tide.sha(tide.span.OUT) == data["span_sha256"] == tide.SPAN_SHA
    assert all(tide.sha(Path(k)) == v for k, v in data["source_sha256"].items())
    assert (
        tide.report(
            dict(
                episodes=data["episodes"],
                negative=data["negative"],
                summary=tide.aggregate(data["episodes"]),
            )
        )
        == data
    )
    refs = {
        (name, r["actor"], r["case"]): r["hold"]
        for name, group in old["sets"].items()
        for r in group["episodes"]
        if r["hold"]["handoff_ms"] is not None
    }
    assert len(refs) == len(data["episodes"]) == 24
    for r in data["episodes"]:
        ref = refs.pop((r["cohort"], r["actor"], r["case"]))
        assert set(r["trials"]) == {"0", "90", "120"}
        tide.validate_pair(r["trials"], ref)
        for pair in r["trials"].values():
            assert set(pair) == set(tide.MODES)
            for arm, v in pair.items():
                assert v["active_ms"] <= 22000 and v["local_inferences"] == 165
                assert (
                    v["peak_ratio"] <= 0.800001 and v["peak_output_ratio"] <= 1.000001
                )
                assert v["active_saturated"] <= v["full_saturated"]
                assert v["max_pitch_nm"] <= (11 if arm == "tide" else 0)
                assert v["max_roll_nm"] <= (7 if arm == "tide" else 0)
                first = v["first_failure_ms"]
                assert v["survived_active_end"] == (
                    v["active_ms"] == 22000 and (first is None or first > 22000)
                )
                if v["withdrawal_to_failure_ms"] is not None:
                    assert (
                        v["survived_active_end"]
                        and first == 22000 + v["withdrawal_to_failure_ms"]
                    )
    flat = [r for r in data["episodes"] if r["calibration"]]
    assert (
        len(flat) == 1
        and flat[0]["actor"] == "relay_s1"
        and flat[0]["case"].startswith("flat")
    )
    assert set(data["negative"]) == set(tide.NEGATIVE)
    for name, trial in data["negative"].items():
        t = 0 if name == "deny" else 3100 if name.startswith("blend_") else 5050
        assert trial["reason"] == tide.NEGATIVE[name] and trial["active_ms"] == t
        source = old["negative"]["deny"] if not t else flat[0]["trials"]["90"]["tide"]
        stamp = str(t or 5000)
        assert source["prefix_sha256"][stamp] == trial["prefix_sha256"][stamp]


@NATIVE
def test_local_feedback_limits_and_quiet_band(tmp_path):
    src = tmp_path / "test.cpp"
    src.write_text("""
#include "stabilizer.hpp"
#include <cassert>
using namespace supermimic;
struct Relative {
    float gx{},gy{};
    std::array<float,29> q{};
};
int main() {
    tide::Stabilizer controller;
    Relative origin;
    G1LowState s;
    G1LowCmd base;
    base.kp.fill(100.f);
    s.projected_gravity[0]=.006f;
    for(int i=0;i<100;++i) {
        auto c=base;
        controller.update(c,s,origin);
        assert(c.q_des==base.q_des);
    }
    for(float sign:{1.f,-1.f}) {
        s.projected_gravity[0]=sign*.15f;
        s.projected_gravity[1]=sign*.15f;
        for(int i=0;i<50;++i) {
            float p=controller.pitch,r=controller.roll;
            auto c=base;
            controller.update(c,s,origin);
            assert(std::abs(p-controller.pitch)<=1.0001f);
            assert(std::abs(r-controller.roll)<=.8001f);
            for(int j=0;j<29;++j) {
                float tau=c.q_des[j]*c.kp[j];
                if(j==4 || j==10) assert(std::abs(tau)<=11.0001f);
                else if(j==5 || j==11) assert(std::abs(tau)<=7.0001f);
                else assert(tau==0);
            }
        }
        assert(controller.pitch==11*sign && controller.roll==-7*sign);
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
            tide.HERE,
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
    os.getenv("TIDE_HOLD_REPLAY") != "1",
    reason="Requires historical Cadence, Span and ONNX inputs",
)
def test_all_physical_branches(tmp_path):
    actual = tide.report(tide.study(tmp_path))
    assert actual == json.loads(tide.OUT.read_bytes())
