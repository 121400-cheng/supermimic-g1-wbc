"""Frozen entry, bounded targets, transfer readiness and fault latching."""

import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import numpy as np
import pytest

from tools import pulse_hold as h

native = pytest.mark.skipif(
    sys.platform != "linux" or not shutil.which("g++"), reason="Linux C++20 required"
)


def saved():
    return json.loads(h.OUT.read_bytes())


@native
@pytest.mark.skipif(
    os.getenv("PULSE_HOLD_REPLAY") != "1", reason="Archived models and scenes required"
)
def test_full_replay():
    with tempfile.TemporaryDirectory(prefix="pulse-replay-", dir="/tmp") as tmp:
        assert h.report(h.study(Path(tmp))) == saved()


def test_sources_matched_controls_and_prefixes():
    d = saved()
    assert d["accord_sha256"] == h.PRIOR == h.sha(h.h.OUT)
    assert (
        d["controller_sha256"]
        == hashlib.sha256(h.local_override().encode()).hexdigest()
    )
    assert all(h.sha(Path(k)) == v for k, v in d["source_sha256"].items())
    assert d["summary"] == h.aggregate(d["episodes"])
    prev = {
        h.base.prior.key(r): r for r in json.loads(h.h.OUT.read_bytes())["episodes"]
    }
    count = 0
    for row in d["episodes"]:
        ref = prev.pop(h.base.prior.key(row))
        assert row["development"] == ref["development"] == ("accord_replay" in row)
        if "accord_replay" in row:
            count += 1
            for k in ("pose_sha256", "csv_sha256", "meter_sha256"):
                assert row["accord_replay"][k] == ref["pulse"]["accord"][k]
        for group in h.LOADS:
            pair = row[group]
            assert pair["pact"] == ref[group]["pact"]
            assert pair["accord"] == ref[group]["accord"]
            h.h.prefix(pair["pulse"], pair["prepare"], 22500)
            for m in h.MODES:
                count += 1
                t = pair[m]
                h.h.prefix(t, pair["accord"])
                h.h.prefix(t, row["quiet"][m], 23000)
                assert (
                    t["max_request_ratio"] <= 0.285002
                    and t["max_ankle_ratio"] <= 0.260002
                )
                assert t["meter"]["ticks"] * 2 == t["active_ms"] - 21000
                assert t["post_meter"]["ticks"] * 2 == 27000 - t["active_ms"]
                assert t["prefix_meter"] == pair["accord"]["prefix_meter"]
                assert abs(t["x_nm"]) <= 0.400001 and abs(t["y_nm"]) <= 0.100001
                b = t["budget"]
                assert abs(b["commanded_w_limit"] - b["entry_w"] - 0.2) < 0.00005
                assert 0 <= b["progress"] <= 900 and 0 <= b["offset_rad"] <= 0.140001
                if m == "pulse":
                    assert b["progress"] == 0 and b["offset_rad"] == 0
                if b["pass_before_stop"]:
                    assert b["met_ms"] is not None and t["live"]
                    assert b["last_nm2"] <= 1.05 * b["entry_nm2"] + 0.002
                    assert b["last_w"] <= b["commanded_w_limit"] + 0.00002
    assert (
        not prev and count + len(d["negative"]) == d["protocol"]["new_branches"] == 46
    )


def test_paired_changes_and_qualified_stop_denominators():
    d = saved()
    for k in h.LOADS:
        summary = d["summary"][k]
        for cohort, n in (("all", 8), ("remaining", 6)):
            x = summary[cohort]
            rows = [
                r[k] for r in d["episodes"] if cohort == "all" or not r["development"]
            ]
            assert len(rows) == n
            for m in h.MODES:
                assert x[m]["budget"]["passed"] == sum(
                    r[m]["budget"]["pass_before_stop"] for r in rows
                )
                assert x[m]["budget"]["passes_stable_500ms"] == sum(
                    r[m]["budget"]["pass_before_stop"]
                    and r[m]["budget"]["stable_after_500ms"]
                    for r in rows
                )
            for key, a, b in (
                ("vs_accord", "accord", "pulse"),
                ("vs_pact", "pact", "pulse"),
                ("prepare_vs_pulse", "pulse", "prepare"),
            ):
                changes = [
                    r[b]["powered"]["work_abs_j"] - r[a]["powered"]["work_abs_j"]
                    for r in rows
                    if r[a]["live"] and r[b]["live"]
                ]
                result = x[key]["work_j"]
                assert (
                    len(changes) == result["n"]
                    and sum(y < 0 for y in changes) == result["lower"]
                )
                assert result["delta"]["median"] == pytest.approx(
                    np.median(changes), abs=1.1e-6
                )


def test_faults_interrupt_both_stages():
    d = saved()
    ref = next(
        x["pulse"]["prepare"] for x in d["episodes"] if x["case"].startswith("h6_")
    )
    assert len(d["negative"]) == 12
    for key, t in d["negative"].items():
        fault, stamp = key.rsplit("_", 1)
        assert t["active_ms"] == int(stamp) and t["reason"] == h.tide.NEGATIVE[fault]
        assert (
            not t["live"] and not t["powered"] and not t["budget"]["pass_before_stop"]
        )
        assert t["post_meter"]["ticks"] * 2 + int(stamp) == 27000
        h.h.prefix(t, ref, int(stamp))


def test_low_command_effort_cannot_authorize_withdrawal():
    rows = saved()["episodes"]
    cases = [row[k][m] for row in rows for k in h.LOADS for m in h.MODES]
    passed = [r for r in cases if r["budget"]["pass_before_stop"]]
    assert len(cases) == 32 and len(passed) == 8
    assert sum(r["budget"]["stable_after_500ms"] for r in passed) == 1
    assert any(
        r["motion"]["end"]["horizontal_mm"] < 1
        and r["withdrawal"]["height_loss_mm"]["500"] > 150
        for r in passed
    )
    for r in cases:
        assert r["sustained"] and r["reason"] == "deadline"
        assert r["first_causes"] == ["fail_height"]
        assert 0 < r["loss_after_stop_ms"] < r["observation_ms"] == 2000
        assert r["meter"]["ticks"] == 2000 and r["meter"]["over_ticks"] == 0
        assert r["post_meter"]["ticks"] == 1000 and r["post_meter"]["over_ticks"] > 0
    assert sum(r["post_meter"]["over_ticks"] for r in cases) == 7973
    for row in rows:
        assert row["quiet"]["prepare"]["budget"]["progress"] == 900
        assert row["pulse"]["prepare"]["budget"]["progress"] < 900


@native
def test_native_personal_budget_freezes_and_stage_pauses(tmp_path):
    src = tmp_path / "trim.cpp"
    src.write_text("""
#include "pulse_hold/trim.hpp"
#include <cassert>
using namespace supermimic;
struct Support {float weight=.5f,confidence=1.f,vx=0.f,vy=0.f;};
int main(){
 setenv("STRATA_ARM","pact",1);
 setenv("LANDING_ARM","tempo",1);
 setenv("LANDING_SCALE","2",1);
 for(auto name:{"pulse","prepare"}){
   setenv("ACCORD_ARM",name,1);
   pulse::Trim x;
   G1LowState s{};
   G1LowCmd c{};
   G1RealtimeController::Config cfg{};
   cfg.torque_limit.fill(50);
   Support f;
   s.q[3]=s.q[9]=.23f;
   s.projected_gravity[2]=-1;
   c.kp.fill(120);c.kd.fill(8);
   c.tau_total[4]=c.tau_total[10]=10;
   c.tau_total[5]=c.tau_total[11]=-2;
   for(int t=4900;t<5000;++t)x.collect(s,c,f,t);
   const auto angles=x.q,bias=x.bias;
   float entry=0,target=0;
   for(int t=10300;t<12400;++t){
      if(t==10500){
         entry=x.effort;
         assert(entry>170);
         target=.12f+.28f/(1.f+.25f*std::abs(x.load_y));
      }
      f.confidence=t==11300?.1f:1.f;
      G1LowCmd out{};
      assert(x.rest(out,s,cfg,t,f));
      assert(x.bias==bias && x.q==angles);
      if(t>=10500)assert(x.base_nm==entry && x.target_x==target && x.ceiling==.2f);
      if(t<11250)assert(x.advance==0);
      if(x.study=="prepare" && t>=11299 && t<11400)assert(x.advance==50);
      if(x.study=="pulse")assert(x.advance==0 && x.offset==0);
      if(t==11300)assert(x.terminal==0);
   }
   assert(x.ramp==750 && std::abs(x.x-target)<1e-5f);
   if(x.study=="prepare")assert(x.advance==900 && std::abs(x.offset-.11f)<1e-5f);
 }
}
""")
    exe = tmp_path / "native"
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
