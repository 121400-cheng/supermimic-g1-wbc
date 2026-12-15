"""Regression, negative controls and C++/Python parity for the support handoff."""

import copy
import shutil
import subprocess

import pytest

from tools.harbor_handoff import review as rr
from tools.harbor_handoff.protocol import ROOT


def test_warning_does_not_grant_or_see_future():
    p = [0.5] * 12 + [0.499999] + [0.5] * 13
    assert rr.decision(p[:12], "hpersist") == (2, None)
    assert rr.decision(p, "hpersist") == (2, 25)
    assert rr.decision(p, "hblend") == (2, 2)
    assert rr.decision(p, "hwatch") == (2, None)
    assert rr.decision(p, "hwait") == (2, 12)
    assert rr.decision([0.0] * 84 + [1.0] * 12, "hpersist") == (86, None)
    assert rr.decision([0.0] * 83 + [1.0] * 13, "hpersist") == (85, 95)
    with pytest.raises(ValueError, match="probability"):
        rr.decision([1.0, float("nan"), 1.0], "hpersist")


def test_harbor_handoff_regressions():
    doc = rr.report()
    assert doc == rr.raw(rr.OUT / "summary.json")
    assert doc["runs"] == 65 and doc["pairs"] == 20
    s = doc["cohorts"]["failure"]
    assert len(s["hblend"]["vs_watch"]["new_fall"]) == 2
    assert s["hwait"]["vs_watch"]["new_fall"] == s["hblend"]["vs_watch"]["new_fall"]
    act = s["hpersist"]
    assert not act["vs_watch"]["new_fall"] and not act["vs_watch"]["lost"]
    assert act["vs_watch"]["clean_lost"] == ["gap267_offset110_v80_jitter/s2"]
    assert act["acted_ticks"] == 62 and not act["screen"]
    assert not doc["default_changed"] and not doc["hardware_validated"]


def test_reject_tampered_permissions_and_early_install():
    pairs, _ = rr.load(["failure1"])
    p = pairs["gap267_offset110_v80_jitter/s2"]["records"]
    for field, value, bad in (
        ("grant", [43], "Authorization timing"),
        ("scale", [1.0] * p["hpersist"]["windows"][0]["length"], "Unauthorized gain"),
    ):
        r = copy.deepcopy(p["hpersist"])
        r["windows"][0][field] = value
        with pytest.raises(ValueError, match=bad):
            rr.verify_row(r, "hpersist", p["hwatch"])
    r = copy.deepcopy(p["hpersist"])
    r["events"][0]["age"] = 2
    with pytest.raises(ValueError, match="Read clock"):
        rr.verify_row(r, "hpersist", p["hwatch"])
    r = copy.deepcopy(p["hpersist"])
    r["prefix"]["watch"] = "0" * 64
    with pytest.raises(ValueError, match="Pre-action divergence"):
        rr.verify_row(r, "hpersist", p["hwatch"])


def test_native_all_logged_votes(tmp_path):
    compiler = shutil.which("g++")
    if not compiler:
        pytest.skip("Needs C++20")
    src = r"""
#include "tools/harbor_handoff/grant.hpp"
#include <cassert>
#include <iostream>
#include <iomanip>
#include <limits>
#include <string>
int main(){
    using handoff::Transfer;
    auto test=Transfer{};
    for(int j=0;j<12;++j)assert(test.advance(.50,true,"hpersist",true)==1.);
    assert(test.advance(.50,true,"hpersist",false)==1.);
    assert(!test.granted);
    assert(test.advance(std::numeric_limits<double>::quiet_NaN(),true,"hpersist",true)==1.);
    assert(!test.latched && !test.granted && !test.streak);
    for(int j=0;j<13;++j)test.advance(.5,true,"hpersist",true);
    assert(test.granted && test.ramp==1);
    assert(test.advance(.5,true,"unknown",true)==1. && !test.granted);
    std::string mode;int n,duration;
    while(std::cin>>mode>>n>>duration){
        Transfer t;
        for(int i=0;i<duration;++i){
            double p=0;
            if(i<n && !(std::cin>>p))return 2;
            auto y=t.advance(p,mode!="hwatch",mode,i<n);
            std::cout<<std::setprecision(15)<<y<<" "<<t.latched<<" "<<t.granted<<"\n";
        }
    }
}
"""
    exe = tmp_path / "replay"
    subprocess.run(
        [
            compiler,
            "-std=c++20",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-I",
            str(ROOT),
            "-x",
            "c++",
            "-",
            "-o",
            str(exe),
        ],
        input=src,
        text=True,
        check=True,
        timeout=45,
    )
    pairs, _ = rr.load()
    rows = []
    expected = []
    for one in pairs.values():
        for arm, r in one["records"].items():
            for w in r["windows"]:
                rows.append(
                    " ".join(map(str, [arm, w["n"], w["length"], *w["probability"]]))
                )
                for i, y in enumerate(w["scale"]):
                    expected.append(
                        (
                            y,
                            int(bool(w["warning"]) and i >= w["warning"][0]),
                            int(y < 1),
                        )
                    )
    out = subprocess.run(
        [str(exe)],
        input="\n".join(rows) + "\n",
        text=True,
        capture_output=True,
        check=True,
        timeout=25,
    )
    assert len(expected) > 1000
    for line, (v, w, g) in zip(out.stdout.splitlines(), expected, strict=True):
        y, warn, grant = line.split()
        assert abs(float(y) - v) < 2.0e-9 and int(warn) == w and int(grant) == g


def test_archive_bindings_and_abstention():
    pairs, _ = rr.load(["failure1", "failure2"])
    p = pairs["gap267_offset110_v80_jitter/s2"]["records"]
    assert rr.same_motion(p["hpersist"], p["hwait"])
    assert not rr.same_motion(p["hpersist"], p["hwatch"])
    first = rr.first_reference("hpersist", p["hwatch"])
    assert first["target"] is True and first["local"] == 53
    r = copy.deepcopy(p["hpersist"])
    x = r["windows"][0]["probability"]
    x[0] = 0.15 if x[0] < 0.50 else 0.85
    with pytest.raises(ValueError, match="Archived prefix"):
        rr.verify_row(r, "hpersist", p["hwatch"])
    p = pairs["gap245_offset113_v82_jitter/s1"]["records"]
    assert rr.same_motion(p["hpersist"], p["hwatch"])
    r = copy.deepcopy(p["hpersist"])
    r["passed"] = not r["passed"]
    with pytest.raises(ValueError, match="same motion"):
        rr.verify_row(r, "hpersist", p["hwatch"])


def test_delay_counterexample_not_hidden_by_timing_totals():
    a = rr.report()
    s = a["contrasts"]["failure"]["hwait"]
    assert len(s["restored_by_abstention"]) == 3
    assert len(s["same_motion_as_comparator"]) == 1
    assert (
        "gap223_offset105_v81_fixed_r983204/s1"
        in a["contrasts"]["new"]["hblend"]["lost"]
    )
    timing = a["timing"]
    assert timing["all"]["runs"] == 65
    for mode, t in timing.items():
        assert t["solver"]["over"] == len(t["missed"])
        assert t["adopted"]["over"] == sum(e["reason"] == 0 for e in t["missed"])
