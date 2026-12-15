"""Lifetime of an unload grant on frozen support-transfer traces."""

import copy
import csv
import io
import shutil
import subprocess
import xml.etree.ElementTree as et
import pytest
from tools.harbor_handoff import export, probe, protocol
from tools.harbor_expiry import review as expiry


def test_phase_has_one_entry_and_bounded_return():
    # The next high-probability sequence must not regrant assistance.
    phase, stop = expiry.phases([0.50] * 14 + [0.49] + [1.0] * 25, 50)
    assert stop == 14
    assert phase[11:17] == [0, 1, 2, 1, 0, 0]
    assert not any(phase[16:])
    phase, stop = expiry.phases([1.0] * 96, 120)
    assert stop == 96 and phase[95:108] == list(range(12, -1, -1))
    assert not any(phase[108:])


def test_new_failure_and_its_paired_replay():
    gate = probe.report()
    assert gate == protocol.raw(protocol.OUT / "probe-summary.json")
    lost = "gap262_offset109_v80_jitter_r983211/s1"
    assert gate["summary"]["hpersist"]["vs_watch"]["new_fall"] == [lost]
    doc = expiry.report()
    assert doc == protocol.raw(expiry.OUT / "summary.json")
    assert doc["runs"] == 32 and not doc["deployment"]
    pairs, _, runs = expiry.load()
    assert len(runs) == 32 and len(pairs) == 14
    assert sum(p["cohort"] == "prospective" for p in pairs.values()) == 4
    r = pairs[lost]["records"]
    prior = r["hpersist"]
    after = r["hexpire"]
    assert prior["fall"] and after["passed"] and not after["fall"]
    assert prior["prefix"] == after["prefix"] and after["prefix"]["tick"] == 908
    assert after["until_release"]["tick"] == 910
    tampered = copy.deepcopy(after)
    tampered["until_release"]["tick"] += 1
    with pytest.raises(ValueError, match="Prefix proof"):
        expiry.verify_expiry(tampered, r["hwatch"], prior)
    tampered = copy.deepcopy(after)
    tampered["windows"][0]["scale"][-1] = 0.8
    with pytest.raises(ValueError, match="Lifetime"):
        expiry.verify_expiry(tampered, r["hwatch"], prior)


def test_openable_outputs_without_live_cache():
    data = export.assets()
    for path, content in data.items():
        assert (protocol.OUT / path).read_bytes() == content
    assert len(list(csv.DictReader(io.StringIO(data["scores.csv"].decode())))) == 77
    assert (
        len(list(csv.DictReader(io.StringIO(data["expiry/scores.csv"].decode())))) == 32
    )
    root = et.fromstring(data["handoff.svg"])
    assert "262 mm" in "".join(root.itertext())


def test_native_expiry_envelope(tmp_path):
    compiler = shutil.which("g++")
    if not compiler:
        pytest.skip("Needs C++20")
    code = r"""
#include "tools/harbor_expiry/expiry.hpp"
#include <cassert>
#include <limits>
#include <iostream>
#include <iomanip>
int main(){
    handoff::Expiring ctl;
    for(int i=0;i<13;++i)ctl.advance(.5,true,"hexpire",true);
    assert(ctl.ramp==1);
    assert(ctl.advance(.4,true,"hexpire",true)==1.);
    for(int i=0;i<30;++i)assert(ctl.advance(1.,true,"hexpire",true)==1.);
    assert(ctl.withdrawn);
    ctl.advance(std::numeric_limits<double>::quiet_NaN(),true,"hexpire",true);
    assert(!ctl.latched && !ctl.withdrawn && !ctl.granted);
    int n,len;
    while(std::cin>>n>>len){
        ctl={};
        for(int j=0;j<len;++j){
            double p=0.;
            if(j<n && !(std::cin>>p))return 1;
            std::cout<<std::setprecision(15)<<ctl.advance(p,true,"hexpire",j<n)<<" ";
        }
        std::cout<<"\n";
    }
}
"""
    binary = tmp_path / "check"
    subprocess.run(
        [
            compiler,
            "-std=c++20",
            "-Werror",
            "-I",
            str(protocol.ROOT),
            "-x",
            "c++",
            "-",
            "-o",
            str(binary),
        ],
        input=code,
        text=True,
        check=True,
        timeout=40,
    )
    _, _, rows = expiry.load()
    cases = [(w["probability"], w["length"]) for r in rows for w in r["windows"]]
    cases.extend(
        [
            ([0.5] * 96, 120),
            ([0.5] * 12 + [0.49] + [0.51] * 20, 52),
            ([0.7] * 25 + [0.2] + [0.9] * 30, 90),
        ]
    )
    inputs = "\n".join(" ".join(map(str, [len(p), n, *p])) for p, n in cases)
    out = subprocess.run(
        [str(binary)],
        input=inputs + "\n",
        text=True,
        capture_output=True,
        check=True,
        timeout=20,
    )
    for line, (p, n) in zip(out.stdout.splitlines(), cases, strict=True):
        phase, _ = expiry.phases(p, n)
        for v, j in zip(line.split(), phase, strict=True):
            u = j / 12.0
            assert abs(float(v) - (1.0 - 0.2 * u * u * (3.0 - 2.0 * u))) < 1e-10
