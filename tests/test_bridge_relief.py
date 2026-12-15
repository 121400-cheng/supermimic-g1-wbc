"""Check the held-packet pre-release experiment without local campaign inputs."""

import json
import shutil
import subprocess
import sys
import pytest
from tools import bridge_relief as t


def test_recompute_relief_transfer():
    report = json.loads(t.REPORT.read_bytes())
    assert report["default_enabled"] is False
    for name, h in report["sources"].items():
        assert t.digest(t.ROOT / name) == h
    train = report["training"]
    trials = train["trials"]
    assert len(trials) == 30 and train["n"] == 60
    assert trials[0]["rate"] == [0, 0]
    for trial in trials:
        assert t.score(trial["means"], trials[0]["means"]) == pytest.approx(
            trial["loss"]
        )
    assert train["selected"] == min(trials[1:], key=lambda r: r["loss"])["rate"]
    assert train["best_including_off"] == min(trials, key=lambda r: r["loss"])["rate"]
    original = json.loads(t.d.REPORT.read_bytes())["rows"]
    for name, series in report["series"].items():
        assert len(series["rows"]) == 300
        assert series["summary"] == t.summarize(series["rows"])
        prior = (
            original[name]
            if name != "lag_0ms"
            else [r for r in original["reference"] if r["profile"] in t.d.GROUPS]
            + original["new_links"]
        )
        for r, q in zip(series["rows"], prior, strict=True):
            assert t.d.tag_of(r) == t.d.tag_of(q)
            assert r["frozen"] == pytest.approx(q["bridge"], abs=1e-8)
        stats = series["transitions"]
        for arm in ("frozen", "relief"):
            assert (
                stats[arm]["total"]
                == series["summary"]["variable"][arm]["above_950_joint_ticks"]
            )
        assert stats["relief"]["total"] - stats["frozen"]["total"] == stats[
            "added"
        ].get("total", 0) - stats["removed"].get("total", 0)


@pytest.mark.skipif(
    sys.platform != "linux" or not shutil.which("g++"), reason="Linux C++20 fixture"
)
def test_ramp_only_during_confirmed_hold(tmp_path):
    src = tmp_path / "relief.cpp"
    src.write_text("""
#include "receiver.hpp"
#include <cassert>
int main(){
    relief::Receiver preview(.3,.6),reference(0.,0.);
    bridge::Joint x{},effort{};
    effort[3]=1.8f;
    for(int tick=0;tick<5;++tick) {
        if(tick==4)effort[3]=1.6f;
        auto a=preview.step(x,effort,0,tick*2,68,8,true,true);
        auto b=reference.step(x,effort,0,tick*2,68,8,true,true);
        assert(a==b);
    }
    const auto decayed=preview.step(x,effort,0,8,68,10,false,true);
    const auto held=reference.step(x,effort,0,8,68,10,false,true);
    assert(decayed[3]<held[3] && held[3]-decayed[3]<=.60001f);
    assert(preview.step(x,effort,0,8,68,12,false,false)==x);
    assert(preview.step(x,effort,0,8,68,14,false,true)==x);
    reference.reset();
    assert(preview.step(x,effort,0,10,68,8,true,true)==reference.step(x,effort,0,10,68,8,true,true));
}
""")
    exe = tmp_path / "check"
    subprocess.run(
        [
            "g++",
            "-std=c++20",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-I",
            t.HEADER.parent,
            src,
            "-o",
            exe,
        ],
        check=True,
        timeout=90,
    )
    subprocess.run([exe], check=True, timeout=10)
