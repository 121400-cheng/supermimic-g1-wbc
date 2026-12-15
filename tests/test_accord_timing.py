"""Pact-derived search timer boundaries and exact intra-plan reuse checks."""

from copy import deepcopy
import json
from pathlib import Path
import shutil
import subprocess

import pytest

from tools import accord_timing as probe


def test_unique_patch_and_unmodified_baseline():
    raw = '#include "./installed.hpp"\n' + probe.SCOPE + "\n" + probe.SOURCE + "\n}"
    naive = probe.patch(raw, False)
    cached = probe.patch(raw, True)
    assert probe.SOURCE in naive and "memo.get(" not in naive
    assert probe.SOURCE not in cached and cached.index("Timer") < cached.index(
        "Memo"
    ) < cached.index("memo.get(")
    for changed in (
        raw * 2,
        raw.replace(probe.SCOPE, ""),
        raw.replace(probe.SOURCE, ""),
    ):
        with pytest.raises(ValueError):
            probe.patch(changed, True)


def test_timer_records_match_diagnostic_events(tmp_path):
    log = tmp_path / "log"
    csv = tmp_path / "trace.diag.csv"
    csv.write_text("tick,tested,variant,installSolves\n4,0,0,0\n5,7,40,4\n")
    log.write_text("7 40 4 2 2510000 1910000\n")
    decoded = probe.parse(log, csv, "cached")
    assert decoded[0]["tick"] == 5
    assert probe.summary(decoded, "cpu_ns")["over_2ms"] == 0
    assert probe.summary(decoded, "wall_ns")["over_2ms"] == 1
    with pytest.raises(ValueError):
        probe.parse(log, csv, "accord")
    for sample in (
        "",
        "8 40 4 2 300 100",
        "7 40 4 5 200 100",
        "7 40 4 1 0 100",
        "7 40 4 1 123 0",
    ):
        log.write_text(sample)
        with pytest.raises(ValueError):
            probe.parse(log, csv, "cached")


def test_cost_ratio_pairs_exact_search_and_hashes():
    rows = []
    for mode in probe.MODES:
        event = dict(
            tick=1,
            tested=7,
            variant=40,
            requests=4 if mode != "release" else 0,
            hits=2 if mode == "cached" else 0,
            wall_ns=100 if mode == "cached" else 200,
            cpu_ns=90 if mode == "cached" else 150,
        )
        rows.append(
            dict(
                case="route",
                repeat=1,
                mode=mode,
                sha256={"diag_sha256": "original"},
                events=[event],
            )
        )
    values = probe.summarize(rows)
    assert values["matched"]["all"]["median_wall_ratio"] == 2.0
    assert values["matched"]["with_hits"]["median_cpu_ratio"] == pytest.approx(150 / 90)
    for key in ("requests", "tick", "tested", "variant", "hash"):
        bad = deepcopy(rows)
        if key == "hash":
            bad[-1]["sha256"]["diag_sha256"] = "changed"
        else:
            bad[-1]["events"][0][key] += 1
        with pytest.raises(ValueError):
            probe.summarize(bad)


@pytest.mark.skipif(not shutil.which("g++"), reason="C++20 compiler unavailable")
def test_native_keys_and_scope(tmp_path):
    # A mock exposes only the constructor and configure() calls. Its serial
    # number differentiates reuse from reconstruction at the same address.
    code = r"""
#include <array>
#include <cmath>
#include <cassert>
namespace accord {
struct Installed {
    using Path=std::array<double,6>;
    static inline int counter=0;
    const int serial=++counter;
    Installed(double,double,double,const Path&){}
    void configure(bool,double,bool){}
};
}
namespace pact { struct Rollout{static constexpr double dt=.004;static constexpr int steps=50;}; }
#include "probe.hpp"
int main(){
    using accord_timing::Memo;
    accord::Installed::Path p{};
    int hits=0;
    Memo memo;
    const int original=memo.get(.5,8,.06,p,1,.7,0,.10,hits).serial;
    assert(memo.get(.5,8,.06,p,1,.7,0,.10,hits).serial==original && hits==1);
    assert(memo.get(.5,8,.06,p,1,.7,1,.10,hits).serial!=original);
    assert(memo.get(.5,8,.06,p,1,std::nextafter(.7,1.),0,.10,hits).serial!=original);
    assert(memo.get(.5,8,.06,p,1,.7,0,.10,hits).serial==original && hits==2);
    auto key=Memo::key(.5,8,.06,p,true,.7);
    assert(key!=Memo::key(.5,8,.07,p,true,.7));
    assert(key!=Memo::key(.5,10,.06,p,true,.7));
    assert(key!=Memo::key(.4,8,.06,p,true,.7));
    assert(key!=Memo::key(.5,8,.06,p,false,.7));
    p[5]=-0.;
    assert(key!=Memo::key(.5,8,.06,p,true,.7));
    p[5]=0.;
    Memo next;
    assert(next.get(.5,8,.06,p,1,.7,0,.10,hits).serial!=original && hits==2);
    assert(next.get(.5,8,.06,p,1,.7,0,.20,hits).serial!=original && hits==2);
}
"""
    exe = tmp_path / "probe"
    subprocess.run(
        ["g++", "-std=c++20", "-I", probe.PROBE.parent, "-x", "c++", "-", "-o", exe],
        input=code.encode("ascii"),
        timeout=30,
        check=True,
    )
    subprocess.run([exe], check=True, timeout=20)


def test_measured_campaign():
    d = json.loads(probe.OUT.read_bytes())
    probe.check(Path(probe.__file__), d["source_sha256"])
    probe.check(probe.PROBE, d["probe_sha256"])
    assert len(d["cases"]) == 5 and d["repeats"] == 3
    assert len(d["rows"]) == 45 and d["hashes_verified"] == 225
    assert (
        d["build"]["variants"]["cached"]["header_sha256"]
        != d["build"]["variants"]["original"]["header_sha256"]
    )
    for arm, row in d["arms"].items():
        assert row["wall"]["samples"] == row["cpu"]["samples"] > 0
        assert row["hits"] <= row["requests"]
        assert row["hits"] == 0 if arm != "cached" else row["hits"] > 0
    assert d["arms"]["accord"]["requests"] == d["arms"]["cached"]["requests"]
    assert probe.summarize(d["rows"])["matched"] == d["matched"]
