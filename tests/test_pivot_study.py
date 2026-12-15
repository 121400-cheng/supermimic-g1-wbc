"""Independently re-derive published counts and exercise clock and gate boundaries."""

from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
import shutil
import subprocess
import sys
from zipfile import ZipFile

import numpy as np
import pytest

from tools import eval_pivot as ev
from tools import pivot_confirm as confirm
from tools import pivot_hold as hold
from tools import pivot_review as view
from tools import report_pivot as report

ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT / "review/g1-pivot"


def test_split_and_timing():
    rows = ev.matrix()
    assert {g: sum(r["group"] == g for r in rows) for g in report.GROUPS} == dict(
        primary=10, noise=5, regression=4, nongap=6
    )
    prior = {c["course"] for c in ev.old.matrix()}
    assert {r["case"] for r in rows if r["course"] in prior} == set(ev.BACK)
    for row in rows:
        if row["group"] == "noise":
            assert "--dropout" in row["flags"] and "--occluded" in row["flags"]


def test_events_seen_at_next_tick_and_again_at_receipt():
    wall = np.zeros((64, 2), bool)
    wall[[1, 2, 4, 24, 45, 63], 0] = True
    wall[10, 1] = True
    pulses = np.full(64, -1)
    pulses[[2, 3, 25, 46]] = 0
    pulses[10] = 1  # one tick before a valid alarm
    pulses[11] = 1
    got = report.events(wall, pulses, np.arange(3, 64), np.arange(61))
    assert got == dict(alarms=6, correct=5, events=3, detected=3, delivered=1)
    # If a late packet is received during another event, do not credit it.
    assert report.events(wall, pulses, np.array([46]), np.array([2]))["delivered"] == 0


def test_held_policy_sequence_is_not_an_impedance_timestamp():
    x = np.array
    p = dict(
        t=x([0.002, 0.004, 0.006, 0.008]),
        packet_seq=x([0, 1, 2, 3]),
        policy_seq=x([1, 1, 1, 1]),
        applied_seq=x([0, 1, 1, 1]),
        stop=x([0, 0, 0, 1]),
        send_age_us=x([0, 2000, 2000, 2000]),
    )
    d = dict(
        tick=np.arange(4),
        seq=p["policy_seq"],
        sensor_us=np.zeros(4),
        cut=x([0, 0.1, 0.2, 0]),
        bias=np.zeros(4),
        phase=np.zeros(4),
        holding_backup=np.zeros(4),
    )
    rx, valid, sent = report.packets(p, d)
    assert rx["cut"].tolist() == [0, 0, 0.1, 0]
    assert valid.tolist() == [1, 2] and sent.tolist() == [0, 1]
    with pytest.raises(ValueError):
        report.packets(dict(p, packet_seq=x([0, 1, 4, 4])), d)


def test_hold_intervals_cross_deadline_without_a_new_write():
    rows = [
        dict(
            begin=k * 2_000_000,
            write=k * 2_000_000 + 500,
            applied_seq=0,
            stop=0,
            applied_age_us=0,
        )
        for k in range(4)
    ]
    rows[2].update(applied_seq=1, applied_age_us=2000)
    rows[3].update(write=72_000_000, stop=1)
    result = hold.intervals(rows)
    assert (
        result["over_age_ticks"] == 0
        and result["crossed_between"] == 1
        and result["over_age_ns"] == 10_000_000
    )
    assert hold.intervals(rows[:3])["over_age_ns"] == 0


@pytest.mark.skipif(
    sys.platform != "linux" or not shutil.which("g++"), reason="Linux C++20"
)
@pytest.mark.parametrize("double", [False, True])
def test_gate_and_projection(tmp_path, double):
    src = (ROOT / "tools/pivot_rt/reflex.hpp").read_text()
    (tmp_path / "reflex.hpp").write_text(confirm.variant(src) if double else src)
    (tmp_path / "gate.cpp").write_text(r"""
#include <cassert>
#include <random>
#include "reflex.hpp"
int main() {
    pivot::Gate gate;
    const std::array<float,2> a{.9f,.1f}, b{.1f,.85f};
    assert(gate.step(a,false,true)<0);
    assert(gate.step({.9f,.8f},true,true)<0);
    assert(gate.step(a,true,false)<0);
#if DOUBLE
    assert(gate.step(a,true,true)<0);
    assert(gate.step(b,true,true)<0);
    assert(gate.step({0.f,0.f},true,true)<0);
    assert(gate.step(a,true,true)<0);
#endif
    assert(gate.step(a,true,true)==0);
    for(int k=0;k<100;++k) assert(gate.step(a,true,true)<0);
    for(int k=0;k<2;++k) assert(gate.step({},true,true)<0);
#if DOUBLE
    assert(gate.step(b,true,true)<0);
#endif
    assert(gate.step(b,true,true)==1);
    std::mt19937 gen(512);
    std::uniform_real_distribution<float> u(-1,1);
    for(int i=0;i<4096;++i) {
        const float error=u(gen), v=8*u(gen);
        const float b=pivot::project(80,3,error,v,36,u(gen));
        assert(std::abs(b)<=.012f);
        for(float dt : {0.f,.020f}) {
            const float t=80*(error-dt*v)-3*v;
            assert(std::abs(t+80*b)<=std::max(32.4f,std::abs(t))+1e-4f);
        }
    }
}
""")
    subprocess.run(
        [
            "g++",
            "-std=c++20",
            "-O2",
            "-Werror",
            "-Wall",
            f"-DDOUBLE={int(double)}",
            "-I",
            ROOT / "cpp_deploy/include",
            "-I",
            ROOT / "tools/pivot_rt",
            tmp_path / "gate.cpp",
            "-o",
            tmp_path / "gate",
        ],
        check=True,
    )
    subprocess.run([tmp_path / "gate"], check=True)


def test_published_reproducibility():
    doc = ev.read(STUDY / "summary.json")
    assert (
        doc["protocol"]["cases"] == ev.matrix()
        and doc["protocol"]["screen"] == ev.SCREEN
    )
    assert (
        doc["scoring_sha256"]
        == sha256((ROOT / "tools/report_pivot.py").read_bytes()).hexdigest()
    )
    rows = view.records((STUDY / "scores.csv").read_bytes())
    stats = report.aggregate(rows[::-1])
    assert stats == doc["stats"]
    assert report.decide(stats) == {
        k: doc[k] for k in ("gates", "meets_screen", "promote")
    }
    assert not doc["promote"] and not doc["meets_screen"]
    assert hold.study(STUDY) == ev.read(STUDY / "hold.json")
    assert doc["audit"]["ticks"] == sum(r["ticks"] for r in rows)
    with pytest.raises(ValueError):
        report.aggregate(rows[:-1] + [rows[0]])


def test_confirmation_variant():
    base = view.records((STUDY / "scores.csv").read_bytes())
    prior = {
        (r["actor"], r["case"]): r for r in base if r["actor"].startswith("pivot_")
    }
    data = ev.read(STUDY / "confirm.json")
    path = ROOT / "tools/pivot_rt/reflex.hpp"
    assert (
        sha256(confirm.variant(path.read_text()).encode()).hexdigest()
        == data["gate_sha256"]
    )
    assert {(r["actor"], r["case"]) for r in data["episodes"]} == set(prior)
    for group, stats in data["stats"].items():
        rows = [r for r in data["episodes"] if r["group"] == group]
        pairs = [(r, prior[r["actor"], r["case"]]) for r in rows]
        assert report.subset(rows) == stats["double"]
        assert report.pair(pairs) == stats["change"]


def test_review_zip(tmp_path):
    files = {k: (STUDY / k).read_bytes() for k in view.FILES}
    for name, data in files.items():
        (tmp_path / name).write_bytes(data)
    dest = tmp_path / "review.zip"
    view.package(tmp_path, dest)
    with ZipFile(dest) as z:
        assert z.read("index.html") == (STUDY / "index.html").read_bytes()
        assert all(z.read(k) == v for k, v in files.items())
    with pytest.raises(ValueError):
        view.render({**files, "live.csv.gz": b"not the measurements"})
    doc = json.loads(files["summary.json"])
    doc["stats"]["primary"]["arms"]["pivot"]["passed"] += 1
    with pytest.raises(ValueError):
        view.render({**files, "summary.json": json.dumps(doc).encode()})
