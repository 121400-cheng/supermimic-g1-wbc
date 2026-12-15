"""Sender latch boundaries, support censoring, factorial and review coverage."""

import copy
import shutil
import subprocess

import numpy as np
import pytest

from tools import eval_tempo as ev, tempo_contact as contact, tempo_dose as dose


def test_choice_boundaries(tmp_path):
    if not shutil.which("g++"):
        pytest.skip("C++20 unavailable")
    src = tmp_path / "choice.cpp"
    src.write_text(
        """
#include "tools/tempo_rt/decision.hpp"
#include <cassert>
struct Point{double slow,support,risk,vx_mps;};
int main(){
    tempo::Choice choice;
    choice.start(true,true,-1,-60,0,0);
    assert(choice.hold && !choice.limited && choice.number==1);
    choice.start(true,true,-2,70,.4,.8);
    assert(!choice.hold && choice.limited && choice.number==2);
    choice={}; choice.start(true,false,0,80,.5,.8); assert(!choice.hold);
    choice={}; choice.start(false,true,-1,70,.3,.9); assert(!choice.hold && choice.limited);
    choice={}; choice.start(true,false,-1,59,.24,.19); assert(choice.hold);
    choice={}; choice.start(true,false,-1,59,.23,.20); assert(choice.hold);
    choice={}; choice.start(true,false,-1,59,.23,.19); assert(!choice.hold);
    const Point safe{.1,1,0,.8}, slow{.9,.0,1,.4}, stable{.9,1,0,.8};
    assert(tempo::cost(safe,slow)==0 && tempo::cost(slow,safe)==0);
    assert(tempo::cost(slow,slow)==1 && tempo::cost(stable,stable)==0);
}""",
        encoding="ascii",
    )
    exe = tmp_path / "choice.exe"
    subprocess.run(
        ["g++", "-std=c++20", "-Wall", "-Werror", "-I.", src, "-o", exe], check=True
    )
    subprocess.run([exe], check=True)


def test_strict_opposite_touch():
    force = np.full(311, 40.0)
    assert contact.transfer(force, None) is None
    assert contact.transfer(force, 11) is None
    assert contact.transfer(force, 10) == 0
    force[251:259] = 0
    assert contact.transfer(force, 10) == 498
    force[:] = 0
    force[306:] = 40
    assert contact.transfer(force, 10) == 592
    force[306] = 39.99
    assert contact.transfer(force, 10) == 0


def test_bypass_latched():
    d = {k: np.zeros(5) for k in contact.DIAG}
    d["trigger"][:] = [0, -1, -1, -1, 1]
    d["gate"][:] = 1
    d["ordinal"][:] = [1, 1, 1, 0, 2]
    d["stage"][:] = [1, 2, 3, 0, 1]
    d["elapsed"][:] = [0, 80, 160, 0, 0]
    d["fore_mm"][0] = -1
    d["drift_mm"][0] = 61
    d["held"][:3] = 1
    d["compensated"][4] = d["constrained"][4] = 1
    assert sum(contact.validate(d, "tempo")) == 2
    d["held"][1] = 0
    with pytest.raises((AssertionError, ValueError, RuntimeError), match="Unlatched"):
        contact.validate(d, "tempo")


def test_dose_selection():
    rows = [
        dict(
            arm=a,
            case=c,
            seed="s1",
            held=1,
            stop=False,
            fall=a == "mix0",
            passed=a in ("mix0", "mix4"),
            max_lateral_m=0.1,
        )
        for a in dose.GRID
        for c in dose.CAL
    ]
    assert dose.rank(rows) == "mix4"
    with pytest.raises((AssertionError, ValueError, RuntimeError)):
        dose.rank(rows[:-1])


def test_sealed_scores():
    if not contact.OUT.exists():
        pytest.skip("Run native study and motion reducer first")
    data = ev.read(contact.OUT)
    matrix = ev.read(
        ev.REVIEW / "summary.json"
        if (ev.REVIEW / "summary.json").exists()
        else ev.ROOT / "matrix.json"
    )
    plan = matrix["protocol"]
    assert ev.SCREEN == plan["screen"] and list(ev.ARMS) == plan["arms"]
    cases = plan["cases"]
    assert len({c["course"] for c in cases if c["group"] in ev.GROUPS}) == 5
    stats = contact.aggregate(data["rows"], cases)
    assert stats == data["stats"]
    for a in ev.SCREEN["candidates"]:
        assert contact.decide(data["rows"], stats, a) == data["gates"][a]
    assert not data["promote"]
    corrupt = copy.deepcopy(data["rows"])
    corrupt[0]["arms"]["tempo"]["held"] = 2
    with pytest.raises(
        (AssertionError, ValueError, RuntimeError), match="Trial mismatch"
    ):
        contact.aggregate(corrupt, cases)


def test_review_integrity():
    from tools import tempo_review as review

    if not (ev.REVIEW / "index.html").exists():
        pytest.skip("Review not exported")
    files = {
        name: (ev.REVIEW / name).read_bytes()
        for name in (*review.EXTRA, *review.INPUTS)
    }
    assert review.render(files) == (ev.REVIEW / "index.html").read_bytes()
    files["scores.csv"] += b"tamper"
    with pytest.raises(
        (AssertionError, ValueError, RuntimeError), match="Review contents changed"
    ):
        review.render(files)
