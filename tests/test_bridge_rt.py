"""Bridge regression independent of archived MuJoCo scene paths."""

import csv
import io
import json
import shutil
import subprocess

import numpy as np
import pytest

from tools import bridge_review as br
from tools.eval_bridge import replay_choice, CENTRE


def test_age_feedback_prefix():
    t = 85
    age = np.full(100, 8)
    seq = np.arange(1, 101) - 4
    assert replay_choice("brtrim", age, seq, t) == ([8, 8, 0, 0, 8], (6, 1, 0))
    age[t - 3 :] = -1
    seq[t - 3 :] = 0
    assert replay_choice("brtrim", age, seq, t)[1] == (6, 1, 0)
    age[t - 4] = 7
    assert replay_choice("brtrim", age, seq, t)[1] == (0, 0, 0)
    assert replay_choice("brtrim", age, seq, 19)[1] == (0, 0, 0)


@pytest.mark.skipif(not shutil.which("g++"), reason="Native feedback state machine")
def test_delayed_ring_invalid_stale_future_or_reordered(tmp_path):
    source = tmp_path / "feedback.cpp"
    source.write_text(
        r"""
#include "bridge_tail/tail.hpp"
#include <cassert>
int main() {
    using namespace bridge;
    History store;
    for(int t=0;t<255;t++){
        if(t>30){
            auto s=store.read(t);
            assert(s.valid() && s.lo==8 && s.hi==8 && !s.holds);
            assert(choose(Mode::trim,s).lead==6);
        }
        store.receive(t,t>=4?t-3:0,t>=4?8:-1);
    }
    // Corrupting the three unseen reports has no immediate effect.
    for(int i=252;i<255;++i)store.receive(i,0,-1);
    assert(store.read(255).valid() && !store.read(256).valid());
    store.reset();
    assert(!store.read(255).valid());
    int trace[]={12,12,14,12,10,12,14,8,8,8,10,12,12,14,16,14,16};
    for(int i=0;i<17;i++)store.receive(814+i,815+i-trace[i]/2,trace[i]);
    auto s=store.read(834);
    assert(s.lo==8 && s.hi==16 && s.holds==8 && s.recent==3 && s.last==16);
    assert(choose(Mode::trim,s).lead==0 && choose(Mode::trim,s).feedback);
    assert(choose(Mode::worker,s).lead==0 && choose(Mode::mixed,s).alternate);
    assert(choose(Mode::cap,s).lead==4 && !choose(Mode::both,s).feedback);
    assert(conditional(s).lead==0 && conditional(s).feedback);
    assert(conditional({8,16,8,1,16}).lead==6);
    assert(conditional({4,12,8,3,12}).lead==6);
    assert(!conditional({}).feedback);
    store.receive(830,831-12,24);
    assert(!store.read(834).valid()); // valid age, backwards sequence
    store.receive(830,831,0);
    assert(store.read(834).valid());
    store.receive(830,832,0);
    assert(!store.read(834).valid());
    store.receive(830,831-13,26);
    assert(!store.read(834).valid());
}
""",
        encoding="utf8",
    )
    exe = tmp_path / "ring"
    subprocess.run(
        [
            "g++",
            "-std=c++20",
            "-O2",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-Itools",
            source,
            "-o",
            exe,
        ],
        check=True,
        timeout=60,
    )
    subprocess.run([exe], check=True, timeout=10)


def test_controls_and_counterexample():
    fresh = br.read("fresh")
    cohort = br.group(fresh["rows"])
    for a in ("pulse", "brtrim", "brdrive", "brmix", "bridge"):
        for k, r in cohort[a].items():
            if r["group"] in ("fixed", "primary", "dynamic"):
                assert all(r[f] == cohort["pulse"][k][f] for f in br.PHYSICAL)
    hit = br.group(br.read("repeat")["rows"])
    k = CENTRE + "/s1"
    pulse, trim = hit["pulse"][k], hit["brtrim"][k]
    assert pulse["fall"] and not pulse["passed"] and trim["passed"] and not trim["fall"]
    assert (
        pulse["requests"][0]["ack"] == trim["requests"][0]["ack"] == [8, 16, 8, 3, 16]
    )
    assert pulse["wall_ms"] == trim["wall_ms"]
    assert trim["delta_ms"][0] < trim["delta_ms"][1] < trim["delta_ms"][2]
    assert trim["windows"][1]["impulse_ns"][0] > pulse["windows"][1]["impulse_ns"][0]
    s = br.compare(cohort["pulse"], cohort["brtrim"])
    assert s["new_fall"] and s["avoided_fall"] and not s["screen"]


def test_no_partial_or_changed_panels():
    d = br.read("fresh")
    with pytest.raises(ValueError, match="Duplicate"):
        br.group(d["rows"] + [d["rows"][0]])
    with pytest.raises(ValueError, match="Unpaired"):
        br.group(d["rows"][1:])
    d["protocol"]["cases"][0]["seed"] += 1
    with pytest.raises(ValueError, match="Changed protocol"):
        br.verify_panel("fresh", d)


def test_contact_replay_on_new_geometries():
    study = br.read("transfer")
    assert study["shadow_only"] and study["episodes"] == 140
    m = study["metrics"]
    assert m["complete"] == 216 and m["plans"] == 218
    scores = m["all"]
    a, b = scores["pulse_fixed"], scores["bus_10_strict"]
    assert (
        b["ticks"]["misses"] < a["ticks"]["misses"]
        and b["ticks"]["false_alerts"] < a["ticks"]["false_alerts"]
    )
    assert b["events"]["alerted_before_onset"] > a["events"]["alerted_before_onset"]
    for name in ("pulse_fixed", "bus_10_strict", "instrument_10_strict"):
        for k in ("hits", "misses", "false_alerts"):
            assert (
                sum(group[name]["ticks"][k] for group in m["by_route"].values())
                == scores[name]["ticks"][k]
            )


def test_public_reconstruction():
    result = br.generate()
    for file, data in result.items():
        assert (br.OUT / file).read_bytes() == data
    doc = json.loads(result["summary.json"])
    rows = list(csv.DictReader(io.StringIO(result["scores.csv"].decode())))
    assert len(rows) == doc["logical_trials"] == 1684
    assert not doc["default_enabled"]
    assert len({(r["suite"], r["case"], r["actor"]) for r in rows}) == len(rows)
    assert len(br.read("wall")["rows"]) == doc["wall_trials"] == 10


def test_conditional_holdout_and_replay():
    arms = br.group(br.read("conditional")["rows"])
    scores = br.compare(arms["pulse"], arms["brtail"])
    assert scores["n"] == 30 and scores["changed"] == 3
    assert not scores["lost"] and not scores["new_fall"]
    assert scores["jump_delta"] == -4
    assert not br.compare(arms["defer"], arms["brtail"])["screen"]
    k, sample = next((k, r) for k, r in arms["brtail"].items() if r["requests"])
    sample["requests"][0]["lead"] = 4
    with pytest.raises(ValueError, match="Inconsistent lead"):
        br.verify_tail(sample, arms["pulse"][k])


def test_same_first_feedback_opposite_outcomes():
    doc = br.read("phase")
    arms = br.group(doc["rows"])
    a = CENTRE + "/s1"
    b = "gap250_offset99_v82_jitter/s1"
    assert arms["brtail"][a]["requests"][0] == arms["brtail"][b]["requests"][0]
    assert arms["pulse"][a]["fall"] and arms["brtail"][a]["passed"]
    assert arms["pulse"][b]["passed"] and arms["brtail"][b]["fall"]
    assert br.phase_stats(doc)["totals"]["brfirst"]["n"] == 32
    arms["brfirst"][a]["requests"][0]["lead"] = 6
    with pytest.raises(ValueError, match="Phase lead"):
        br.phase_stats(doc)


def test_new_seeds_are_paired_across_widths():
    doc = br.read("jitter")
    phase = br.read("phase")
    stats = br.jitter_stats(doc, phase)
    assert stats["overall"]["totals"]["pulse"]["n"] == 24
    assert all(s["totals"]["brlater"]["n"] == 12 for s in stats["groups"].values())
    doc["rows"].pop()
    with pytest.raises(ValueError, match="Unpaired"):
        br.jitter_stats(doc, phase)
