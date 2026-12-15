"""Independent reproduction, clock edge cases and handoff invariants for Cadence."""

from pathlib import Path
from zipfile import ZipFile
import json
import shutil
import subprocess
import sys

import numpy as np
import pytest

from tools import cadence_budget as budget
from tools import cadence_review as view
from tools import eval_cadence as ev
from tools import report_cadence as report


def test_factorial_design_and_held_routes():
    cases = ev.matrix()
    assert len(cases) == len({r["case"] for r in cases}) == 41
    assert set(r["case"] for r in cases if r["group"] == "regression") == set(ev.BACK)
    for w, o, v in ev.ROUTES:
        rows = [r for r in cases if r["course"] == f"gap{w}_offset{o}"]
        assert len(rows) == 6 and len({r["seed"] for r in rows}) == 1
        assert all(r["speed_cm_s"] == v for r in rows)
        matched = [
            r for r in rows if r["profile"] == "combined" and not r.get("stress")
        ]
        assert len(matched) == 4
        assert len({tuple(r["flags"]) for r in matched}) == 1
        assert {r["group"] for r in matched if r["dynamic"]} == {"dynamic", "both"}


def test_contact_gaps_terminal_and_short_spans():
    walls = np.zeros((80, 2), bool)
    walls[[2, 6, 26, 47, 52, 79], 0] = True
    walls[[2, 6, 27], 1] = True
    pulses = np.full(80, -1)
    pulses[2] = 1
    pulses[7] = 1
    pulses[28] = 0
    # 3 to 27 spans a long event even with holes. 48 to 53 is six samples.
    # The final left contact has no subsequent control tick.
    assert report.short_events(walls, pulses) == (3, 1)
    pulses[28] = 1
    assert report.short_events(walls, pulses) == (3, 2)


def test_budget_separates_prediction_receipt_and_gaps():
    n = 98  # final contact is 21 ticks after the last sample in the prior event
    t = np.arange(n)
    walls = np.zeros((n, 2), bool)
    walls[[10, 11, 12, 13, 14, 37, 43, 68, 69, 70, 71, 72, 73, 74, 75, 76, 97], 0] = (
        True
    )
    pulses = np.full(n, -1)
    pulses[[11, 38, 73]] = 0
    scores = np.column_stack((np.ones(n), np.zeros(n)))
    events = list(
        budget.windows(
            walls,
            np.maximum(t - 4, 0),
            np.minimum(t + 4, n),
            scores,
            scores,
            dict(raw=pulses),
        )
    )
    short, gap, long, last = events
    assert short["span_ms"] == 10 and short["at_send"] and not short["at_receive"]
    assert short["raw_delivery"] and not short["raw_aligned"]
    assert not gap["at_send"] and not gap["raw_delivery"]
    assert long["raw_aligned"] and long["at_receive"]
    assert not last["at_send"] and not last["at_receive"]
    with pytest.raises((ValueError, RuntimeError), match="Invalid timing"):
        list(budget.windows(walls, t + 1, t, scores, scores, {}))


def test_rebuild_panel_and_strict_budget():
    rows = view.records((ev.REVIEW / "scores.csv").read_bytes())
    data = ev.read(ev.REVIEW / "summary.json")
    assert report.aggregate(rows[::-1]) == data["stats"]
    assert sum(r["ticks"] for r in rows) == data["audit"]["ticks"]
    assert report.decide(data["stats"]) == {
        k: data[k] for k in ("gates", "meets_screen", "promote")
    }
    assert not data["meets_screen"] and not data["promote"]
    assert (
        sum(
            r["overlap_ms"]
            for r in rows
            if r["actor"].startswith(("cadence_", "stagger_"))
        )
        == 0
    )
    assert sum(r["dynamic_clipped"] for r in rows) == 6268
    assert all(
        r["thermal_clipped"] + r["speed_clipped"]
        >= r["dynamic_clipped"]
        >= max(r["thermal_clipped"], r["speed_clipped"])
        for r in rows
    )
    for damaged in (
        rows[1:],
        rows[1:] + [rows[1]],
        [dict(rows[0], active_ms=-1)] + rows[1:],
    ):
        with pytest.raises((ValueError, RuntimeError)):
            report.aggregate(damaged)
    timing = ev.read(budget.REPORT)
    assert timing["stats"]["delayed"]["short"]["at_receive"] == 0
    assert timing["stats"]["all"]["short"]["n"] == 24
    assert timing["stats"]["all"]["all"]["filtered_aligned"] == 21
    if (ev.ROOT.parent / "audit.json").exists():
        assert budget.build() == timing


@pytest.mark.skipif(
    sys.platform != "linux" or not shutil.which("g++"), reason="Linux C++20"
)
def test_native_handoff_edges(tmp_path):
    root = Path(__file__).resolve().parents[1]
    source = tmp_path / "handoff.cpp"
    source.write_text(
        r"""
#include "response.hpp"
#include <cassert>

int main() {
    cadence::Handoff h;
    for(int side:{0,1}) {
        for(int k=0;k<34;++k) {
            const auto o=h.step(k ? -1 : side,true,false);
            assert(o.pending && o.begin_preview<0 && o.unload==(k ? -1 : side));
        }
        const auto launch=h.step(-1,true,false);
        assert(!launch.pending && launch.begin_preview==side && launch.unload<0);
        const auto lock=h.step(1-side,true,true);
        assert(lock.protected_preview && lock.unload<0 && !lock.pending);
        assert(h.step(side,true,false).pending);
        assert(!h.step(side,false,false).pending);
        for(int k=0;k<36;++k) assert(h.step(-1,true,false).begin_preview<0);
    }
    try { cadence::Response broken("unexpected"); return 2; }
    catch (const std::invalid_argument&) {}
    cadence::Response controller("cadence");
    supermimic::G1RealtimeController::Config cfg{};
    supermimic::G1LowState s{};
    supermimic::G1LowCmd cmd{};
    cmd.estop_active=true;
    cmd.policy_seq=2;
    std::array<float,999> x{};
    x[930]=.7f;
    s.projected_gravity[2]=-1.f;
    for(int k=0;k<100;++k) {
        auto e=controller.step(s,cmd,cfg,x,k,true);
        assert(!e.pending && !e.suppressed && e.handoff<0 && e.gain_cut==0 && e.bias==0);
    }
}
""",
        encoding="utf8",
    )
    exe = tmp_path / "handoff"
    subprocess.run(
        [
            "g++",
            "-std=c++20",
            "-Wall",
            "-Werror",
            "-O2",
            "-I",
            root / "cpp_deploy/include",
            "-I",
            root / "tools/cadence_rt",
            source,
            "-o",
            exe,
        ],
        check=True,
    )
    subprocess.run([exe], check=True)


def test_portable_review_and_tamper_detection(tmp_path):
    files = {name: (ev.REVIEW / name).read_bytes() for name in view.FILES}
    html = (ev.REVIEW / "index.html").read_bytes()
    assert view.render(files) == html
    for name in ("scores.csv", "comparison.gif", "fit.json"):
        with pytest.raises(ValueError):
            view.render({**files, name: files[name] + b" "})
    bad = json.loads(files["summary.json"])
    bad["stats"]["primary"]["arms"]["cadence"]["passed"] += 1
    with pytest.raises(ValueError, match="Changed decision"):
        view.render({**files, "summary.json": json.dumps(bad).encode()})
    folder = tmp_path / "review"
    folder.mkdir()
    for k, v in files.items():
        (folder / k).write_bytes(v)
    bundle = tmp_path / "review.zip"
    view.package(folder, bundle)
    with ZipFile(bundle) as z:
        assert z.read("index.html") == html
        assert len(z.namelist()) == len(view.FILES) + 1
    assert bundle.with_suffix(".zip.sha256").read_text().split()[0] == view.digest(
        bundle.read_bytes()
    )
