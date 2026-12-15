"""Reconstruct the Foresight screen and exercise independent event and delay boundaries."""

import json
import shutil
import subprocess
import sys
from zipfile import ZipFile
from pathlib import Path

import numpy as np
import pytest

from tools import eval_foresight as ev
from tools import foresight_review as view
from tools import report_foresight as score
from tools.foresight_link import reconstruct


def test_route_and_delay_split():
    cases = ev.matrix()
    assert len(cases) == 41
    used = set(sum(ev.read(ev.REVIEW / "fit.json")["splits"].values(), []))
    assert not {c["course"] for c in cases if c["group"] != "regression"} & used
    for width, offset, _ in ev.ROUTES:
        rows = {
            c["group"]: c for c in cases if c["course"] == f"gap{width}_offset{offset}"
        }
        assert len(rows) == 6 and len({r["seed"] for r in rows.values()}) == 1
        assert rows["clean"]["budget_ms"] == 0
        j = rows["jitter"]
        assert (
            j["budget_ms"] == 8
            and j["flags"][j["flags"].index("--actuator-ms") + 1] == "12"
        )
        assert j["flags"][j["flags"].index("--jitter-ms") + 1] == "4"
        assert (
            rows["dynamic"]["flags"]
            == rows["primary"]["flags"]
            == rows["both"]["flags"]
        )


def test_onsets_with_missing_first_packet_and_inclusive_leads():
    t = np.arange(140)
    wall = np.zeros((len(t), 2), bool)
    wall[[19, 22, 42], 0] = True
    wall[67, 1] = True
    wall[139, 0] = True
    pulse = np.full(len(t), -1)
    pulse[[0, 60, 120]] = [0, 1, 0]
    moved = np.zeros(len(t), bool)
    moved[[6, 67, 124]] = True
    good = np.r_[5:140]
    src = good - 4
    src[good == 64] = 59
    x, events = score.evaluate(wall, pulse, good, src, moved)
    assert x["predicted"] == 3 and x["brief"] == 2 and x["brief_hit"] == 2
    assert x["dropped_alerts"] == 2 and x["slack"] == 1 and x["early_moves"] == 2
    assert events[0]["span_ms"] == 48 and events[0]["move_ms"] == 12
    assert x["lead_16"] == 1 and x["lead_40"] == 2
    pulse[4] = 0
    with pytest.raises(ValueError, match="Refractory"):
        score.evaluate(wall, pulse, good, src, moved)


def test_forecast_rejects_wrong_side_and_off_window():
    n = 60
    t = np.arange(n)
    for lead, side, expected in (
        (7, 0, 0),
        (8, 0, 1),
        (20, 0, 1),
        (21, 0, 0),
        (11, 1, 0),
    ):
        wall = np.zeros((n, 2), bool)
        wall[lead - 1, 0] = True
        pulse = np.full(n, -1)
        pulse[0] = side
        x, _ = score.evaluate(wall, pulse, t, t, t > 0)
        assert x["predicted"] == expected


def test_age_telemetry_has_three_tick_latency_and_is_bounded():
    a = np.array([16.0, 8, 12, 50, 0, 100, 6, 2, 4])
    q = np.ones(len(a), bool)
    q[0] = False
    out = reconstruct(a, q)
    assert list(out[:5]) == [8.0] * 5 and out[5] == 8.5 and out[6] == 8.5 + 0.125 * 11.5
    for k in range(len(a)):
        copy = a.copy()
        copy[k:] = 0
        assert np.array_equal(out[: k + 3], reconstruct(copy, q)[: k + 3])


@pytest.mark.skipif(
    sys.platform != "linux" or not shutil.which("g++"), reason="Linux C++20"
)
def test_clearance_advance_and_guards(tmp_path):
    cpp = tmp_path / "check.cpp"
    root = Path(__file__).resolve().parents[1]
    cpp.write_text(
        r"""
#include "anticipate.hpp"
#include <cassert>
int main() {
    foresight::Clearance a,b;
    for(int k=0;k<=30;++k) {
        const auto x=a.step(k?-1:1,true,8);
        const auto y=b.step(k?-1:0,true,0);
        assert(x[3]==0 && y[9]==0);
        assert(x[9]>=0.f && x[9]<=.006f && x[6]<=0 && x[10]<=0);
        if(k==6) assert(x[9]==.006f && y[3]<x[9]);
        if(k>=26) assert(x[9]==0);
    }
    a.step(0,true,8);
    assert(a.step(-1,false,8)[3]==0 && a.step(-1,true,8)[3]==0);
    for(auto n:{"bad@8","foresight","predict@12"}) {
        try { foresight::Control bad(n); return 1; }catch(const std::invalid_argument&){}
    }
    foresight::Control ctl("combined@8");
    supermimic::G1RealtimeController::Config cfg{};
    supermimic::G1LowState s{};
    supermimic::G1LowCmd cmd{};
    std::array<float,999> x{};
    x[997]=.12f; x[998]=.25f; x[930]=.75f;
    cmd.policy_seq=1;
    s.projected_gravity[2]=-1;
    for(int k=0;k<100;++k){
        s.timestamp_us=k*2000;
        cmd.estop_active=k<50;
        auto e=ctl.step(s,cmd,cfg,x,k,0,true);
        assert(!e.enabled && e.bias==0 && !e.lead && !e.residual && !e.lift);
    }
}
""",
        encoding="utf8",
    )
    subprocess.run(
        [
            "g++",
            "-std=c++20",
            "-Wall",
            "-Werror",
            "-O2",
            "-I",
            root / "tools/foresight_rt",
            "-I",
            root / "cpp_deploy/include",
            cpp,
            "-o",
            tmp_path / "test",
        ],
        check=True,
    )
    subprocess.run([tmp_path / "test"], check=True)


def test_rollup_controls_and_counterexamples():
    rows = view.records((ev.REVIEW / "scores.csv").read_bytes())
    s = ev.read(ev.REVIEW / "summary.json")
    assert score.aggregate(rows[::-1]) == s["stats"]
    assert all(v == s[k] for k, v in score.decide(s["stats"]).items())
    assert not s["meets_screen"] and not s["promote"]
    with pytest.raises(ValueError, match="Incomplete"):
        score.aggregate(rows[:-1])
    with pytest.raises(ValueError, match="Invalid"):
        score.aggregate([dict(rows[0], alerts=-1)] + rows[1:])
    pairs = s["stats"]["clean"]["pairs"]
    assert pairs["compensate_vs_relay"]["identical"] == 10
    assert pairs["foresight_vs_combined"]["identical"] == 10
    assert pairs["combined_vs_predict"]["identical"] == 10
    assert s["stats"]["nongap"]["pairs"]["foresight_vs_relay"]["identical"] == 12
    tr = ev.read(ev.REVIEW / "trace.json")
    for part in tr["data"].values():
        assert len(part["rows"]) == 82
        assert all(
            r["unchanged"] or r["first_pose_difference_ms"] > r["first_component_rx_ms"]
            for r in part["rows"]
        )


def test_offline_package_and_negative_controls(tmp_path):
    files = {k: (ev.REVIEW / k).read_bytes() for k in view.FILES}
    page = (ev.REVIEW / "index.html").read_bytes()
    assert page == view.render(files)
    for k in ("scores.csv", "events.json", "fit.json", "comparison.gif", "toe.json"):
        with pytest.raises(ValueError):
            view.render({**files, k: files[k] + b" "})
    doc = json.loads(files["link.json"])
    doc["stats"]["combined"]["ack"]["passed"] += 1
    with pytest.raises(ValueError, match="Link totals"):
        view.render({**files, "link.json": json.dumps(doc).encode()})
    for k, data in files.items():
        (tmp_path / k).write_bytes(data)
    dest = tmp_path / "copy.zip"
    view.package(tmp_path, dest)
    with ZipFile(dest) as zipfile:
        assert zipfile.testzip() is None and zipfile.read("index.html") == page
    assert (
        view.digest(dest.read_bytes())
        == dest.with_suffix(".zip.sha256").read_text().split()[0]
    )


def test_toe_comparison_is_paired_at_first_alert_only():
    import statistics

    toe = ev.read(ev.REVIEW / "toe.json")
    rise = ev.read(ev.REVIEW / "rise.json")
    original = {(r["actor"][-2:], r["case"]): r for r in toe["rows"]}
    n = 0
    for x in rise["rows"]:
        r = original.get((x["actor"][-2:], x["case"]))
        if r is None or r["baseline_onset_ms"] is None:
            assert x["base_mm"] is None and x["early_mm"] is None
            continue
        assert 16 <= r["baseline_onset_ms"] - r["pulse_ms"] <= 40
        assert r["before"][0] == x["base_mm"]
        n += 1
    assert n == toe["stats"]["matched"]["n"] == 36
    assert (
        statistics.median(
            r["base_mm"] for r in rise["rows"] if r["base_mm"] is not None
        )
        == rise["stats"]["all"]["median_base_mm"]
    )
