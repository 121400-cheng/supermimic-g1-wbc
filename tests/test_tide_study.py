"""Independent regressions for the frozen matched study and post hoc contrast."""

import json
from pathlib import Path

import numpy as np
import pytest

from tools import eval_tide as ev, report_tide as report, tide_review as page
from tools import tide_edge, tide_replay, tide_joint, tide_transfer, tide_capacity


def test_routes_and_pairing():
    cases = ev.matrix()
    assert len(cases) == 40 and len(ev.ACTORS) == 14
    old = ev.prior_stage.matrix()
    prev = {r["course"] for r in old}
    for c in cases:
        assert (c["course"] in prev) == (c["group"] == "regression")
    gaps = [r for r in cases if r["group"] in ev.GROUPS[:6]]
    assert len({r["course"] for r in gaps}) == 5
    for c in gaps:
        group = [r for r in gaps if r["course"] == c["course"]]
        assert len({r["group"] for r in group}) == 6
        assert len({r["seed"] for r in group}) == 1


def test_missing_plane_is_not_zero_and_joint_not_independent():
    def item(a, b):
        return dict(onset_ms=1580, arms=dict(span=dict(trace=a), tide=dict(trace=b)))

    p = [None] * 15
    rows = [
        item(p + [-1.0], p + [2.0]),
        item(p + [-35.0], p + [None]),
        item([None] * 16, [3.0] * 16),
    ]
    assert tide_edge.trace_stats(rows, "span", "tide") == dict(
        observed=1, all_16=0, shared_ticks=1, below_ms=[2, 0], median_min_gain_mm=3.0
    )
    rows[0]["arms"]["span"]["trace"].pop()
    with pytest.raises(ValueError):
        tide_edge.trace_stats(rows, "span", "tide")


def test_forecast_time_and_censoring(tmp_path):
    poses = np.zeros((70, 37))
    poses[:, 3] = 0.75 - 0.0002 * np.arange(len(poses))
    f = tmp_path / "obs.csv"
    f.write_text("tick,adaptive,eta,deck,old_dz_mm,dz_mm\n0,0,70.5,-0.75,-3,-7\n")
    r = dict(
        case="x",
        seed="s1",
        group="test",
        pulse_ms=0,
        onset_ms=82,
        foot=0,
        arms={
            "span": {"control": {"skip": 0}},
            "relay": {
                "section": {"edge_mm": -4.0},
                "contact": {
                    "deepest": {"below_top_mm": 1, "contact_mm": [0.0, 0.0, -1.0]}
                },
            },
        },
    )
    x = tide_transfer.sample(r, poses, f)
    assert x["target_mm"] == pytest.approx(-7.05)
    assert x["pre_dz_mm"] == pytest.approx(-8)
    assert x["frozen_edge_mm"] == pytest.approx(4.0)
    s = tide_transfer.stats([x])
    assert s["tide"]["recovered"] == 1 and s["future"]["recovered"] == 0
    with pytest.raises(ValueError):
        tide_transfer.sample(r, poses[:40], f)
    r["foot"] = 1
    with pytest.raises(ValueError):
        tide_transfer.sample(r, poses, f)


def test_joint_labels_are_future_only():
    x = np.ones((100, 116))
    q = np.repeat(np.arange(101)[:, None], 12, axis=1)
    y = tide_joint.target(q, x, np.array([1, 88]))
    assert y.shape == (2, 7, 12) and y[0, 0, 0] == 12
    assert y[1, 0, 0] == 99 and np.isnan(y[1, 1:]).all()
    t = tide_replay.patch("sweep.hpp", Path("tools/tide_rt/sweep.hpp").read_text())
    assert t.count("tide::pose::predict(z.input,t)") == 1
    with pytest.raises(ValueError):
        tide_replay.patch("sweep.hpp", t)


def test_control_contract_slew_and_ablation():
    d = {
        k: np.array([float(v)])
        for k, v in dict(
            trigger=1,
            adaptive=1,
            dz_mm=-15,
            old_dz_mm=-8,
            segments=8,
            shortfall=3,
            bound_mm=-3,
            second=0.018,
            skip=0,
        ).items()
    }
    assert report.extra(d, "tide").all()
    for k, v in dict(
        segments=9, second=0.019, dz_mm=-90.1, shortfall=4, old_dz_mm=45.1
    ).items():
        with pytest.raises(ValueError):
            report.extra({**d, k: np.array([v])}, "tide")
    with pytest.raises(ValueError):
        report.extra(d, "heave")


def test_screen_uses_event_and_task():
    summary = ev.read(ev.REVIEW / "summary.json")
    edge = ev.read(ev.REVIEW / "edge.json")
    assert summary["audit"]["episodes"] == 560
    assert not summary["meets_screen"] and not summary["promote"]
    assert summary["gates"]["forecasts"] and not summary["gates"]["sustained"]
    assert summary["stats"]["nongap"]["pairs"]["tide_vs_span"]["identical"] == 12
    rows = ev.read(ev.REVIEW / "capacity.json")["rows"]
    with pytest.raises(ValueError):
        tide_capacity.summarize(rows + rows[:1])
    assert edge["stats"]["height"]["tide"]["recovered"] == len(rows)


@pytest.fixture(scope="module")
def bundle():
    return {k: (ev.REVIEW / k).read_bytes() for k in page.FILES}


def test_export(bundle):
    assert page.render(bundle) == (ev.REVIEW / "index.html").read_bytes()


@pytest.mark.parametrize(
    "file", ["scores.csv", "comparison.gif", "joint.json", "edge.json", "pose.json"]
)
def test_stale_attachment(bundle, file):
    with pytest.raises(ValueError):
        page.render({**bundle, file: bundle[file] + b" "})


def test_changed_hold(bundle):
    hold = json.loads(bundle["hold.json"])
    hold["summary"]["all"]["120"]["modes"]["tide"]["survived"] = 24
    with pytest.raises(ValueError, match="fixture"):
        page.render({**bundle, "hold.json": json.dumps(hold).encode()})
