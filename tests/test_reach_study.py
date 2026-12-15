"""Exercise Reach timing, matched geometry, adverse cases and review integrity."""

import json
from pathlib import Path

import numpy as np
import pytest

from tools import eval_reach as ev, reach_edge as edge, reach_priority as priority
from tools import reach_review as review, report_reach as rp


def read(name):
    return json.loads((ev.REVIEW / (name + ".json")).read_bytes())


def test_new_scenes_and_stress_pairing():
    main = ev.matrix()
    extra = priority.cases()
    assert not {c["course"] for c in main} & {c["course"] for c in extra}
    assert not {c["seed"] for c in main} & {c["seed"] for c in extra}
    for course in {c["course"] for c in extra}:
        group = [c for c in extra if c["course"] == course]
        assert {c["group"] for c in group} == set(priority.GROUPS)
        assert len({c["seed"] for c in group}) == 1
        for c in group:
            assert int(c["flags"][c["flags"].index("--seed") + 1]) == c["seed"]


@pytest.mark.parametrize(
    "onset,hit", [(49, False), (50, True), (80, True), (81, False)]
)
def test_early_window_never_skips_a_nearer_onset(onset, hit):
    d = dict(long_hit=np.array([1, -1]), long_eta=np.array([139, 0]))
    trial = dict(d=d, events=[[(61, 62)], [(onset, onset + 1), (85, 86)]])
    assert (edge.warnings(trial, "long_hit", 100, 160)[0]["onset"] is not None) == hit
    trial["events"][1] = [(3, 4), (55, 57)]
    assert edge.warnings(trial, "long_hit", 100, 160)[0]["onset"] is None


def test_warning_tie_uses_adaptive_and_requires_confirmation():
    a = np.array([-1, 1, -1])
    d = dict(
        adaptive=a,
        long_hit=np.array([-1, 0, -1]),
        early_l=np.array([0.94, 0.95, 0]),
        early_r=np.zeros(3),
        enabled=np.ones(3),
        near=np.ones(3),
        holding_backup=np.zeros(3),
        long_eta=np.array([0, 139, 0]),
        eta=np.array([0, 82, 0]),
        trigger=a.copy(),
        chosen_eta=np.array([0, 82, 0]),
        dz_mm=np.zeros(3),
    )
    assert not rp.triggers(d, "reach").any()
    with pytest.raises(ValueError, match="arbitration"):
        rp.triggers(dict(d, trigger=d["long_hit"]), "reach")
    d["early_l"][0] = 0.83
    with pytest.raises(ValueError, match="Invalid long"):
        rp.triggers(d, "reach")


def test_receipt_excludes_late_or_wrong_foot(monkeypatch):
    signals = dict(
        trigger=np.array([0, 1, 1, -1]),
        skip=np.array([0, 5, 0, 0]),
        adaptive=np.full(4, -1),
    )
    signals.update({k: np.zeros(4) for k in edge.MORE[2:]})

    def receipt(_, t, side):
        assert (t, side) == (2, 1)
        return dict(first_rx_ms=6)

    monkeypatch.setattr(edge, "control", receipt)
    assert edge.selected(dict(d=signals), 0, 3, 1)["lead_ms"] is None
    assert edge.selected(dict(d=signals), 0, 4, 1)["lead_ms"] == 2
    assert edge.selected(dict(d=signals), 1, 4, 0) is None


def test_physical_event_identity_and_missing_planes():
    e = read("edge")
    s = e["stats"]
    assert s["alerts"]["events"] == 220
    assert s["alerts"]["both"] == 65
    assert s["matched"] == 44
    assert s["pairs"]["reach_vs_tide"]["missing"] == 10
    assert s["pairs"]["reach_vs_track"]["receipt"] == dict(
        n=39, median_gain_ms=52.0, earlier=36, later=0, lost=1, gained=0
    )
    for r in edge.matched(e["rows"]):
        assert r["first"]["send"] <= r["pulse_ms"] < r["onset_ms"]
        for v in r["arms"].values():
            if v["trace"] is not None:
                assert v["trace"][-1] == v["section"]["edge_mm"]
            if v["control"] and v["control"]["lead_ms"]:
                assert (
                    v["control"]["first_rx_ms"] + v["control"]["lead_ms"]
                    == r["onset_ms"]
                )


def test_replication_keeps_regressions_and_controls():
    p = read("priority")
    assert p["repeated"] and p["criterion_met"] and not p["promote"]
    stats = priority.summarize(p["rows"])
    assert stats == p["stats"]
    assert (
        stats["scores"]["all"]["reserve"]["passed"]
        < stats["scores"]["all"]["tide"]["passed"]
    )
    assert (
        stats["scores"]["both"]["reach"]["fall"]
        == stats["scores"]["both"]["reserve"]["fall"]
        == 5
    )
    assert len(p["hashes"]) == 24
    for block, r in zip(p["hashes"], p["rows"], strict=True):
        assert block["case"] == r["case"] and block["seed"] == r["seed"]
        assert all(set(x) == set(ev.HASHES.values()) for x in block["arms"].values())
        if r["veto_ms"] is None:
            assert block["arms"]["reach"] == block["arms"]["reserve"]
    with pytest.raises(ValueError):
        priority.summarize(p["rows"][:-1])


def test_main_screen_and_offline_view():
    files = {k: (ev.REVIEW / k).read_bytes() for k in review.FILES}
    assert review.render(files) == (ev.REVIEW / "index.html").read_bytes()
    assert not read("summary")["meets_screen"]
    assert not read("summary")["gates"]["coverage"]
    with pytest.raises(ValueError):
        review.render(dict(files, **{"scores.csv": files["scores.csv"] + b"\n"}))
    assert Path("tools/reach_priority/reserve.inc").is_file()
