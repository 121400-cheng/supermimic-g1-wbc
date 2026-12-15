"""Timing conventions and frozen evidence for the first intervention difference."""

import json
from pathlib import Path

import numpy as np
import pytest

from tools import cadence_trace as tr


def arm():
    return dict(
        pose=np.zeros((5, 37)),
        received=np.zeros((4, 2)),
        source=np.array([-1, 0, 1, 2]),
        sensor=np.arange(4) * 2000,
        wall_ms=4,
        result={"passed": False, "clean_pass": False},
    )


@pytest.mark.parametrize(
    ("wall", "relation"),
    [(6, "before"), (4, "same_time"), (2, "after"), (None, "never_wall")],
)
def test_receive_before_integration(wall, relation):
    a, b = arm(), arm()
    a["wall_ms"] = b["wall_ms"] = wall
    b["received"][2, 1] = 0.001
    b["pose"][3, 1] = 0.2
    r = tr.compare(a, b)
    assert r["relation"] == relation
    assert r["new"]["send_ms"] == 2
    assert r["first_rx_difference_ms"] == 4
    assert r["first_pose_difference_ms"] == 6
    assert r["pose_prefix_equal"]
    b["pose"][2, 1] = 0.1
    assert not tr.compare(a, b)["pose_prefix_equal"]


def test_unobserved_pose_change():
    a, b = arm(), arm()
    b["pose"][-1, 1] = 0.01
    r = tr.compare(a, b)
    assert r["relation"] == "no_difference"
    assert not r["pose_prefix_equal"]


def test_digest_guard(tmp_path):
    p = tmp_path / "data"
    p.write_bytes(b"changed")
    with pytest.raises(ValueError, match="SHA256 mismatch"):
        tr.checked(p, tr.SUMMARY)


def test_frozen_evidence():
    d = json.loads(tr.OUT.read_bytes())
    tr.checked(Path(tr.__file__), d["script_sha256"])
    assert d["summary_sha256"] == tr.SUMMARY
    assert d["highlights"] == tr.highlights(d["pairs"])
    assert len(d["highlights"]) == 7
    for pair, rows in d["pairs"].items():
        assert len({r["id"] for r in rows}) == len(rows) == 30
        assert d["summary"][pair] == tr.aggregate(rows)
        assert all(r["pose_prefix_equal"] for r in rows)
        for r in rows:
            if r["first_rx_difference_ms"] is None:
                assert r["equal_length"] and r["first_pose_difference_ms"] is None
            else:
                assert r["first_pose_difference_ms"] > r["first_rx_difference_ms"]
    gains = [
        r
        for r in d["highlights"]
        if r["pair"] == "stagger_to_cadence" and r["pass_change"] == "gain"
    ]
    assert len(gains) == 2
    assert all(r["sensor_ms"] < r["first_wall_ms"] < r["rx_ms"] for r in gains)


@pytest.mark.skipif(
    not (tr.DATA / "summary.json").is_file(),
    reason="Raw local evaluation logs unavailable",
)
def test_reconstruct_frozen_evaluation():
    assert tr.build() == json.loads(tr.OUT.read_bytes())
