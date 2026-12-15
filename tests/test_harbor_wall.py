"""Offline checks for the paired leg/waist expiry experiment."""

import numpy as np
import pytest

from tools.harbor_wall import measure, plan, review
from tools.harbor_handoff.protocol import raw


def data(batch):
    return raw(plan.OUT / (batch + ".json"))["rows"]


def test_receipts_and_blockers():
    result, rows = review.report()
    assert result == raw(plan.OUT / "summary.json")
    assert (
        len(rows) == 12
        and review.csv_bytes(rows) == (plan.OUT / "scores.csv").read_bytes()
    )
    assert result["solver"]["n"] == 29 and not result["deployment"]
    for branch in result["decision"].values():
        assert not branch["eligible"]
        assert {"267:no_unique_clean_rescue", "262:outcome"} <= set(branch["blocked"])


def test_first_wall_is_a_load_flag_not_low_height():
    d = {"left_wall": np.array([0, 0, 1]), "right_wall": np.array([0, 1, 1])}
    assert measure.first_wall(d) == (1, 1)
    rows = data("267")
    assert rows["hwatch"]["first"] is None and rows["hwatch"]["clean_pass"]
    assert measure.frame(rows["hwatch"]["matched"], -2)["edge_mm"] < 0
    assert measure.frame(rows["hexpire"]["matched"])["ms"] == 4414
    assert measure.frame(rows["hlegoff"]["own"])["loaded"] == ["left", "right"]
    assert rows["hwaistoff"]["own"]["side"] == "right"
    assert rows["hwaistoff"]["own"]["ms"] == 4182
    assert rows["hwaistoff"]["matched"]["side"] == "left"
    assert measure.frame(data("271")["hexpire"]["matched"], -2)["edge_mm"] is None


def test_packet_clock_holds_and_stop():
    d = dict(
        tick=np.arange(5),
        packet=np.array([0, 1, 1, 1, 2]),
        hApplied=np.array([1, 0, 0, 0, 0]),
        applied_seq=np.array([0, 1, 1, 1, 2]),
        stop=np.array([0, 0, 0, 1, 0]),
    )
    d["packet_seq"] = d["packet"].copy()
    assert measure.arrivals(d) == [[1, 0], [2, 0]]
    d["packet_seq"][2] = 2
    with pytest.raises(ValueError, match="Packet clock"):
        measure.arrivals(d)


def test_phase_filters_short_loads():
    d = dict(
        left_support_fz=np.array([61, 62, 0, 0, 63, 61, 61, 60]),
        right_support_fz=np.array([0, 0, 0, 0, 90, 90, 90, 90]),
        leg=np.zeros(8),
        stage=np.zeros(8),
    )
    assert measure.phase(d, 6)["loaded"] == ["left"]
    assert not measure.phase(d, 7)["loaded"]
    assert measure.phase(d, 6)["ms"] == 14


@pytest.mark.parametrize(
    ("error", "message"),
    [
        ("time", "Foot, wall or clock"),
        ("scale", "Exposure changed"),
        ("packet", "Exposure changed"),
        ("gain", "Mixed intervention"),
        ("hash", "Historical replay drift"),
    ],
)
def test_reject_unpaired_evidence(error, message):
    g = raw(plan.OUT / "protocol.json")["groups"]["267"]
    rows = data("267")
    test = rows["hlegoff"]
    if error == "time":
        test["matched"]["ms"] += 2
    elif error == "scale":
        test["envelope"][0][1] = 1
    elif error == "packet":
        test["rx"][0][0] += 1
    elif error == "gain":
        test["gains"][0][1] = rows["hexpire"]["gains"][0][1]
    else:
        rows["hwatch"]["pose_sha256"] = "0" * 64
    with pytest.raises(ValueError, match=message):
        review.verify(rows, g)
