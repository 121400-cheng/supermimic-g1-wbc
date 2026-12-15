"""Regression and tamper checks for the distributable Arc evidence."""

import json

import pytest

from tools import arc_review as page
from tools import report_arc as report

ROOT = report.ev.REVIEW


@pytest.fixture(scope="module")
def evidence():
    return {name: (ROOT / name).read_bytes() for name in page.FILES}


def test_complete_portable_review(evidence):
    html = page.render(evidence)
    assert html == (ROOT / "index.html").read_bytes()
    assert b"@@DATA@@" not in html
    s = json.loads(evidence["summary.json"])
    assert not s["promote"] and not s["meets_screen"]
    assert s["audit"]["ticks"] == 1795090
    assert s["gates"]["height"] and s["gates"]["onset"]
    assert not s["gates"]["precision"] and not s["gates"]["recall"]
    assert s["stats"]["gaps"]["pairs"]["arc_vs_relay"]["gains"] == 5
    assert s["stats"]["gaps"]["pairs"]["arc_vs_relay"]["losses"] == 6
    assert s["stats"]["nongap"]["pairs"]["arc_vs_relay"]["identical"] == 12
    assert s["stats"]["new"]["shadow"]["common"]["n"] == 49


def test_coverage_and_mislabeled_trials(evidence):
    rows = page.records(evidence["scores.csv"])
    events = json.loads(evidence["events.json"])["episodes"]
    with pytest.raises(ValueError, match="Incomplete"):
        report.aggregate(rows[:-1] + [rows[0]], events)
    with pytest.raises(ValueError, match="Incomplete"):
        report.aggregate(rows, events[1:])
    rows[0]["group"] = "primary"
    with pytest.raises(ValueError, match="Invalid"):
        report.aggregate(rows, events)
    with pytest.raises(ValueError, match="Pair"):
        report.paired([rows[0]], [rows[1]])


@pytest.mark.parametrize(
    "file",
    [
        "events.json",
        "scores.csv",
        "comparison.gif",
        "fit.json",
        "geometry.json",
        "edge.json",
        "toe.json",
    ],
)
def test_unbound_attachment_rejected(evidence, file):
    with pytest.raises(ValueError):
        page.render({**evidence, file: evidence[file] + b" "})


@pytest.mark.parametrize(
    "report_name", ["summary", "first", "sole", "inverse", "recovery"]
)
def test_misreported_outcomes(evidence, report_name):
    key = report_name + ".json"
    d = json.loads(evidence[key])
    if report_name == "summary":
        d["gates"]["height"] = False
    elif report_name == "inverse":
        d["summary"]["all"]["n"] -= 1
    elif report_name == "recovery":
        d["modes"]["blind5"]["windows"]["5000"]["settled"] += 1
    else:
        d["stats"].clear()
    with pytest.raises(ValueError):
        page.render({**evidence, key: json.dumps(d).encode()})


def test_repeat_cost(evidence):
    d = json.loads(evidence["first.json"])
    assert d["stats"]["all"]["arc_vs_first"] == dict(gains=1, losses=3)
    assert d["stats"]["hit"]["arc_vs_first"] == dict(gains=0, losses=2)
    assert d["stats"]["miss"]["first_vs_relay"] == dict(gains=0, losses=1)
    assert d["stats"]["silent"]["acted"] == 0
    assert sum(d["stats"][k]["n"] for k in ("hit", "miss", "silent")) == 60
