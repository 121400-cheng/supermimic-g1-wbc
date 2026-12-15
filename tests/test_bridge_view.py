"""Check the committed offline viewer against the actual centre-case logs."""

import json
import re

import pytest

from tools import bridge_view as view


def test_offline_view_is_a_reproducible_export():
    raw = (view.REPORT / "index.html").read_bytes()
    assert raw == view.render()
    text = raw.decode()
    assert not re.search(r"<(?:script|link|img) [^>]*(?:src|href)=", text)
    assert "fetch(" not in text and "__BRIDGE_DATA__" not in text
    packed = json.loads(
        re.search('<script type="application/json" id="evidence">(.*?)</script>', text)[
            1
        ]
    )
    assert packed == view.payload()
    for name, sha in packed["hashes"].items():
        assert view.sha256((view.REPORT / name).read_bytes()).hexdigest() == sha
    for link in ("../../cpp_deploy/BRIDGE.md", "scores.csv", "hold.json", "drive.json"):
        assert f'href="{link}"' in text


def test_clocks_and_paired_contact_counts():
    d = view.payload()
    a, b = d["arms"]["pulse"], d["arms"]["brtrim"]
    assert a["fall"] and not a["passed"] and b["passed"] and not b["fall"]
    assert a["wall_ms"] == b["wall_ms"] == 1780
    assert a["requests"][0]["lead"] == 6 and b["requests"][0]["lead"] == 0
    assert b["delta_ms"] == [1676, 1702, 1802, 1816, 3904, 3874]
    # The same sample has control timestamp 1800 and post-physics timestamp 1802.
    assert abs(b["series"][20][2] - a["series"][20][2]) > 25
    assert b["windows"][0]["tick"] * 2 == 1674
    fresh = d["contact"]["transfer"]
    assert fresh["bus_10_strict"]["ticks"]["misses"] == 451
    assert fresh["bus_10_strict"]["events"]["median_notice_ms"] == 12
    assert fresh["pulse_fixed"]["plans"] == 216
    stats = d["contact"]["new"]
    assert stats["pulse_fixed"]["ticks"]["misses"] == 1315
    assert stats["instrument_10_strict"]["ticks"]["misses"] == 970
    assert stats["instrument_10_strict"]["threshold"] == 0.45


@pytest.mark.parametrize("error", ["duplicate", "short", "nonfinite", "time"])
def test_detect_corrupt_replay(error):
    src = json.loads((view.REPORT / "repeat.json").read_bytes())
    row = next(
        r for r in src["rows"] if r["case"] == view.CENTRE and r["actor"] == "brtrim_s1"
    )
    if error == "duplicate":
        src["rows"].append(row)
    elif error == "short":
        row["series"].pop()
    elif error == "nonfinite":
        row["series"][0][1] = float("nan")
    else:
        row["windows"][0]["support_only_ms"] = 401
    with pytest.raises(ValueError):
        view.focus(src)
