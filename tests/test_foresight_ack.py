"""Causal delayed ACK controls and independent held-knee bench."""

import json
import os
import shutil
import sys
import numpy as np
import pytest
from tools import foresight_ack as a


def test_ack_waits_for_receipt_then_three_more_ticks():
    delay = np.full(200, 4)
    longer = delay.copy()
    longer[20:100] = 8
    base, old = a.schedule(delay)
    ids, new = a.schedule(longer)
    assert np.all(old == 8)
    np.testing.assert_array_equal(ids[:24], base[:24])
    assert ids[24] == 19 and ids[28] == 20
    assert np.all(new[:31] == 8)
    assert new[31] == 10
    assert ids[104] == 100
    assert np.all(np.diff(ids) >= 0)
    # A future in-flight message cannot alter ongoing estimator history.
    delayed = longer.copy()
    delayed[80:] = 0
    alt, changed = a.schedule(delayed)
    np.testing.assert_array_equal(alt[:80], ids[:80])
    np.testing.assert_array_equal(changed[:83], new[:83])
    with pytest.raises(ValueError):
        a.schedule(np.array([-1, 0, 1]))


def test_heldout_and_sources():
    d = json.loads(a.REPORT.read_bytes())
    fd = a.fd
    for key, p in (
        ("probe", a.SOURCE),
        ("source", a.SOURCE.with_suffix(".py")),
        ("header", fd.HEADER),
        ("weights", fd.WEIGHTS),
        ("dynamic", fd.ROOT / "tools/cadence_rt/dynamic.hpp"),
    ):
        assert d[key + "_sha256"] == fd.digest(p)
    assert d["summary_sha256"] == fd.HISTORY
    if fd.INDEX.is_file():
        assert fd.digest(fd.INDEX) == d["capture_sha256"]
        assert set(a.targets()) == {v["trace"] for v in d["rows"]["fixed8"]}
    for name, rows in d["rows"].items():
        held = [r for r in rows if "/" in r["trace"]]
        assert len(rows) == 46 and len(held) == 44
        assert len({r["trace"].rsplit("/", 1)[0] for r in held}) == 22
        assert all(
            r["trace"].startswith("relay_")
            and r["trace"].split("/")[1].startswith(("gap261_", "gap255_", "h6_"))
            for r in held
        )
        expected = d["summary"][name]["heldout"]
        for mode, stats in a.summarize(held).items():
            # sqrt and float summation differ by a few ulps across Python runtimes.
            if isinstance(stats, dict):
                assert stats == pytest.approx(expected[mode], abs=1e-10, rel=0.0)
            else:
                assert stats == expected[mode]
        assert all(expected[m]["peak_mrad"] <= 6.0001 for m in a.MODES)
        assert expected["zero"]["reference_rmse_mrad"] == 0
        if name == "fixed8":
            assert expected["fixed"] == expected["ack"]
        assert expected["delayed"]["reference_rmse_mrad"] > 0


def test_cpp_delayed_feedback_and_zero_limit():
    wsl = sys.platform == "win32" and os.environ.get("FORESIGHT_TEST_WSL") == "1"
    if not wsl and (sys.platform == "win32" or not shutil.which("g++")):
        pytest.skip("Linux C++20 or FORESIGHT_TEST_WSL=1")
    t = np.arange(2500) // 10 * 0.02
    data = a.run(
        dict(
            flat=np.ones(2500, dtype=np.float32),
            wave=(0.08 * np.sin(4 * np.pi * t)).astype(np.float32),
        ),
        wsl,
    )
    doc = json.loads(a.REPORT.read_bytes())
    for kind, rows in data.items():
        for m in a.MODES:
            assert rows[0][m]["reference_sse"] == rows[0][m]["target_sse"] == 0
            assert rows[0][m]["active_ticks"] == 0
            assert a.summarize([rows[1]])[m] == pytest.approx(
                doc["summary"][kind]["2hz"][m], rel=1e-10, abs=1e-10
            )
        assert rows[1]["delayed"]["reference_sse"] > 0
