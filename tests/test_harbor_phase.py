"""Contact-aligned phase audit with no simulation or runtime import."""

from pathlib import Path

import numpy as np
import pytest
from tools.harbor_timing import phase, phase_sensitivity, plan, review
from tools.harbor_handoff.protocol import raw
from tools.bridge_review import digest


def synthetic(start, length, offset=0):
    t = np.arange(0, 42, 2)
    values = (t - start) / length + offset
    return dict(
        ms=t, support=np.full(len(t), "L"), **{k: values for k in review.SIGNALS}
    )


def test_pure_time_shift_is_not_an_offset():
    a, b = ("R", 6, 26), ("R", 8, 28)
    _, v = phase.compare(16, synthetic(6, 20), synthetic(8, 20), a, b, 38)
    np.testing.assert_allclose(v["raw"], 0.1)
    np.testing.assert_allclose(v["translation"], 0.1)
    np.testing.assert_allclose(v["residual"], 0)


def test_rescaling_retains_spatial_offset():
    a, b = ("R", 6, 26), ("R", 8, 32)
    clock, v = phase.compare(14, synthetic(6, 20, 3), synthetic(8, 24), a, b, 38)
    assert clock["watch_phase_ms"] == pytest.approx(17.6)
    np.testing.assert_allclose(v["residual"], 3)
    np.testing.assert_allclose(
        v["raw"], v["translation"] + v["duration"] + v["residual"]
    )


def test_no_interpolation_between_supports_or_across_wall():
    z = synthetic(6, 20)
    z["support"][9] = "R"
    assert phase.sample(z, 17, 38) is None
    assert phase.sample(z, 15, 16) is None
    assert phase.sample(z, 16, 16) is None
    assert phase.sample(z, 16, 18)[0] == "L"
    with pytest.raises(ValueError, match="Different unloaded feet"):
        phase.clocks(14, ("L", 6, 26), ("R", 8, 32))


def test_return_must_be_confirmed_strictly_before_contact():
    z = synthetic(6, 20)
    z["R_loaded"] = (z["ms"] < 6) | (z["ms"] >= 26)
    e = dict(admit2_ms=16, post_for_admit2_ms=10)
    assert phase.interval(z, e, 30) == ("R", 6, None)
    assert phase.interval(z, e, 32) == ("R", 6, 26)
    assert phase.clocks(16, ("R", 6, None), ("R", 8, 28)) == (18, None)


def test_historical_receipts_keep_censored_and_failed_pairs():
    tables = phase.report()
    receipt = raw(phase.OUT / "receipt.json")
    assert receipt["causal_effect"] is None and receipt["withheld_trials"] == 0
    assert receipt["analysis"] == digest(Path(phase.__file__))
    for name, rows in tables.items():
        assert plan.csv_bytes(rows) == (phase.OUT / name).read_bytes()
        assert digest(phase.OUT / name) == receipt["tables"][name]
    pairs = tables["pairs.csv"]
    assert len(pairs) == 6 and sum(x["phase_available"] for x in pairs) == 4
    assert sum(x["fall"] for x in pairs) == 2
    for r in tables["signed.csv"]:
        if r["arm"] == "hwaistoff":
            assert r["residual"] is None
        else:
            assert (
                abs(r["raw"] - r["translation"] - r["duration"] - r["residual"]) < 1e-8
            )


def test_one_sample_sensitivity_is_explicit():
    rows = phase_sensitivity.report()
    assert plan.csv_bytes(rows) == (phase.OUT / "sensitivity.csv").read_bytes()
    assert len(rows) == 16
    main = [r for r in rows if r["arm"] == "hexpire"]
    assert sum(r["sign_flip"] for r in main) == 5
    assert all(
        r["aligned"] > 0 and not r["sign_flip"] for r in main if r["metric"] == "R_x"
    )
