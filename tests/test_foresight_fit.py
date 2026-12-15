"""Check the 16–40 ms onset target, causal runtime features, and frozen evidence."""

from itertools import combinations
from pathlib import Path
import json
import re
import shutil
import sys

import numpy as np
import pytest

from tools import foresight_fit as fit


def packets(n=151):
    x = np.random.default_rng(42).normal(0, 0.5, (n, 116)).astype(np.float32)
    x[:, 41] = -1.0
    x[:, 42] = 0.8
    x[:, 109:111] = [-9.0, -9.0]
    x[0, 109:111] = [-0.1, 0.12]
    x[:, 111:113] = [8.0, 1.0]
    x[:, 113:115] = np.clip(x[:, 113:115], 0.0, 1.0)
    x[:, 115] = np.arange(n) % 10 * 2
    return x


def test_future_target_edges_gaps_and_terminal_impact():
    walls = np.zeros((100, 2), bool)
    walls[[0, 20, 41, 45, 99], 0] = True
    walls[[20, 21, 22, 23], 1] = True
    ids, events = fit.labels(walls)
    assert events == [(1, 0, 42), (42, 0, 10), (100, 0, 2), (21, 1, 8)]
    assert not (ids == 1).any()  # no preceding 16 ms interval at startup
    assert np.array_equal(np.flatnonzero(ids[:, 0] == 2), np.arange(22, 35))
    assert np.array_equal(np.flatnonzero(ids[:, 0] == 3), np.arange(80, 93))
    assert np.array_equal(np.flatnonzero(ids[:, 1] == 4), np.arange(1, 14))
    assert not ids[1:22, 0].any()
    assert fit.labels(np.zeros_like(walls))[1] == []


def test_features_are_causal_mirrored_and_history_is_bounded():
    x = packets()
    f = fit.features(x)
    assert f.shape == (151, 2, 70)
    np.testing.assert_array_equal(f[:38], fit.features(x[:38]))
    np.testing.assert_array_equal(f[100], fit.features(x[90:101])[-1])
    mirror = x.copy()
    mirror[:, :36] = (
        x[:, :36].reshape(-1, 3, 2, 6)[:, :, ::-1, :] * [1, -1, -1, 1, 1, -1]
    ).reshape(-1, 36)
    mirror[:, 36:42] *= [-1, 1, -1, 1, -1, 1]
    mirror[:, 113:115] = x[:, 113:115][:, ::-1]
    np.testing.assert_array_equal(f[:, ::-1], fit.features(mirror))
    x[20, 3] = np.nan
    with pytest.raises(ValueError, match="Invalid features"):
        fit.features(x)


def test_permission_terrain_and_alarm_lockout():
    x = packets()
    assert np.array_equal(fit.eligible(x), np.arange(len(x)) < 120)
    x[[1, 2, 3, 4], [112, 41, 42, 42]] = [0.0, -0.64, 0.34, 1.18]
    ok = fit.eligible(x)
    assert not ok[1:5].any()
    p = np.zeros((len(x), 2), np.float32)
    p[:, 0] = 0.96
    p[5:7, 1] = 0.92
    p[8] = [0.1, 0.98]  # one frame on opposite foot, no confirmation
    hits = fit.alarms(p, ok, 0.96)
    assert np.array_equal(np.flatnonzero(hits >= 0), [10, 60, 110])
    assert not (hits == 1).any()
    x[:, 109:111] = -9.0
    assert not fit.eligible(x).any()


def test_timing_and_wrong_foot_not_credited():
    walls = np.zeros((190, 2), bool)
    walls[[20, 80, 140], 0] = 1
    y, events = fit.labels(walls)
    score = np.zeros_like(walls, dtype=np.float32)
    score[[0, 1, 73, 74], 0] = 0.99  # 40 ms and 14 ms
    score[[124, 125], 1] = 0.99
    s = dict(
        y=y,
        events=events,
        scores=score,
        allow=np.ones(len(y), bool),
        meta=dict(course="gapXXX"),
    )
    r = fit.score([s], 0.9)
    assert r["lead_ms_median"] == 40 and r["first_detected"] == 1
    assert (r["alarms"], r["events"], r["short_detected"], r["false"]) == (3, 3, 1, 2)
    assert r["recall"] == r["precision"] == 1 / 3


def test_report_recomputed_from_all_episode_counters():
    r = json.loads(fit.REPORT.read_bytes())
    assert fit.digest(Path(fit.__file__)) == r["source_sha256"]
    assert fit.digest(fit.RT / "signals.hpp") == r["signals_sha256"]
    assert fit.digest(fit.RT / "forecast.hpp") == r["header_sha256"]
    assert fit.digest(fit.RT / "forecast_weights.hpp") == r["weights_sha256"]
    assert r["summary_sha256"] == fit.SOURCE
    if (fit.CAPTURE / "index.json").is_file():
        assert fit.digest(fit.CAPTURE / "index.json") == r["capture_sha256"]
    assert all(not set(a) & set(b) for a, b in combinations(r["splits"].values(), 2))
    assert len({(s["actor"], s["case"]) for s in r["episodes"]}) == 246
    assert r["cpp"]["ticks"] == sum(s["ticks"] for s in r["episodes"])
    assert (
        r["cpp"]["max_error"] < 1.0e-6
        and r["cpp"]["alarm_exact"]
        and r["cpp"]["reset_exact"]
    )
    curve = r["calibration_curve"]
    best = max(
        curve, key=lambda a: (a["f1"], a["short_detected"], -a["false"], a["threshold"])
    )
    assert best == dict(threshold=r["threshold"], **r["totals"]["calibrate"])
    for split, courses in r["splits"].items():
        rows = [s for s in r["episodes"] if s["split"] == split]
        assert {s["course"] for s in rows} == set(courses)
        totals = r["totals"][split]
        for k in (
            "alarms",
            "false",
            "detected",
            "events",
            "short_detected",
            "short_events",
            "episodes",
            "first_detected",
            "contact_episodes",
            "nongap_episodes",
            "nongap_alarms",
        ):
            assert totals[k] == sum(s[k] for s in rows)
        for s in rows:
            assert 0 <= s["first_detected"] <= s["contact_episodes"]
            assert 0 <= s["short_detected"] <= s["detected"] <= s["events"]
            assert s["detected"] + s["false"] == s["alarms"]
            if s["detected"]:
                assert 16 <= s["lead_ms_median"] <= 40


def exported():
    hdr = (fit.RT / "forecast_weights.hpp").read_text(encoding="ascii")

    def parse(name):
        group = re.search(r"double " + name + r"\[\d+\] = \{([^}]+)\}", hdr)
        return np.fromstring(group[1].strip().rstrip(","), sep=",")

    params = []
    for k, shape in zip(
        ("w0", "b0", "w1", "b1", "w2", "b2"),
        ((48, 70), (48,), (24, 48), (24,), (1, 24), (1,)),
        strict=True,
    ):
        params.append(parse(k).reshape(len(fit.SEEDS), *shape))
    return parse("mean"), parse("scale"), list(zip(*params, strict=True))


@pytest.mark.skipif(
    sys.platform != "linux" or not shutil.which("g++"), reason="Linux C++20"
)
def test_native_matches_frozen_export():
    model = exported()
    t = json.loads(fit.REPORT.read_bytes())["threshold"]
    assert fit.header(model, t) == (fit.RT / "forecast_weights.hpp").read_bytes()
    x = packets()
    # If available, use a captured trajectory with confirmed alarms.
    if (fit.CAPTURE / "index.json").is_file():
        meta = next(
            s for s in json.loads(fit.REPORT.read_bytes())["episodes"] if s["detected"]
        )
        source = fit.CAPTURE / meta["actor"] / (meta["case"] + ".f32")
        x = np.frombuffer(
            fit.checked(source, meta["features_sha256"]), dtype="<f4"
        ).reshape(-1, 116)
    scored = fit.predict(x, model)
    allow = fit.eligible(x)
    scored[~allow] = 0.0
    decisions = fit.alarms(scored, allow, t)
    fault = x.copy()
    fault[:, 0] = np.nan
    out, reset, again = fit.native([x, fault, x])
    np.testing.assert_array_equal(out, again)
    assert not reset[:, :2].any() and (reset[:, 2] == -1).all()
    np.testing.assert_array_equal(out[:, 2], decisions)
    np.testing.assert_allclose(out[:, :2], scored, atol=1e-6, rtol=0)
