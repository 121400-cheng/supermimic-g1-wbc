"""Arc checks for temporal labels, causal adaptation and frozen native parity."""

from itertools import combinations
import json
from pathlib import Path
import re
import shutil
import sys

import numpy as np
import pytest

from tools import arc_fit as fit


def packets(n=160):
    x = np.random.default_rng(123).uniform(-1, 1, (n, 116)).astype(np.float32)
    x[:, 41] = -1.0
    x[:, 42] = 0.84
    x[:, 109:111] = [-9.0, -9.0]
    x[0, 109:111] = [-0.1, 0.2]
    x[:, 111:113] = [8.0, 1.0]
    x[:, 113:115] = np.clip(x[:, 113:115], 0.0, 1.0)
    x[:, 115] = np.arange(n) % 10 * 2
    return x


def test_onset_label_edges_terminal_and_competing_events():
    ids, target, visible = fit.onset(180, [(100, 0, 10), (135, 0, 4), (180, 1, 2)])
    # Tick 40 is 120 ms before event 1. Tick 80 is exactly 40 ms before.
    assert np.array_equal(np.flatnonzero(ids[:, 0] == 1), np.arange(40, 81))
    assert target[[40, 50, 51, 60, 61, 70, 71, 80], 0].tolist() == [
        4,
        4,
        3,
        3,
        2,
        2,
        1,
        1,
    ]
    assert target[39, 0] == 0 and target[81, 0] == 0
    # Event 2 cannot substitute for the closer first onset or score at its onset.
    assert not ids[81:101, 0].any()
    assert np.array_equal(np.flatnonzero(ids[:, 0] == 2), np.arange(101, 116))
    assert ids[120, 1] == ids[160, 1] == 3
    assert visible[179, 1] and not visible[179, 0]
    assert not target[179, 1]
    assert np.all(visible[ids > 0])
    assert fit.onset(9, [(1, 1, 2)])[0].sum() == 0
    with pytest.raises(ValueError, match="ordering"):
        fit.onset(80, [(66, 0, 2), (39, 0, 2)])


def test_current_state_and_budget_adapt_without_future_input():
    x = packets()
    fixed = fit.centers(x, 8.0, False)
    assert np.all(fixed == 80.0)
    x[0:6] = 0.0
    x[1, 15] = 8.0
    x[2, 36] = 5.0
    x[3, 39] = 0.4
    x[4, 111] = 20.0
    x[5, [15, 36, 111]] = [8.0, 5.0, 20.0]
    now = fit.centers(x, 0.0, True)
    assert now[:6].tolist() == [52.0, 68.0, 62.0, 62.0, 67.0, 93.0]
    assert fit.centers(x, 20.0, True)[5] == 108.0
    assert fit.centers(x, 8.0, True)[0] == 60.0
    f = fit.features(x)
    np.testing.assert_array_equal(f[:82], fit.features(x[:82]))
    np.testing.assert_array_equal(f[88], fit.features(x[48:89])[-1])
    np.testing.assert_array_equal(now[:50], fit.centers(x[:50], 0.0, True))
    assert f.shape == (len(x), 2, 90)
    # Reflect joint and inertial coordinates and swap the two sensor scores.
    swapped = x.copy()
    swapped[:, :36] = (
        x[:, :36].reshape(-1, 3, 2, 6)[:, :, ::-1] * [1, -1, -1, 1, 1, -1]
    ).reshape(-1, 36)
    swapped[:, 36:42] *= [-1, 1, -1, 1, -1, 1]
    swapped[:, 113:115] = x[:, 113:115][:, ::-1]
    np.testing.assert_array_equal(f[:, ::-1], fit.features(swapped))
    np.testing.assert_array_equal(now, fit.centers(swapped, 0.0, True))


def test_ten_tick_renewal_and_age_guards():
    x = packets()
    x[9, 109:111] = x[0, 109:111]  # not a scan tick
    assert np.array_equal(fit.permission(x, 8), np.arange(len(x)) < 120)
    x[10, 109:111] = x[0, 109:111]
    x[1:5, 111] = [20.0, 20.01, -1.0, 0.0]
    x[5:8, 115] = [52.0, 51.0, -1.0]
    x[8, 112] = 0.0
    x[9, 41] = -0.64
    x[10, 42] = 0.34
    ok = fit.permission(x, 8.0)
    assert np.flatnonzero(~ok[:11]).tolist() == [2, 3, 5, 7, 8, 9, 10]
    assert ok[129] and not ok[130]
    x[:, 109:111] = -9.0
    assert not fit.permission(x, 0.0).any()


def test_known_distribution_and_alert_eta():
    x = packets(105)
    p = np.zeros((len(x), 2, 4))
    p[:, 1, 3] = 0.9
    allow = fit.permission(x, 8.0)
    center = np.full(len(x), 80.0, np.float32)
    scores, eta = fit.window(p, allow, center)
    np.testing.assert_allclose(scores[:, 1], 0.9 * (1.0 - 0.6 * 30 / 50))
    assert np.all(eta[:, 1] == 110.0)
    s = dict(allow=allow, fixed=dict(scores=scores, eta=eta, center=center))
    pulse, ttl = fit.signals(s, "fixed", 0.5)
    assert np.flatnonzero(pulse >= 0).tolist() == [1, 51, 101]
    assert np.all(ttl[pulse >= 0] == 110.0) and not ttl[pulse < 0].any()
    ids, target, _ = fit.onset(len(x), [(56, 1, 10), (98, 1, 12)])
    s.update(
        ids=ids,
        target=target,
        events=[(56, 1, 10), (98, 1, 12)],
        meta=dict(course="gap_example"),
    )
    counts = fit.metrics([s], "fixed", 0.5)
    assert (counts["alarms"], counts["detected"], counts["short_detected"]) == (3, 1, 1)
    assert counts["by_lead_ms"]["100_120"]["detected"] == 1
    assert counts["eta_mae_ms"] == 0.0


def test_empty_episode_and_impossible_precision():
    x = packets()
    x[:, 109:111] = -9.0
    s = dict(
        x=x,
        events=[],
        part="holdout",
        budget=8.0,
        meta=dict(course="flat"),
        allow=fit.permission(x, 8),
        ids=fit.onset(len(x), [])[0],
    )
    fit.prepare([s], weights())
    for mode in fit.MODES:
        r = fit.metrics([s], mode, 0.2)
        assert r["nongap_alarms"] == 0 and r["nongap_episodes"] == 1
        assert r["precision"] is r["recall"] is r["eta_mae_ms"] is None


def weights():
    text = (fit.RT / "horizon_weights.hpp").read_text(encoding="ascii")

    def unpack(key):
        found = re.search(r"double " + key + r"\[\d+\] = \{([^}]+)\}", text)
        return np.fromstring(found[1].strip().rstrip(","), sep=",")

    params = []
    for key, shape in zip(
        ("w0", "b0", "w1", "b1", "w2", "b2"),
        ((64, 90), (64,), (32, 64), (32,), (5, 32), (5,)),
        strict=True,
    ):
        params.append(unpack(key).reshape(len(fit.SEEDS), *shape))
    return unpack("mean"), unpack("scale"), list(zip(*params, strict=True))


def test_frozen_report_experiment_separation_and_counts():
    data = json.loads(fit.REPORT.read_bytes())
    assert data["source_sha256"] == fit.digest(Path(fit.__file__))
    assert data["feature_source_sha256"] == fit.digest(Path(fit.prev.__file__))
    assert data["weights_sha256"] == fit.digest(fit.RT / "horizon_weights.hpp")
    assert data["header_sha256"] == fit.digest(fit.RT / "horizon.hpp")
    assert (
        fit.header(weights(), data["threshold"])
        == (fit.RT / "horizon_weights.hpp").read_bytes()
    )
    assert data["capture_sha256"] == fit.INDEX
    assert data["summary_sha256"] == fit.prev.SOURCE
    assert len({(e["actor"], e["case"]) for e in data["episodes"]}) == 246
    assert not any(set(a) & set(b) for a, b in combinations(data["splits"].values(), 2))
    assert data["splits"]["calibrate"] == ["gap217_offset-117"]
    assert data["cpp"]["ticks"] == sum(r["ticks"] for r in data["episodes"])
    assert data["cpp"]["foot_frames"] == 4 * data["cpp"]["ticks"]
    assert data["cpp"]["alarm_exact"] and data["cpp"]["reset_exact"]
    assert data["cpp"]["different_alarm_ticks"] > 0

    def rank(d):
        a, b = d["fixed"], d["adaptive"]
        return (
            min(a["f1"], b["f1"]),
            a["f1"] + b["f1"],
            -a["false"] - b["false"],
            d["threshold"],
        )

    winner = max(data["calibration_curve"], key=rank)
    assert data["threshold"] == winner["threshold"]
    for split, courses in data["splits"].items():
        rows = [e for e in data["episodes"] if e["split"] == split]
        assert set(courses) == {e["course"] for e in rows}
        for mode in fit.MODES:
            r = data["totals"][split][mode]
            if split == "calibrate":
                assert winner[mode] == {k: r[k] for k in winner[mode]}
            for k in (
                "episodes",
                "alarms",
                "detected",
                "events",
                "short_events",
                "short_detected",
                "false",
                "nongap_alarms",
                "eta_within_20_ms",
                "first_detected",
            ):
                assert r[k] == sum(e[mode][k] for e in rows)
                assert r[k] == sum(data["courses"][c][mode][k] for c in courses)
                assert r[k] == sum(
                    data["by_actuator_ms"][split][str(ms)][mode][k] for ms in (0, 8)
                )
            bins = r["by_lead_ms"].values()
            assert sum(t["detected"] for t in bins) == r["detected"]
            assert sum(t["short"] for t in bins) == r["short_detected"]
            assert sum(t["eta_abs_ms"] for t in bins) / r["detected"] == pytest.approx(
                r["eta_mae_ms"]
            )
            if mode == "fixed":
                assert r["center_ms"] == [80.0] * 3
            else:
                assert 52 <= r["center_ms"][0] < r["center_ms"][2] <= 108


@pytest.mark.skipif(
    sys.platform != "linux" or not shutil.which("g++"), reason="Linux C++20"
)
def test_cpp_on_captures_reset_and_fail_closed():
    data = json.loads(fit.REPORT.read_bytes())
    samples = []
    for ms in (0.0, 8.0):
        x = packets(500)
        if (fit.prev.CAPTURE / "index.json").is_file():
            row = next(
                r
                for r in data["episodes"]
                if r["actuator_ms"] == ms and r["adaptive"]["alarms"]
            )
            source = fit.prev.CAPTURE / row["actor"] / (row["case"] + ".f32")
            x = np.frombuffer(
                fit.checked(source, row["features_sha256"]), dtype="<f4"
            ).reshape(-1, 116)
        samples.append(dict(x=x, budget=ms, allow=fit.permission(x, ms)))
    fit.prepare(samples, weights())
    result = fit.verify(samples, data["threshold"])
    assert result["alarm_exact"] and result["reset_exact"]
    invalid = packets()
    invalid[:, 1] = np.nan
    for out in fit.native(
        [
            dict(x=invalid, budget=8.0),
            dict(x=packets(), budget=-1.0),
            dict(x=packets(), budget=21.0),
        ]
    ):
        assert (
            not out[:, :, :2].any()
            and np.all(out[:, :, 2] == -1)
            and not out[:, :, 3].any()
        )


def test_host_benchmark_windows_clock_boundary_and_divergence():
    from tools import arc_bench as bench

    data = np.zeros((3, 4, 10), dtype=np.uint64)
    valid = np.array([False, True, True, True])
    data[:, :, 6] = valid
    data[:, 1, 7] = 1
    data[:, 1, 8] = 2
    data[:, 2, 9] = 1
    data[:, :, 5] = [2_000_001, 2_000_000, 100, 123]
    expected = [(4, 1, 1)]
    r = bench.summarize(data, valid, expected)
    assert r["unique_ticks"] == dict(all=4, near=3, swing=1, alert=1)
    assert r["pooled"]["all"]["chain"]["over_2ms"] == 3
    assert r["pooled"]["all"]["chain"]["at_least_2ms"] == 6
    assert r["pooled"]["near"]["chain"]["over_2ms"] == 0
    assert r["pooled"]["swing"]["chain"]["median_ns"] == 2_000_000
    assert r["rounds"][1]["alert"]["chain"]["n"] == 1
    with pytest.raises(ValueError, match="Forecast trace"):
        bench.summarize(data, valid, [(4, 0, 1)])
    data[1, 1, 8] = 0
    with pytest.raises(ValueError, match="pulse drift"):
        bench.summarize(data, valid, expected)


def test_host_timing_coverage_and_clock_provenance():
    from tools import arc_bench as bench

    evidence = json.loads(bench.REPORT.read_bytes())
    training = json.loads(fit.REPORT.read_bytes())
    assert evidence["source_sha256"] == fit.digest(Path(bench.__file__))
    assert evidence["capture_sha256"] == training["capture_sha256"]
    assert evidence["fit_sha256"] == fit.digest(fit.REPORT)
    assert evidence["headers"]["horizon_weights.hpp"] == training["weights_sha256"]
    assert evidence["episodes"] == len(training["episodes"])
    assert evidence["unique_ticks"]["all"] == training["cpp"]["ticks"]
    assert evidence["unique_ticks"]["alert"] == sum(
        r["adaptive"]["alarms"] for r in training["episodes"]
    )
    assert len(evidence["rounds"]) == evidence["repeats"] == 3
    assert [r["round"] for r in evidence["host"]["rounds"]] == [-1, 0, 1, 2]
    for scope, n in evidence["unique_ticks"].items():
        for name in bench.NAMES:
            r = evidence["pooled"][scope][name]
            rounds = [d[scope][name] for d in evidence["rounds"]]
            assert r["n"] == 3 * n
            assert r["over_2ms"] == sum(d["over_2ms"] for d in rounds)
            assert r["max_ns"] == max(d["max_ns"] for d in rounds)
            assert 0 <= r["median_ns"] <= r["p95_ns"] <= r["p99_ns"] <= r["max_ns"]
