"""Regression without private logs: causal timing, rare-event counts, artifact bindings."""

import json
from pathlib import Path

import numpy as np
import pytest

from tools import bridge_contact as bc, bridge_contact_data as data
from tools import bridge_contact_fresh as fresh
from tools import bridge_contact_fit as fit, bridge_contact_model as model
from tools import bridge_contact_score as score, pulse_contact_data as raw


def sample():
    row = dict(zip(raw.FEATURES, model.CENTER, strict=True))
    row.update(sensor_us=192000, tick=100, leg=1, trigger=1, skip=0, stage=1)
    history = [
        dict(
            {k: 0.03 * (i + j) for i, k in enumerate(data.COLUMNS)},
            tick=100 + j,
            sensor_us=192000 + 2000 * j,
            window=85,
            policy_age_ms=10,
            deck=-0.73,
        )
        for j in range(100)
    ]
    return row, history


def test_side_order_timing_and_rejection():
    row, h = sample()
    d = {name: np.array([r[name] for r in h]) for name in h[0]}
    d["tick"] -= 100
    d["sensor_us"] = d["tick"] * 2000
    q = data.control(d, 0, row["leg"])
    assert q[8, 0] == h[8]["score_r"] and q[8, 5] == h[8]["score_l"]
    d["sensor_us"][19] += 1
    with pytest.raises(ValueError, match="clock"):
        data.control(d, 0, 1)


def test_delayed_instrument_cannot_use_current_or_future_load():
    f = np.zeros((1, raw.HISTORY + 100, 2))
    f[0, raw.HISTORY + 2] = [122, 999]
    a = model.sensor_stream(f)
    # Force k=2 is integrated by 6 ms, available at issue 14 ms.
    assert not a[0, :7].any()
    np.testing.assert_array_equal(a[0, 7], [120.0, 800.0])
    with pytest.raises(ValueError):
        model.sensor_stream(f, 0)


@pytest.mark.parametrize("lead", [0, 1, 5, 10])
def test_prefix_invariance_and_target_clock(lead):
    rng = np.random.default_rng(2)
    x = model.CENTER[None]
    z = rng.random((1, 100, data.D))
    f = rng.uniform(0, 800, size=(1, 107, 2))
    s = model.sensor_stream(f)
    target = 63
    cutoff = target + 1 - lead if lead else 0
    a = model.features(x, z, lead, [target], s)
    z[:, cutoff + 1 :] = np.nan
    # Later physics, including every sample newer than the sensor lag, is invisible.
    f[:, raw.HISTORY + cutoff - 4 :] = 700.0
    changed = model.sensor_stream(f)
    b = model.features(x, z[:, : cutoff + 1], lead, [target], changed[:, : cutoff + 1])
    np.testing.assert_array_equal(a, b)
    with pytest.raises(ValueError, match="Insufficient"):
        model.features(x, z[:, :cutoff], lead, [target])


def test_disjoint_event_counting_and_notice():
    a = np.zeros((2, 100), bool)
    a[0, 10:17] = a[0, 24:27] = a[1, 50] = True
    b = np.zeros_like(a)
    b[0, 13:26] = b[1, 45:47] = True
    e = score.events(a, b, lead=5, gap=2)
    assert (e["hits"], e["misses"], e["false_alerts"]) == (1, 2, 1)
    assert e["onset_mae_ms"] == 6 and e["median_notice_ms"] == 4
    # Two events that overlap only in the bridged gap are not a hit.
    a[:] = b[:] = False
    a[0, 0] = a[0, 2] = b[0, 1] = True
    assert score.events(a, b, 1, 2)["hits"] == 0
    assert score.events(a, b, 1, 0)["misses"] == 2


def test_threshold_selection_uses_route_budget():
    routes = np.array(list("abcde"))
    y = np.zeros((5, 100))
    y[:, 0] = 1
    p = np.zeros_like(y)
    p[:, 0] = 0.55
    p[:, 1] = 0.5
    assert score.choose_threshold(y, p, routes)["selected"] == 0.55
    assert score.ticks(y, p, 0.5)["false_alerts"] == 5
    with pytest.raises(ValueError):
        score.ticks(y, np.full_like(y, np.nan), 0.5)


def test_online_model_matches_batch_and_rejects_stale_inputs():
    doc = bc.load()
    row, h = sample()
    t = np.arange(100) * 2000 + 192000
    force = np.column_stack((t, np.full(100, 103), np.full(100, 257)))
    first = bc.observe(doc, row, h[:31], 10, force[:31])
    assert first["branch"] == "instrument" and first["target_us"] == 270000
    keys = [k + "_" + s for s in "rl" for k in data.PAIRED] + list(data.SHARED)
    z = np.array([[r[key] for key in keys] for r in h])[None]
    s = np.broadcast_to([255, 105], (1, 100, 2))
    expected = bc.predict(doc, raw.snapshot(row)[None], z, 10, delayed_load=s)[0, 34]
    np.testing.assert_allclose(
        first["mode"] + first["load_N"], expected, rtol=1e-5, atol=1e-5
    )
    direct = bc.observe(doc, row, h[:31], 10)
    assert direct["branch"] == "bus" and sum(direct["mode"]) == pytest.approx(1.0)
    force[30, 0] += 1
    assert bc.observe(doc, row, h[:31], 10, force[:31]) == direct
    assert bc.observe(doc, row, h[:31], 10, [[0], None]) == direct
    h[3]["tick"] += 1
    with pytest.raises(ValueError, match="Stale sequence"):
        bc.observe(doc, row, h[:31])


def test_no_external_route_in_training_and_exact_baseline():
    doc = json.loads(bc.OUT.read_bytes())
    frozen = bc.load()
    assert doc["shadow_only"] and not doc["promote"]
    assert doc["model_sha256"] == raw.digest(fit.OUT)
    assert doc["pulse_sha256"] == raw.digest(bc.pc.OUT)
    assert doc["source_sha256"] == raw.digest(Path(bc.__file__))
    assert doc["inputs"] == raw.SIGN
    assert len(doc["training_routes"]) == 5 and len(doc["accord_courses"]) == 16
    assert set(doc["training_routes"]).isdisjoint(doc["accord_courses"])
    assert sum(f["test"] for f in frozen["folds"].values()) == 619
    for c, fold in frozen["folds"].items():
        assert set(fold["train"]) == set(doc["training_routes"]) - {c}
    for d in frozen["decisions"].values():
        for name, budget in (("warning", 0.02), ("strict", 0.01)):
            band = d[name]
            eligible = [r for r in band["grid"] if r["macro_fpr"] <= budget]
            assert (
                band["selected"]
                == max(eligible, key=lambda r: (r["macro_score"], r["threshold"]))[
                    "threshold"
                ]
            )
    primary = doc["new"]
    old = primary["pulse_fixed"]["ticks"]
    assert (old["hits"], old["misses"], old["false_alerts"]) == (1039, 1315, 410)
    for name, counts in doc["paired_fixed"].items():
        a = primary[name + "_fixed"]
        assert (a["plans"], a["positive_ticks"]) == (517, 2354)
        assert a["ticks"]["hits"] == old["hits"] + counts["recovered"] - counts["lost"]
        assert (
            a["ticks"]["false_alerts"]
            == old["false_alerts"] + counts["new_false"] - counts["cleared_false"]
        )
        assert (
            a["events"]["hits"] + a["events"]["misses"]
            == primary["pulse_fixed"]["events"]["hits"]
            + primary["pulse_fixed"]["events"]["misses"]
        )
    for name, d in doc["gates"].items():
        for group in ("new", "regression"):
            assert d[group] == bc.gate(doc[group]["pulse_fixed"], doc[group][name])
        assert d["passed"] == all(
            all(d[group].values()) for group in ("new", "regression")
        )


def test_async_admission_rebases_eta_and_short_windows_are_censored(monkeypatch):
    row, _ = sample()
    n = 130
    d = {
        k: np.zeros(n)
        for k in raw.DIAG
        + data.COLUMNS
        + ["planAdmit", "planPost", "planAge", "adaptive"]
    }
    d["tick"] = np.arange(n)
    d["sensor_us"] = d["tick"] * 2000
    for t in (10, 100):
        for key, v in row.items():
            if key not in ("tick", "sensor_us"):
                d[key][t] = v
        d["eta"][t - 3] = 90.0
        d["planPost"][t - 3] = 1
        d["adaptive"][t - 3] = 1
        d["planAdmit"][t] = 1
        d["planAge"][t] = 6
    p = {k: np.zeros(n) for k in raw.FORCE}
    p["t"] = 0.002 * (d["tick"] + 1)
    monkeypatch.setattr(
        raw, "table", lambda path, h, keys: d if path.name == "diag" else p
    )
    v = dict(
        case="route",
        course="unused",
        actor="pulse_s1",
        group="jitter",
        csv="csv",
        diag="diag",
        csv_sha256="1",
        diag_sha256="2",
        ticks=n,
    )
    windows = json.loads(json.dumps(fresh.extract(Path("."), v)))
    assert windows[0]["x"][0] == 84 and windows[0]["t"] == 10
    assert windows[1]["valid"] == 30 and "f" not in windows[1]
    with pytest.raises(ValueError, match="Duplicate"):
        fresh.score(windows + windows)

    class Bank:
        def predict(self, x):
            return bc.pc.labels(np.zeros((len(x), 107, 2)))

    monkeypatch.setattr(bc.pc, "load_model", Bank)
    r = fresh.score(windows)
    assert r["plans"] == 2 and r["complete"] == 1
    assert "alerts" in r["windows"][0] and "alerts" not in r["windows"][1]
    assert r["all"]["bus_10_fixed"]["ticks"]["recall"] is None
    d["planAge"][10] = 4
    with pytest.raises(ValueError, match="mismatch"):
        fresh.extract(Path("."), v)
