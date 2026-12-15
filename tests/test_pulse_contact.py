"""Check support clocks, impact integration, prediction isolation and evidence integrity."""

from pathlib import Path
import json

import numpy as np
import pytest

from tools import pulse_contact as pc
from tools import pulse_contact_data as raw


def base_row():
    r = dict.fromkeys(raw.FEATURES, 0.0)
    r.update(
        tick=23,
        sensor_us=42000,
        trigger=1,
        leg=1,
        skip=0,
        stage=1,
        eta=80.0,
        supportProb=0.48,
    )
    return r


def loads(ticks=100, n=1):
    return np.zeros((n, raw.HISTORY + ticks, 2))


def test_prefix_only_no_plant_or_planned_target_leak():
    row = base_row()
    x = raw.snapshot(row)
    row.update(
        shadowForce=100.0,
        left_support_fz=2e4,
        right_support_fz=999.0,
        packet=-1,
        case="unseen",
        installedK=100.0,
        fall=True,
        ordinal=-100,
    )
    np.testing.assert_array_equal(raw.snapshot(row), x)
    for key, value in (
        ("leg", 0),
        ("skip", 2),
        ("sensor_us", 46001),
        ("eta", np.nan),
        ("supportProb", 1.1),
    ):
        with pytest.raises(ValueError):
            raw.snapshot({**row, key: value})


def test_reference_reorders_and_keeps_post_step_phase():
    p = {
        "left_support_fz": np.arange(300.0),
        "right_support_fz": np.arange(300.0) + 400,
        "left_support": np.ones(300),
        "right_support": np.ones(300),
    }
    left = raw.reference(p, 90, 0)
    right = raw.reference(p, 90, 1)
    assert left.shape == (207, 2)
    np.testing.assert_array_equal(right, left[:, ::-1])
    assert left[raw.HISTORY, 0] == 90 and left[-1, 0] == 289
    assert len(raw.reference(p, 290, 1)) == raw.HISTORY + 10
    p["left_support"][90] = 0
    with pytest.raises(ValueError):
        raw.reference(p, 90, 0)


def test_stable_matches_pact_under_chatter_and_exact_boundary():
    f = loads(10)
    f[0, raw.HISTORY :, 0] = [61.0, 61.0, 60.0, 61.0, 61.0, 61.0, 1.0, 61.0, 61.0, 61.0]
    m = pc.stable(f)
    np.testing.assert_array_equal(m[0, :, 0], [0, 0, 0, 0, 0, 1, 0, 1, 1, 1])
    f[0, :, 1] = 70.0
    assert pc.stable(f)[0, :, 1].all()


def test_impact_full_and_delayed_confirmation():
    a = loads(30)
    k = raw.HISTORY
    a[0, : k + 17, 1] = 100.0
    a[0, k + 6 :, 0] = 200.0
    o = pc.labels(a)
    np.testing.assert_allclose(o["impact"], [[1, 4.0, 4.0]])
    np.testing.assert_array_equal(o["shift"], [[1, 22, 1]])
    np.testing.assert_array_equal(o["cdf"][0], [[0, 0, 0], [1, 0, 0], [1, 1, 1]])
    np.testing.assert_allclose(pc.fraction(o), [[0.002 * 24 * 200, 0.002 * 17 * 100]])
    np.testing.assert_allclose(o["by_mode"].sum(axis=2), o["force"])


def test_loaded_boundary_requires_new_onset_and_no_tail_imputation():
    a = loads(20, n=4)
    a[0, :, 0] = 80.0
    a[1, :, 0] = 80.0
    a[1, raw.HISTORY + 2, 0] = 0.0
    a[2, -5:, 0] = 40.0
    a[3, -10:, 0] = 40.0
    o = pc.labels(a)
    np.testing.assert_array_equal(o["cdf"][:, -1, 0], [0, 1, 1, 1])
    np.testing.assert_allclose(o["impact"][:, 1], [0.0, 1.6, 0.0, 0.8])
    np.testing.assert_array_equal(o["eligible"][:, 0], [0, 0, 1, 1])
    assert not o["cdf"][:, :, 1].any()


def test_no_valid_window_before_early_termination():
    f = loads(200, n=3)
    f[2, -99:] = np.nan
    m = dict(
        rows=[dict(course="abc")], plans=[dict(i=0, valid=k) for k in [200, 200, 101]]
    )
    data = m, np.ones((3, len(raw.FEATURES))), f
    assert len(pc.take(data, 100)[0]) == 3
    assert len(pc.take(data, 200)[0]) == 2
    with pytest.raises(ValueError):
        pc.labels(f)
    with pytest.raises(ValueError):
        pc.labels(-np.ones_like(f))


def test_mode_probability_and_force_conservation_without_artificial_double_contact():
    f = loads(n=2)
    f[0, :, 1] = 300.0
    f[1, :, 0] = 500.0
    y = pc.labels(f)
    p = pc.pool(np.array([[0.3, 0.7]]), y)
    np.testing.assert_allclose(p["mode"][0, 0], [0, 0.3, 0.7, 0.0])
    np.testing.assert_allclose(p["force"][0, 0], [350, 90])
    np.testing.assert_allclose(p["by_mode"].sum(axis=2), p["force"])
    assert "eligible" not in p
    assert not p["double_share"].any()
    with pytest.raises(ValueError):
        pc.pool(np.array([[0.4, 0.7]]), y)


def test_double_split_conditioning_and_missing_coverage():
    f = loads(n=2)
    f[0, :, :] = [400.0, 100.0]
    f[1, :, 1] = 200.0
    y = pc.labels(f)
    v = pc.subset(y, [0])
    p = pc.pool(np.array([[0.4, 0.6]]), y)
    e = pc.holdout_double(v, p)
    assert e["double_split_mae"] == pytest.approx(0.0)
    assert e["equal_split_same_ticks_mae"] == pytest.approx(0.3)
    assert e["double_false_negative"] == 100
    absent = pc.holdout_double(v, pc.subset(y, [1]))
    assert absent["double_covered_ticks"] == 0 and absent["double_split_mae"] is None


def test_legacy_duty_uses_even_millisecond_end_knots_only():
    y = np.zeros((1, 200, 4))
    y[0, 1:100:2, 1] = 1.0
    assert pc.duty(dict(mode=y))[0] == 1.0
    y[0, 3:100:4, 1] = 0.0
    assert pc.duty(dict(mode=y))[0] == 0.5


def test_group_priors_share_duplicate_paths_and_nested_holdout_ignores_changed_labels():
    routes = ["a", "a", "b", "c", "d"]
    rows = [dict(course=k, group="primary", seed="s1") for k in routes]
    np.testing.assert_allclose(pc.priors(rows), [0.5, 0.5, 1.0, 1.0, 1.0])
    f = loads(n=len(rows))
    f[:, :, 1] = 200.0
    x = np.tile(raw.snapshot(base_row()), (len(rows), 1))
    x[:, 0] += np.arange(len(rows)) * 4.0
    folds, cross = pc.nested(rows, x, pc.labels(f))
    f[:2, :, :] = [800.0, 500.0]
    folds2, cross2 = pc.nested(rows, x, pc.labels(f))
    assert folds["a"] == folds2["a"] and "a" not in folds["a"]["train"]
    for k in cross:
        for name, v in cross[k].items():
            np.testing.assert_allclose(v[:2], cross2[k][name][:2])


def test_extract_rejects_changed_logs(tmp_path):
    file = tmp_path / "log.csv"
    file.write_bytes(b"t,f\n0,1\n")
    digest = raw.digest(file)
    assert raw.table(file, digest, ["f"])["f"][0] == 1.0
    file.write_bytes(b"t,f\n0,9\n")
    with pytest.raises(ValueError):
        raw.table(file, digest, ["f"])


def test_signed_report_reconciles_frozen_native_audit_and_holds_out_all_routes():
    doc = json.loads(pc.OUT.read_bytes())
    assert doc["source_sha256"] == raw.digest(Path(pc.__file__))
    assert doc["extract_sha256"] == raw.digest(Path(raw.__file__))
    for stage, h in raw.SIGN.items():
        assert doc["inputs"][stage]["summary_sha256"] == h
    h = doc["horizons_ms"]["200"]
    assert h["accord_reference"]["matched_ticks"] == 18400
    assert h["accord_reference"]["sha256"] == raw.digest(
        Path("review/g1-accord/transition.json")
    )
    for sub in doc["horizons_ms"].values():
        assert not set(sub["new_routes"]).intersection(sub["training_routes"])
        assert len(sub["new_routes"]) == len(sub["training_routes"]) == 5
        assert sub["accord"]["all"]["trials"] == 560
        assert sub["pact"]["all"]["trials"] == 400
        for a, b in (
            ("all", "all"),
            ("gap", "new"),
            ("regression", "regression"),
            ("nongap", "nongap"),
        ):
            row = sub["accord"][a]
            assert row["plans"] == row["censored"] + sub["external"][b]["n"]
        for route, fold in sub["folds"].items():
            assert set(fold["train"]) == set(sub["training_routes"]) - {route}
