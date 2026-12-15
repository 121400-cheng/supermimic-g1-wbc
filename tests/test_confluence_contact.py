"""Local and CI checks. No private training cache, simulator or GPU required."""

import shutil
import sys

import numpy as np
import pytest
from tools import confluence_contact as cf, confluence_contact_model as cm
from tools import confluence_contact_score as cs, confluence_contact_stream as stream
from tools import bridge_contact as bridge, confluence_contact_native as native


def test_event_issue_needs_true_shared_tick_and_strict_latency():
    truth = np.zeros((1, 100), bool)
    truth[0, 10:15] = True
    pred = np.zeros_like(truth)
    pred[0, 8:12] = True
    issue = np.broadcast_to(cs.clock(10), truth.shape).copy()
    # An early invalid target in the same alarm span cannot provide lead credit.
    issue[0, 8] = 0
    e = cs.events(truth, pred, issue)
    assert (
        e["median_notice_ms"] == 10 and e["timely"]["8"] == 1 and e["timely"]["12"] == 0
    )
    issue[0, 10] = 14
    assert cs.events(truth, pred, issue)["timely"]["8"] == 0
    issue[0, 10] = 22
    with pytest.raises(ValueError, match="clock"):
        cs.events(truth, pred, issue)


def test_event_matching_one_to_one_and_no_credit_for_holes():
    truth = np.zeros((2, 100), bool)
    truth[0, 10:13] = truth[0, 18:22] = truth[1, 1] = truth[1, 3] = True
    pred = np.zeros_like(truth)
    pred[0, 11:19] = pred[1, 2] = True
    e = cs.events(truth, pred, np.zeros_like(truth, int))
    assert (e["hits"], e["misses"], e["false_alerts"]) == (1, 2, 1)


def test_launch_and_mid_ignore_later_values():
    model = cm.load()
    a = np.array([[0.1, 0.1, 0.1, 0.7, 50.0, 120.0]] * 4)
    for j, name in enumerate(cm.STAGES):
        for estimator in (
            lambda x: cm.probability(model, x, name),
            lambda x: cm.blend(x, name),
        ):
            damaged = a.copy()
            damaged[j + 2 :] = np.nan
            assert estimator(a) == estimator(damaged)
            damaged[j + 1, 0] = np.nan
            with pytest.raises(ValueError, match="prefix"):
                estimator(damaged)


class Prior:
    def predict(self, x):
        mode = np.zeros((1, 100, 4))
        mode[..., 0] = 0.25
        mode[..., 3] = 0.75
        return dict(mode=mode, force=np.ones((1, 10, 2)) * 150.0)


def setup_input():
    model, weights = cm.load(), bridge.load()["weights"]["bus"]
    x = bridge.bm.CENTER.copy()
    z = np.random.default_rng(7).random((100, bridge.data.D))
    return model, weights, x, z


def test_streaming_prefix_batch_parity_and_rejection():
    m, w, x, z = setup_input()
    s = stream.Stream(m, Prior(), w, x, 100)
    seen = {k: [] for k in cm.STAGES}
    full = cm.data.base(Prior(), w, x[None], z[None])[0]
    for i, frame in enumerate(z[:96]):
        for r in s.push(100 + i, frame):
            name = r["stage"]
            indices = r["target_ticks"] - 101
            seen[name].extend(indices)
            assert np.all(
                100 + cs.clock(cm.data.LEADS[cm.STAGES.index(name)])[indices] // 2
                == r["issue_tick"]
            )
            np.testing.assert_allclose(
                r["p"], cm.blend(full[indices], name), rtol=1e-5, atol=1e-6
            )
    assert all(q == list(range(100)) for q in seen.values())
    assert np.all(s.review >= 0)
    for stage, lead in zip(cm.STAGES, cm.data.LEADS, strict=True):
        k = int(cs.clock(lead)[65] // 2)
        r = cm.observe(m, Prior(), w, x, z[: k + 1], 65, stage)
        assert r["p"] == pytest.approx(cm.blend(full[65], stage), abs=1e-6)
        assert r["issue_ms"] == 2 * k and r["target_ms"] == 132
        with pytest.raises(ValueError, match="prefix"):
            cm.observe(m, Prior(), w, x, z[: k + 2], 65, stage)
    bad = stream.Stream(m, Prior(), w, x, 100)
    with pytest.raises(ValueError, match="clock"):
        bad.push(101, z[0])
    with pytest.raises(ValueError, match="Discard"):
        bad.push(100, z[0])
    z[0, 0] = np.nan
    with pytest.raises(ValueError, match="clock"):
        stream.Stream(m, Prior(), w, x, 0).push(0, z[0])


def test_calibration_recovery_and_stage_coverage():
    model = cm.load()
    assert sum(model["calibration"].values()) == 619
    assert model["choice"] == "blend"
    for name, g in [("primary", "grid"), ("blend", "blend_grid")]:
        best = max((r for r in model[g] if r["fpr"] <= 0.01), key=lambda r: r["score"])
        assert best == model[name]
        assert best["cut"] == sorted(best["cut"], reverse=True)
    assert model["blend"]["score"] > model["primary"]["score"]
    assert model["blend"]["cut"] == [0.75, 0.55, 0.55]
    d = cf.get(cf.MASKS)
    cf.verify_coverage(d, model)
    d["windows"]["reserve"].pop()
    with pytest.raises(ValueError, match="Incomplete"):
        cf.verify_coverage(d, model)


def test_old_and_new_scores_from_published_tick_masks():
    d = cf.summary(cf.get(cf.MASKS))
    assert d == cf.get(cf.OUT)
    assert not d["promote"] and not d["passed"] and d["shadow_only"]
    for name, panel in d["panels"].items():
        a = panel["all"]
        total = panel["n"] * 100
        changes = panel["warning_review"]
        assert total == sum(sum(v.values()) for v in changes.values())
        assert all(
            v["ticks"]["hits"] + v["ticks"]["misses"] == panel["positive"]
            for v in a.values()
        )
        for base in ["pulse", "bus_10"]:
            e = panel["paired"][base]
            assert (
                a[base]["ticks"]["hits"] + e["recovered"] - e["lost"]
                == a["selected"]["ticks"]["hits"]
            )
            assert (
                a[base]["ticks"]["false_alerts"] - e["cleared"] + e["new"]
                == a["selected"]["ticks"]["false_alerts"]
            )
        if name == "bridge":
            assert a["selected"]["events"]["timely"]["8"] == 50
            assert (
                a["selected"]["ticks"]["false_alerts"]
                > a["bus_10"]["ticks"]["false_alerts"]
            )
            assert a["near"]["ticks"]["misses"] == 443
            assert a["near"]["ticks"]["false_alerts"] == 153
    assert stream.verify()["rolling"]["n"] == 4370


def test_timing_coverage():
    assert native.verify()["targets"] == 4600


@pytest.mark.skipif(
    not shutil.which("g++") or sys.platform != "linux", reason="Linux C++20"
)
def test_compiled_branch_and_prefix_guard(tmp_path):
    m, w, x, z = setup_input()
    lib = Prior()
    lib.x = x[None]
    lib.h = 0.2
    lib.prior = np.ones(1)
    lib.bank = lib.predict(lib.x)
    kernel = native.Kernel(native.compile_kernel(tmp_path), lib, w, m)
    a = native.Window(kernel, x, 24)
    b = stream.Stream(m, lib, w, x, 24)
    for j in range(96):
        a.push(j + 24, z[j])
        b.push(j + 24, z[j])
        np.testing.assert_equal(a.issue, b.issue)
        np.testing.assert_equal(a.warning, b.warning)
        np.testing.assert_equal(a.review, b.review)
    broken = native.Window(kernel, x, 24)
    with pytest.raises(ValueError, match="prefix"):
        broken.push(25, z[0])
    with pytest.raises(ValueError, match="Discard"):
        broken.push(24, z[0])
