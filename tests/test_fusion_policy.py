"""Clock, geometry and promotion checks, independent of local experiment artifacts."""
import copy

import numpy as np
import pytest

from fusion_policy import corrections, filter_history, measure, UNAVAILABLE
from tools import report_fusion as rf


def scan(*depressions):
    a = np.zeros((len(depressions), 7, 9), dtype=np.float32)
    for i, cols in enumerate(depressions):
        a[i, :, list(cols)] = -.6
    return a.reshape(-1, 63)


def test_stripe_support_and_occlusion():
    s = scan([3, 4], [], [1, 3], [6, 7, 8], [2, 3, 4, 5], [3], [3], [3])
    s[0].reshape(7, 9)[1:3, 3:5] = 0
    s[5].reshape(7, 9)[1:4, 4] = -.18
    s[6].reshape(7, 9)[1:4, 3] = -.38
    s[7, 9] = np.nan
    raw = measure(s)
    np.testing.assert_allclose(raw[0], [.1375, .4875], atol=1e-7)
    assert (raw[1:] == UNAVAILABLE).all()


def test_constant_velocity_causality_and_window():
    scans = scan(*([[5]]*7))
    ts = np.arange(7)*20000
    v = [.8]*7
    out = filter_history(scans, v, ts, ts)
    np.testing.assert_allclose(measure(scans)-out, np.repeat(np.minimum(np.arange(7), 4)[:, None]*.008, 2, 1),
                               atol=1e-7)
    np.testing.assert_array_equal(filter_history(scans[:3], v[:3], ts[:3], ts[:3]), out[:3])
    scans[4] = 0
    new = filter_history(scans, v, ts, ts)
    np.testing.assert_array_equal(out[:4], new[:4])
    assert (new[4] == UNAVAILABLE).all()
    np.testing.assert_array_equal(new[5], out[0])


def test_missing_stale_out_of_order_and_duplicate():
    s = scan(*([[4]]*9))
    now = np.arange(9)*20000
    stamp = [0, 0, 40000, 40000, 40000, 40000, 40000, 145000, -1]
    result = filter_history(s, [.8]*9, now, stamp)
    # At t=40 ms, the previous two decisions contribute one acquisition at t=0.
    np.testing.assert_allclose(measure(s)[:4]-result[:4], np.repeat(
        np.array([0, .016, .016, .032])[:, None], 2, axis=1), atol=1.e-7)
    assert (result[5] != UNAVAILABLE).all() and (result[6:] == UNAVAILABLE).all()
    s[3] = scan([5])[0]
    result = filter_history(s, [.8]*9, now, stamp)
    assert (result[3] == UNAVAILABLE).all()
    backwards = filter_history(s[:3], [.8]*3, now[:3], [0, 20000, 18000])
    assert (backwards[-1] == UNAVAILABLE).all()
    with pytest.raises(ValueError):
        filter_history(s, [.8]*9, now.astype(float), stamp)


def test_invalid_edges_suppress_the_frozen_delta():
    obs = np.zeros((4, 997), np.float32)
    obs[:, 934:] = scan(*([[3]]*4))
    obs[:, [930, 933]] = [.8, .73]
    edges = measure(obs[:, 934:])
    edges[1] = UNAVAILABLE
    edges[2] = edges[0, ::-1]
    edges[3] += .36
    phase = np.zeros((4, 2, 6), np.float32)
    phase[:, :, 2] = .24
    out = corrections(phase, obs, edges, .125, .065)
    assert out["enabled"].tolist() == [True, False, False, False]
    assert out["delta"][0].any() and not out["delta"][1:].any()


def test_screen_keeps_noise_disjoint_and_rejects_a_fall():
    rows = []
    for c in rf.ev.matrix():
        for a in rf.ev.ACTORS:
            f = a.startswith("fusion_") and c["split"] == "holdout"
            rows.append(dict(c, actor=a, passed=True, clean_pass=f, fall=False, stop=False, drop=False,
                             wall=False, pit=False, wall_ms=0, csv_sha256="same", servo_sha256="same",
                             profile="noise" if c.get("stress") else c["profile"]))
    s = rf.summarize(rows)
    assert [s["gap_"+k]["n"] for k in ("regression", "primary", "noise")] == [20, 20, 10]
    replay = dict(nongap_active_frames=0, max_deployed_delta_rad=.12, max_actor_error=0,
                  max_target_error_rad=0, max_composition_error_rad=0, max_deployed_error_rad=0)
    assert rf.decide(s, replay)["meets_screen"]
    invalid = copy.deepcopy(s)
    invalid["gap_noise"]["paired"]["fusion_vs_step"]["fall"]["net"] = 1
    assert not rf.decide(invalid, replay)["meets_screen"]
    with pytest.raises(ValueError):
        rf.paired(rows[:-1])
    with pytest.raises(ValueError):
        rf.paired(rows + rows[:1])
    rows[0]["speed_cm_s"] += 1
    with pytest.raises(ValueError):
        rf.paired(rows)
