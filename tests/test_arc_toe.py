"""Arc timing and first-alert geometry, including refusals and truncated windows."""

import numpy as np
import pytest

from tools import arc_toe as t


def test_forward_capsule_translation_units_if_available():
    scene = t.ev.ROOT / "gap209_offset94.mjb"
    if not scene.exists():
        pytest.skip("Historical Arc physics scene optional")
    mj = pytest.importorskip("mujoco")
    matrix = t.ev.read(t.ev.ROOT / "matrix.json")
    if matrix["protocol"]["mujoco"] != mj.__version__:
        pytest.skip("Archived G1 MuJoCo version required")
    t.check(scene, matrix["scenes"][scene.stem]["sha256"])
    model = mj.MjModel.from_binary_path(str(scene))
    d = mj.MjData(model)
    nominal = np.r_[0.0, model.qpos0]
    moved = nominal.copy()
    moved[1:4] += [0.002, -0.005, 0.001]
    for side in (0, 1):
        ids = t.toe.geometry(model, side)
        gap = t.toe.heights(model, d, ids, moved) - t.toe.heights(
            model, d, ids, nominal
        )
        np.testing.assert_allclose(gap, [1.0, 1.0, 2.0], atol=1e-9, rtol=0)


def test_nearest_same_foot_and_inclusive_boundaries():
    wall = np.zeros(180, bool)
    wall[[30, 34, 54, 75, 120, 179]] = True
    events = t.contact_events(wall)
    assert events == [(31, 55), (76, 76), (121, 121), (180, 180)]
    assert t.nearest_event(events, 11) == (31, 55)
    assert t.nearest_event(events, 12) is None
    assert t.nearest_event(events, 31) is None
    assert t.nearest_event(events, 32) == (76, 76)
    assert t.nearest_event([(91, 92)], 31) == (91, 92)
    assert t.nearest_event([(92, 92)], 31) is None
    assert t.nearest_event([], 31) is None
    signal = np.full(91, -1.0)
    assert t.first(signal) is None
    signal[[5, 55]] = 1
    assert t.first(signal) == (5, 1)
    signal[6] = 0
    with pytest.raises(ValueError, match="cooldown"):
        t.first(signal)


def test_contact_window_is_not_an_onset_window():
    wall = np.zeros(120, bool)
    wall[33:46] = True
    # Contact begins 12 ms earlier than Relay and persists throughout its window.
    x = t.window(wall, t.contact_events(wall), 10, 40)
    assert x["advanced"] and x["avoided"] and x["touch"] and not x["contact_free"]
    assert x["offset_ms"] == -12
    for dt in (-5, 0, 5):
        wall[:] = False
        wall[39 + dt] = True
        x = t.window(wall, t.contact_events(wall), 10, 40)
        assert x["nearby"] and x["touch"] and not x["avoided"]
    wall[:] = False
    wall[45] = True
    x = t.window(wall, t.contact_events(wall), 10, 40)
    assert x["avoided"] and x["contact_free"] and x["delayed"] and x["offset_ms"] == 12
    x = t.window(wall[:44], [], 10, 40)
    assert not x["complete"] and not x["avoided"] and not x["contact_free"]


def test_prefix_is_bit_exact_including_alarm_sample():
    a = np.zeros((80, 37))
    b = a.copy()
    b[35, 2] = -0.0
    assert np.array_equal(a, b)
    t.prefix(a, b, 34)
    for bad, alarm in [(b, 35), (b, None), (a[:33], 34)]:
        with pytest.raises(ValueError, match="pose divergence"):
            t.prefix(a, bad, alarm)


def example(n=100):
    f = np.zeros((n, 2), bool)
    d = {k: np.zeros(n) for k in t.CONTROL}
    for k in ("trigger", "adaptive"):
        d[k].fill(-1)
        d[k][10] = 0
    d["enabled"][:] = 1
    d["near"][:] = 1
    d["stage"][10:25] = 1
    d["ff"][12:25] = 2
    poses = np.zeros((n + 1, 37))
    poses[:, 0] = np.arange(n + 1) * 0.002
    return dict(
        ref=dict(
            actor="fixture_s1",
            passed=True,
            case="gap",
            group="primary",
            ticks=n,
            duration_s=0.2,
            fall=False,
            stop=False,
        ),
        poses=poses,
        d=d,
        good=np.arange(4, n),
        sent=np.arange(n - 4),
        wall=f.T,
        events=[t.contact_events(w) for w in f.T],
    )


def test_first_request_delivered_after_skip_or_not_at_all():
    a = example()
    out = t.first_control(a, 10, 0)
    assert out["first_move_ms"] == 32 and out["ff_requested"]
    a["sent"] = np.array([8, 11, 25, 60])
    a["good"] = a["sent"] + 5
    a["d"]["stage"][60:] = 1
    a["d"]["ff"][60:] = 1
    out = t.first_control(a, 10, 0)
    assert out["requested"] and out["first_move_ms"] is None


def test_rejected_and_censored_have_distinct_denominators():
    trials = {name: example() for name in ("relay", "cue", "swing")}
    trials["arc"] = example(37)
    trials["arc"]["ref"].update(fall=True, passed=False)
    trials["relay"]["events"][0] = [(41, 45)]
    cue = trials["cue"]["d"]
    cue["skip"][10] = 2
    cue["stage"][:] = cue["ff"][:] = 0
    trials["swing"]["poses"][40, 1] = 1.25
    row = t.compare("adaptive", trials, lambda side, p: p[1:4].copy())
    assert row["onset_ms"] == 82 and row["span_ms"] == 10 and row["short"]
    a = t.summarize([row], "arc")
    assert a["matched"] == a["loss"] == a["missing"] == a["censored"] == 1
    assert a["valid"] == a["avoided"] == 0 and a["median_toe_mm"] is None
    c = t.summarize([row], "cue")
    assert c["valid"] == c["rejected"] == c["no_correction"] == 1
    assert c["median_toe_mm"] == 0
    assert t.summarize([row], "swing")["median_toe_mm"] == 1.25
    assert t.paired([row], "swing", "arc")["valid"] == 0


def test_saved_geometry_is_complete_and_reproducible():
    doc = t.ev.read(t.REPORT)
    assert doc["source_sha256"] == t.sha(t.Path(t.__file__))
    assert doc["geometry_sha256"] == t.sha(t.Path(t.toe.__file__))
    assert len(doc["rows"]) == 120
    assert doc["stats"] == t.aggregate(doc["rows"])
    assert set(doc["outcomes"]) == set(t.ev.ARMS)
    assert all(v["n"] == 60 for v in doc["outcomes"].values())
    for mode, arms in t.FAMILIES.items():
        rows = [r for r in doc["rows"] if r["mode"] == mode]
        assert len({(r["case"], r["relay"]["actor"]) for r in rows}) == 60
        assert all(r["arms"][arm]["prefix_equal"] for arm in arms for r in rows)
        for arm in arms:
            s = doc["stats"][mode][arm]
            assert (
                s["matched"]
                == s["valid"] + s["missing"]
                == s["avoided"] + s["nearby"] + s["censored"]
            )
            assert s["n"] == s["no_alert"] + s["alerts"] == 60
            assert s["passed"] == doc["outcomes"][arm]["passed"]
            assert (
                s["matched_passed"] - s["relay_matched_passed"] == s["gain"] - s["loss"]
            )
