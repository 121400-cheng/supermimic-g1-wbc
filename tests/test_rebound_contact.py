"""Observer and label tests independent of untracked training logs."""
from pathlib import Path
import json
import shutil
import sys

import numpy as np
import pytest

from tools import fit_rebound as fit

ROOT = Path(__file__).resolve().parents[1]
RT = ROOT/"tools/rebound_rt"


def test_wall_priorities_and_exact_policy_clock():
    bits = np.zeros((71, 2, 3))
    bits[9, 0, :] = 1  # pit overrides wall and support
    bits[19, 0, 1] = 1
    bits[29:60, 0, 0] = 1  # clean support only after release window
    bits[40, 1, 1] = 1  # impact between decisions must be remembered
    y = fit.labels(bits)
    assert y[:, 0].tolist() == [3, 2, 4, 4, 1, 1, 0]
    assert y[:, 1].tolist() == [0, 0, 0, 0, 4, 4, 0]
    assert np.array_equal(fit.labels(bits[:41]), y[:4])
    bits[40, 1, 1] = -1
    with pytest.raises(ValueError):
        fit.labels(bits)


def test_event_detection_requires_current_wall():
    wall = np.zeros((81, 2), bool)
    wall[[0, 4, 9, 29, 55], 0] = True
    wall[79, 1] = True
    trigger = np.zeros((8, 2), bool)
    trigger[2:, 0] = True
    events = fit.events(wall, trigger)
    assert [e["observed_slots"] for e in events] == [2, 0, 1]
    assert [e["detection_ms"] for e in events] == [58, None, None]
    assert events[0]["duration_ms"] == 8


def test_mirrored_legs_use_shared_weights_and_no_invalid_edge_value():
    x = np.zeros((3, 999), np.float32)
    x[:, 321:327] = 1
    x[:, 327:333] = [1, -1, -1, 1, 1, -1]
    x[:, -2:] = [[-9, -9], [3, 1], [.2, .5]]
    features = fit.features(x)
    assert np.array_equal(features[:, 0], features[:, 1])
    assert np.array_equal(features[0], features[1])
    assert features[2, 0, 53] == 1
    with pytest.raises(ValueError):
        fit.features(x[:, :-1])


def test_published_contact_source_and_held_routes():
    report = json.loads((ROOT/"review/g1-rebound/contact.json").read_bytes())
    assert report["weights_sha256"] == fit.sha(RT/"contact_weights.hpp")
    assert report["observer_sha256"] == fit.sha(RT/"contact.hpp")
    assert report["code_sha256"] == fit.sha(Path(fit.__file__))
    assert report["wall_threshold"] == fit.TRIGGER
    assert set(report["training_courses"]).isdisjoint(report["holdout_courses"])
    assert report["train"]["episodes"] == 30 and report["holdout_gap"]["episodes"] == 12
    assert report["holdout"]["episodes"] == 18 and report["pit_supported"] is False
    assert report["cpp"]["frames"] == 12772 and report["cpp"]["trigger_exact"]
    for key in ("train", "holdout", "holdout_gap"):
        scores = report[key]
        matrix = np.array(scores["confusion"])
        assert matrix.sum() == scores["foot_slots"]
        assert not matrix[3].any() and not matrix[:, 3].any()
        events = scores["events"]
        assert events["hit"] <= events["with_decision"] <= events["total"]


def test_exported_observer_roundtrip_and_cpp(tmp_path):
    x = np.random.default_rng(415).standard_normal((40, 999)).astype(np.float32)
    model = fit.read_export(RT/"contact_weights.hpp")
    fit.export(model, tmp_path/"contact_weights.hpp")
    assert fit.sha(tmp_path/"contact_weights.hpp") == fit.sha(RT/"contact_weights.hpp")
    expected = fit.predict(model, x)
    assert (expected[:, :, 3] == 0).all()
    np.testing.assert_allclose(expected.sum(2), 1., rtol=0, atol=1.e-6)
    if shutil.which("g++") and sys.platform != "win32":
        shutil.copyfile(RT/"contact.hpp", tmp_path/"contact.hpp")
        native = fit.cpp_predict(x, tmp_path)
        np.testing.assert_allclose(native, expected, rtol=0, atol=2.e-5)
