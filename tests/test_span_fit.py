"""Equivalence between the frozen Span estimator and the exploratory C++ planner."""

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import pytest

from tools import span_fit as fit, span_replay as replay


def exported():
    # Read the actual header compiled by the replay. No second set of weights.
    lines = fit.MODEL.read_text().splitlines()
    blocks = []
    for name, width in (("mean", 45), ("scale", 45), ("bias", 13), ("weight", 585)):
        i = lines.index(f"inline constexpr double {name}[3][{width}]={{")
        rows = np.stack([np.fromstring(v[1:-2], sep=",") for v in lines[i + 1 : i + 4]])
        assert rows.shape == (3, width) and np.isfinite(rows).all()
        blocks.append(rows)
    blocks[-1] = blocks[-1].reshape(3, 45, 13)
    return list(zip(*blocks, strict=True))


def estimate(x, ms, models):
    # The planner samples eta +/-16 ms. Outside the fitted interval only
    # regression is held at the nearest knot, the velocity prior uses actual dt.
    predictions = np.stack([fit.predict(x, m) for m in models])
    w = [np.interp(ms, fit.HORIZONS, v) for v in np.eye(3)]
    raw = np.einsum("k,kij->ij", w, predictions)
    dt = (0.7 * ms + x[:, 111:112].astype(float)) * 0.001
    prior = np.clip(dt * x[:, 12:24], -0.36, 0.36)
    delta, dz = fit.blend(prior, raw)
    return np.column_stack([delta, dz])


def packets():
    rng = np.random.default_rng(40120)
    x = rng.normal(size=(128, 116)).astype("<f4")
    x[:, 111] = rng.uniform(0, 20, len(x))
    x[:, 115] = rng.uniform(0, 50, len(x))
    x[0] = 0
    x[1:3, :43] = np.array([1, -1])[:, None] * np.finfo(np.float32).max
    x[3:5, 12:24] = np.array([-500, 500])[:, None]
    x[5, 111] = 20
    x[5, 115] = 50
    x[6, 111] = x[6, 115] = 1000
    return x


def test_export_training_boundaries_and_unused_inputs():
    doc = json.loads(fit.OUT.read_bytes())
    assert fit.sha(fit.MODEL) == doc["weights_sha256"]
    assert fit.sha(Path(fit.__file__)) == doc["source_sha256"]
    models = exported()
    assert fit.header(models) == fit.MODEL.read_bytes()
    assert all(np.min(m[1]) >= 1e-3 for m in models)
    courses = [name for subset in doc["splits"].values() for name in subset]
    assert len(set(courses)) == len(courses)
    x = packets()
    # Changing terrain, detector scores and selection flags must not change the fit.
    altered = x.copy()
    altered[:, 43:111] = 1e6
    altered[:, 112:115] = -1e6
    np.testing.assert_array_equal(fit.observations(x), fit.observations(altered))
    for ms in (24, 40, 56, 80, 104, 120, 136):
        y = estimate(x, ms, models)
        np.testing.assert_array_equal(y, estimate(altered, ms, models))
        assert np.isfinite(y).all()
        assert np.max(np.abs(y[:, :12])) <= 0.60 and np.max(np.abs(y[:, 12])) <= 0.045


def test_sampling_window_labels_and_no_future_features():
    # One near-edge sample at t=4 activates [4,104], with the final tick included.
    x = np.zeros((128, 116), np.float32)
    x[:, 0] = np.arange(len(x))
    x[4, 109:111] = [0.30, 0.45]
    x[:, 112] = 1
    x[8, 112] = 0
    x[12, 111] = 20.1
    x[16, 115] = 50.1
    x[20, 111] = 20
    x[20, 115] = 50
    pose = np.zeros((129, 37))
    pose[:, 3] = np.arange(len(pose)) * 0.01
    pose[:, 8:20] = np.arange(len(pose))[:, None] * 2
    a, y = fit.select(x, pose, 20)
    ids = np.array([4, *range(20, 105, 4)])
    np.testing.assert_array_equal(a, x[ids])
    np.testing.assert_allclose(y[:, 0], ids + 40)
    np.testing.assert_allclose(y[:, 1], 2 * (ids + 20))
    np.testing.assert_allclose(y[:, 12], 0.2)
    changed = pose.copy()
    changed[-1, 8:20] = 10000
    b, z = fit.select(x, changed, 40)
    original, target = fit.select(x, pose, 40)
    assert original[-1, 0] == 88
    np.testing.assert_array_equal(b, original)
    np.testing.assert_array_equal(z[:-1], target[:-1])
    assert z[-1, 1] != target[-1, 1]


def test_ridge_with_constant_channel_and_clipped_query():
    rng = np.random.default_rng(17)
    x = rng.normal(size=(256, 116)).astype("f4")
    x[:, 111] = 8
    y = rng.normal(size=(256, 13))
    model = fit.fit(x, y)
    assert model[1][-2] == 0.001
    np.testing.assert_allclose(model[3][-2], 0, atol=1e-15)
    q = np.repeat(x[:1], 2, axis=0)
    q[:, 0] = [100, 1000]
    pred = fit.predict(q, model)
    np.testing.assert_array_equal(pred[0], pred[1])


@pytest.fixture(scope="module")
def cpp(tmp_path_factory):
    if sys.platform != "linux" or not shutil.which("g++"):
        pytest.skip("Requires Linux C++20")
    tmp = tmp_path_factory.mktemp("span-estimator")
    # Exercise the same nonfinite packet guard used by the patched planner.
    planner = Path("tools/span_rt/planner.hpp")
    (tmp / "future_planner.hpp").write_text(
        replay.modify(planner.read_text(encoding="utf8"))
    )
    source = tmp / "test.cpp"
    source.write_text("""
#include "future_planner.hpp"
#include <cassert>
#include <iostream>
int main() {
    static_assert(sizeof(float)==4 && sizeof(double)==8);
    span::Planner planner;
    for (int index:{0,12,40,54,111,115}) for(float bad:{NAN,INFINITY,-INFINITY}){
        span::Packet x{};
        x[index]=bad;
        span::Info info;
        auto m=planner.step(x,0,80,8,true,true,true,info);
        assert(m.side<0 && m.stage==0 && m.rejected==0);
        for(float v:m.q)assert(v==0);
    }
    double ms=0;
    span::Packet x{};
    while(std::cin.read(reinterpret_cast<char*>(&ms),sizeof(ms))){
        if(!std::cin.read(reinterpret_cast<char*>(x.data()),sizeof(float)*x.size()))return 2;
        auto y=span::future::predict(x,ms*.001);
        std::cout.write(reinterpret_cast<char*>(y.data()),sizeof(double)*y.size());
    }
    return !std::cin.eof() || !std::cout;
}
""")
    exe = tmp / "test"
    subprocess.run(
        [
            "g++",
            "-std=c++20",
            "-O2",
            "-Wall",
            "-Werror",
            "-ffp-contract=off",
            "-I",
            planner.parent,
            "-I",
            "cpp_deploy/include",
            source,
            "-o",
            exe,
        ],
        check=True,
    )

    def invoke(x, ms):
        records = np.empty(len(x), dtype=[("ms", "<f8"), ("x", "<f4", (116,))])
        records["ms"] = ms
        records["x"] = x
        out = subprocess.run(
            [exe],
            input=records.tobytes(),
            stdout=subprocess.PIPE,
            check=True,
            timeout=30,
        )
        return np.frombuffer(out.stdout, dtype="<f8").reshape(len(x), 13)

    return invoke


def test_cpp_knots_interpolation_and_unseen_inputs(cpp):
    x = packets()
    models = exported()
    for ms in (
        24,
        39.999,
        40,
        40.001,
        56,
        64,
        79.999,
        80,
        80.001,
        96,
        104,
        119.999,
        120,
        120.001,
        136,
    ):
        actual = cpp(x, ms)
        np.testing.assert_allclose(actual, estimate(x, ms, models), atol=2e-14, rtol=0)
        assert np.isfinite(actual).all()
        assert (
            np.max(np.abs(actual[:, :12])) <= 0.60
            and np.max(np.abs(actual[:, 12])) <= 0.045
        )
    # Limits on the residual relative to the prior, including out-of-range inputs.
    center = cpp(x, 80)
    prior = np.clip(
        (0.056 + 0.001 * x[:, 111:112].astype(float)) * x[:, 12:24], -0.36, 0.36
    )
    assert np.max(np.abs(center[:, :12] - prior)) <= 0.240000000000001
    y = x.copy()
    y[:, 43:111] = 1000
    y[:, 112:115] = -1000
    np.testing.assert_array_equal(cpp(y, 80), center)
    # The edge samples clamp the learned head, but should not freeze the prior.
    assert np.max(np.abs(cpp(x, 24)[:, :12] - cpp(x, 40)[:, :12])) > 1e-5
    np.testing.assert_allclose(
        cpp(x, 136)[:, 12], cpp(x, 120)[:, 12], atol=2e-14, rtol=0
    )


@pytest.mark.skipif(
    os.getenv("SPAN_FIT_REPLAY") != "1",
    reason="Requires archived Cadence and Foresight observations",
)
def test_complete_archived_holdout(cpp):
    doc = json.loads(fit.OUT.read_bytes())
    index = fit.CAPTURE / "index.json"
    assert fit.sha(index) == doc["capture_sha256"]
    assert fit.sha(fit.HISTORY / "summary.json") == doc["historical_sha256"]
    models = exported()
    captures = []
    for r in json.loads(index.read_bytes())["episodes"]:
        if r["course"] not in doc["splits"]["holdout"]:
            continue
        a, b = fit.CAPTURE / r["features"], fit.HISTORY / r["pose"]
        assert fit.sha(a) == r["features_sha256"] and fit.sha(b) == r["pose_sha256"]
        x = np.fromfile(a, dtype="<f4").reshape(-1, 116)
        pose = np.fromfile(b, dtype="<f8").reshape(-1, 37)
        assert len(x) + 1 == len(pose) == r["ticks"] + 1
        captures.append((x, pose))
    assert len(captures) == doc["episodes"]["holdout"]
    for ms, model in zip(fit.HORIZONS, models, strict=True):
        x, y = (
            np.concatenate(v)
            for v in zip(*(fit.select(a, b, ms // 2) for a, b in captures), strict=True)
        )
        expected = doc["scores"][str(ms)]["holdout"]
        assert fit.summarize(x, y, ms, model) == pytest.approx(expected, rel=1e-11)
        actual = cpp(x, ms)
        ref = estimate(x, ms, models)
        np.testing.assert_allclose(actual, ref, atol=2e-14, rtol=0)
        print(ms, len(x), float(np.max(np.abs(actual - ref))))


def test_posthoc_interventions_are_isolated():
    plain = Path("tools/span_rt/planner.hpp").read_text(encoding="utf8")
    future = replay.modify(plain)
    floor = (
        json.loads(replay.ARC_EDGE.read_bytes())["stats"]["relay_before"][
            "median_shortfall_mm"
        ]
        * 0.001
    )
    assert replay.modify(plain, prior=True) == future.replace(
        ".012-clearance,.003,.021", f".012-clearance,{floor:.17g},.021"
    )
    assert replay.modify(plain, margin=True) != future
    with pytest.raises(ValueError, match="Isolate"):
        replay.modify(plain, margin=True, prior=True)
    with pytest.raises(ValueError, match="floor hook"):
        replay.modify(plain.replace(".003,.021", ".006,.021"), prior=True)
