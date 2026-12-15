"""Span exploratory future-pose fit. Historical Cadence trajectories only."""

from pathlib import Path

import numpy as np

from tools import eval_span as ev
from tools.servo_stress import require
from tools.step_data import check, sha
from tools.train_step import write_json

CAPTURE = Path("runs/g1_foresight/capture")
HISTORY = Path("runs/g1_cadence/eval")
MODEL = Path("tools/span_future/weights.hpp")
OUT = ev.REVIEW / "future.json"
HORIZONS = (40, 80, 120)
RIDGE = 0.005


def observations(x):
    return np.column_stack([x[:, :43], x[:, 111], x[:, 115]]).astype(float)


def select(x, pose, step):
    # Keep near-edge examples including short periods of missing terrain.
    near = np.flatnonzero(
        (x[:, 109] < x[:, 110]) & (x[:, 109] < 0.55) & (x[:, 110] > -0.45)
    )
    active = np.zeros(len(x), int)
    active[near] = 1
    active = np.convolve(active, np.ones(101, int), mode="full")[: len(x)]
    t = np.flatnonzero(
        (active > 0)
        & (x[:, 112] == 1)
        & (x[:, 111] <= 20)
        & (x[:, 115] <= 50)
        & (np.arange(len(x)) % 4 == 0)
    )
    t = t[t + step < len(pose)]
    # Supervised targets only. No future pose or event as inference input.
    q = pose[t + step, 8:20] - x[t, :12]
    dz = pose[t + step, 3] - pose[t, 3]
    return x[t], np.column_stack([q, dz])


def fit(x, y):
    z = observations(x)
    mean = z.mean(0)
    std = np.maximum(z.std(0), 1.0e-3)
    A = np.clip((z - mean) / std, -4.0, 4.0)
    offset = y.mean(0)
    W = np.linalg.solve(
        A.T @ A + RIDGE * len(A) * np.eye(A.shape[1]), A.T @ (y - offset)
    )
    return mean, std, offset, W


def predict(x, model):
    mean, std, offset, w = model
    return offset + np.clip((observations(x) - mean) / std, -4.0, 4.0) @ w


def blend(prior, regression):
    d = np.clip(regression[:, :12] - prior, -0.30, 0.30)
    return np.clip(prior + 0.8 * d, -0.60, 0.60), np.clip(
        regression[:, 12], -0.045, 0.045
    )


def summarize(x, y, h, model):
    dt = (0.7 * h + x[:, 111:112].astype(float)) * 0.001
    prior = np.clip(dt * x[:, 12:24], -0.36, 0.36)
    delta, dz = blend(prior, predict(x, model))

    def rmse(d):
        return float(1000 * np.sqrt(np.mean(np.square(d))))

    return dict(
        samples=len(x),
        prior_mrad=rmse(prior - y[:, :12]),
        fit_mrad=rmse(delta - y[:, :12]),
        static_height_mm=rmse(y[:, 12]),
        fit_height_mm=rmse(dz - y[:, 12]),
    )


def header(models):
    s = "#pragma once\n// Generated from historical trajectories with tools.span_fit.\nnamespace span::future {\n"
    for k, name in enumerate(("mean", "scale", "bias", "weight")):
        v = np.array([m[k].ravel() for m in models])
        s += "inline constexpr double " + name + "[3][" + str(v.shape[1]) + "]={\n"
        for row in v:
            s += "{" + ",".join(format(t, ".17g") for t in row) + "},\n"
        s += "};\n"
    return (s + "}\n").encode()


def run():
    fit_doc = ev.read(ev.prior_stage.REVIEW / "fit.json")
    idx = CAPTURE / "index.json"
    check(idx, fit_doc["capture_sha256"])
    doc = ev.read(idx)
    check(HISTORY / "summary.json", doc["summary_sha256"])
    parts = {(r["actor"], r["case"]): r["split"] for r in fit_doc["episodes"]}
    samples = {part: [] for part in fit_doc["splits"]}
    for r in doc["episodes"]:
        part = parts[r["actor"], r["case"]]
        require(r["course"] in fit_doc["splits"][part], "Split changed")
        a, b = CAPTURE / r["features"], HISTORY / r["pose"]
        check(a, r["features_sha256"])
        check(b, r["pose_sha256"])
        x = np.fromfile(a, dtype="<f4").reshape(-1, 116)
        pose = np.fromfile(b, dtype="<f8").reshape(-1, 37)
        require(len(pose) == len(x) + 1 == r["ticks"] + 1, "Bad capture")
        samples[part].append((x, pose))
    models = []
    scores = {}
    for ms in HORIZONS:
        groups = {}
        for part, episodes in samples.items():
            groups[part] = [
                np.concatenate(a)
                for a in zip(*(select(x, y, ms // 2) for x, y in episodes), strict=True)
            ]
        m = fit(*groups["train"])
        models.append(m)
        scores[str(ms)] = {k: summarize(*v, ms, m) for k, v in groups.items()}
    raw = header(models)
    MODEL.parent.mkdir(parents=True, exist_ok=True)
    if MODEL.exists():
        require(MODEL.read_bytes() == raw, "Weights changed")
    else:
        MODEL.write_bytes(raw)
    write_json(
        OUT,
        dict(
            scores=scores,
            weights_sha256=sha(MODEL),
            source_sha256=sha(Path(__file__)),
            splits=fit_doc["splits"],
            capture_sha256=sha(idx),
            historical_sha256=doc["summary_sha256"],
            episodes={k: len(v) for k, v in samples.items()},
            ridge=RIDGE,
            scope="Post hoc Span diagnostic, train only on historical Cadence training courses. 45 causal inputs to bounded joint and vertical pelvis displacement predictions. Historical holdout already studied by Arc. No current rollout as fitting data.",
        ),
    )
    print({k: v["holdout"] for k, v in scores.items()})


if __name__ == "__main__":
    run()
