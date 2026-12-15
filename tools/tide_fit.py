"""Fit Tide vertical displacement using the sealed historical sender stream only."""

from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from tools import span_fit as prior
from tools.servo_stress import require
from tools.step_data import check, sha
from tools.train_step import write_json

RT = Path("tools/tide_rt")
WEIGHTS = RT / "vertical_weights.hpp"
REPORT = Path("review/g1-tide/fit.json")
ARC = Path("review/g1-arc/fit.json")
MS = np.array([24.0, 40.0, 60.0, 80.0, 100.0, 120.0, 136.0])
LAGS = (10, 30, 60)
SEED = 71249
STEPS = 2100
WIDTH = 46 + 3 * 26
LIMITS = (45.0, 60.0, 75.0, 90.0)
GAINS = (0.85, 1.0, 1.15)


def features(x):
    """Vectorized causal history with first-row replication for cold start."""
    z = x.astype(float)
    ticks = np.arange(len(z))
    # Reject pit returns and use the upper median, as in the Span terrain filter.
    scan = z[::10, 46:109]
    mask = np.abs(scan) < 0.18
    count = mask.sum(1)
    heights = np.sort(np.where(mask, scan, np.inf), axis=1)
    median = np.where(count >= 9, heights[np.arange(len(scan)), count // 2], 0.0)[
        ticks // 10
    ]
    cur = np.column_stack(
        [z[:, :24], z[:, 24:36] - z[:, :12], z[:, 36:43], z[:, 111], z[:, 115], median]
    )
    memory = np.column_stack([z[:, :24], z[:, 40], median])
    terms = [cur]
    for lag in LAGS:
        terms.append(memory - memory[np.maximum(0, ticks - lag)])
    return np.column_stack(terms)


def nearby(x):
    # Match Span's sender-time selection exactly, independent of future labels.
    t = np.arange(len(x))
    near = (x[:, 109] < x[:, 110]) & (x[:, 109] < 0.55) & (x[:, 110] > -0.45)
    recent = t - np.maximum.accumulate(np.where(near, t, -101)) <= 100
    return (
        recent & (x[:, 112] == 1) & (x[:, 111] <= 20) & (x[:, 115] <= 50) & (t % 4 == 0)
    )


def labels(height, ticks, ms=MS):
    """Future pose is only a supervised target. Censor each unavailable horizon."""
    target = ticks[:, None] + (ms.astype(int) // 2)
    value = height[target.clip(max=len(height) - 1)] - height[ticks, None]
    return np.where(target < len(height), value, np.nan)


def load():
    baseline = json.loads(prior.OUT.read_bytes())
    arc = json.loads(ARC.read_bytes())
    check(prior.CAPTURE / "index.json", baseline["capture_sha256"])
    check(prior.HISTORY / "summary.json", baseline["historical_sha256"])
    check(prior.MODEL, baseline["weights_sha256"])
    check(Path("tools/arc_rt/horizon.hpp"), arc["header_sha256"])
    check(Path("tools/arc_rt/horizon_weights.hpp"), arc["weights_sha256"])
    capture = json.loads((prior.CAPTURE / "index.json").read_bytes())
    require(
        capture["summary_sha256"] == baseline["historical_sha256"]
        and arc["capture_sha256"] == baseline["capture_sha256"]
        and arc["splits"] == baseline["splits"],
        "Historical inputs changed",
    )
    frozen = {(r["actor"], r["case"]): r for r in arc["episodes"]}
    samples = []
    for r in capture["episodes"]:
        record = frozen.pop((r["actor"], r["case"]))
        split = record["split"]
        require(
            record["features_sha256"] == r["features_sha256"]
            and r["course"] in baseline["splits"][split],
            "Split mismatch",
        )

        def verified(path, digest, dtype, columns):
            payload = path.read_bytes()
            require(sha256(payload).hexdigest() == digest, "Historical stream changed")
            return np.frombuffer(payload, dtype=dtype).reshape(-1, columns)

        x = verified(prior.CAPTURE / r["features"], r["features_sha256"], "<f4", 116)
        pose = verified(prior.HISTORY / r["pose"], r["pose_sha256"], "<f8", 37)
        require(
            len(pose) == len(x) + 1 == r["ticks"] + 1
            and np.isfinite(x).all()
            and np.isfinite(pose).all()
            and np.allclose(
                pose[:, 0], np.arange(len(pose)) * 0.002, atol=1e-8, rtol=0
            ),
            "Unaligned trajectory",
        )
        t = np.flatnonzero(nearby(x))
        samples.append(
            dict(
                split=split,
                x=x,
                z=pose[:, 3].copy(),
                near=t,
                course=r["course"],
                budget=record["actuator_ms"],
                alerts=record["adaptive"]["alarms"],
            )
        )
    require(
        not frozen
        and len(samples) == 246
        and all(
            sum(s["split"] == k for s in samples) == v
            for k, v in baseline["episodes"].items()
        ),
        "Missing history",
    )
    return baseline, samples


def examples(samples, split):
    rows = [s for s in samples if s["split"] == split and len(s["near"])]
    f = np.concatenate([features(s["x"])[s["near"]] for s in rows])
    y = np.concatenate([labels(s["z"], s["near"]) for s in rows])
    good = np.isfinite(y).any(1)
    return f[good], y[good]


def fit(features, targets):
    import torch
    from torch import nn

    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(SEED)
    mean = features.mean(0)
    scale = np.maximum(features.std(0), 0.001)
    x = torch.tensor(np.clip((features - mean) / scale, -5, 5), dtype=torch.float32)
    mask = torch.tensor(np.isfinite(targets), dtype=torch.float32)
    y = torch.tensor(np.nan_to_num(targets) * 1000 / MS, dtype=torch.float32)
    net = nn.Sequential(
        nn.Linear(WIDTH, 64),
        nn.SiLU(),
        nn.Linear(64, 32),
        nn.SiLU(),
        nn.Linear(32, len(MS)),
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.0025, weight_decay=0.012)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, STEPS, eta_min=0.00015)
    for _ in range(STEPS):
        i = torch.randint(len(x), (384,))
        residual = (net(x[i]) - y[i]) * mask[i]
        loss = (residual.square()).sum() / mask[i].sum()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
    model = dict(mean=mean, scale=scale)
    for j, layer in enumerate(net[::2]):
        model["w" + str(j)] = layer.weight.detach().numpy().astype(float)
        model["b" + str(j)] = layer.bias.detach().numpy().astype(float)
    return model


def raw(features, model):
    z = np.clip((features - model["mean"]) / model["scale"], -5.0, 5.0)
    for j in range(3):
        z = z @ model["w" + str(j)].T + model["b" + str(j)]
        if j < 2:
            z = z / (1.0 + np.exp(-np.clip(z, -60.0, 60.0)))
    return z * MS


def offsets(f, model):
    return (
        np.clip(raw(f, model) * model["gain"], -model["limit"], model["limit"]) * 0.001
    )


def calibrate(model, f, y):
    estimates = raw(f, model)
    curve = []
    for limit in LIMITS:
        for gain in GAINS:
            err = np.clip(estimates * gain, -limit, limit) - y * 1000
            score = float(np.sqrt(np.nanmean(err**2, axis=0)).mean())
            curve.append(dict(gain=gain, limit=limit, mean_knot_rmse_mm=score))
    choice = min(curve, key=lambda row: row["mean_knot_rmse_mm"])
    model.update(gain=choice["gain"], limit=choice["limit"])
    return curve


def header(model):
    lines = [
        "#pragma once",
        "// Generated by tools.tide_fit from historical observations.",
        "namespace tide::weights {",
    ]
    for name, v in dict(knots=MS, **model).items():
        key = "inline constexpr double " + name
        if isinstance(v, np.ndarray):
            lines.append(key + "[]={")
            a = v.ravel()
            for j in range(0, len(a), 8):
                lines.append(",".join(format(t, ".17g") for t in a[j : j + 8]) + ",")
            lines.append("};")
        else:
            lines.append(key + "=" + format(v, ".17g") + ";")
    return ("\n".join(lines) + "\n}\n").encode()


def run():
    baseline, samples = load()
    print("Loaded", len(samples), flush=True)
    model = fit(*examples(samples, "train"))
    curve = calibrate(model, *examples(samples, "calibrate"))
    blob = header(model)
    RT.mkdir(exist_ok=True, parents=True)
    if WEIGHTS.exists():
        require(WEIGHTS.read_bytes() == blob, "Frozen weights changed")
    else:
        WEIGHTS.write_bytes(blob)
    print("Frozen", sha(WEIGHTS), model["gain"], model["limit"], flush=True)
    return baseline, samples, model, curve


PROBE = r"""
#include "tools/tide_rt/vertical.hpp"
#include "tools/arc_rt/horizon.hpp"
#include "tools/span_future/predict.hpp"
#include <cstdint>
#include <cstdio>
#include <limits>

int main() {
    tide::Vertical v;
    arc::Horizon warning;
    std::uint32_t n{};
    while(std::fread(&n,sizeof(n),1,stdin)==1){
        float budget{};
        if(std::fread(&budget,sizeof(budget),1,stdin)!=1) return 1;
        std::array<float,116> x{};
        v.reset();
        warning.reset();
        if(v.predict(.08)!=0.) return 2;
        for(std::uint32_t i=0;i<n;++i){
            if(std::fread(x.data(),sizeof(float),116,stdin)!=116) return 3;
            v.update(x);
            const auto pulse=warning.step(x,budget,true);
            std::array<double,20> out{};
            for(int k=0;k<7;++k){
                const double dt=tide::weights::knots[k]*.001;
                out[k]=v.predict(dt);
                out[7+k]=span::future::predict(x,dt)[12];
            }
            out[14]=pulse.hit;
            out[15]=pulse.eta_ms;
            out[16]=v.predict(.001*pulse.eta_ms);
            out[17]=pulse.hit<0 ? 0. : span::future::predict(x,.001*pulse.eta_ms)[12];
            out[18]=v.predict(.0575);
            out[19]=v.predict(.131);
            if(std::abs(v.predict(.2)-v.predict(.136))>1.e-15 || v.predict(-1.)!=0. ||
               std::abs(v.predict(.012)-.5*v.predict(.024))>1.e-15 ||
               v.predict(std::numeric_limits<double>::quiet_NaN())!=0.) return 4;
            if(std::fwrite(out.data(),sizeof(double),out.size(),stdout)!=out.size()) return 5;
        }
        x[30]=std::numeric_limits<float>::quiet_NaN();
        v.update(x);
        if(v.predict(.08)!=0.) return 6;
    }
    return std::ferror(stdin) || std::ferror(stdout);
}
"""


def native(samples):
    sizes = [len(s["x"]) for s in samples]
    with tempfile.TemporaryDirectory() as tmp, tempfile.TemporaryFile() as stream:
        path = Path(tmp) / "probe"
        subprocess.run(
            [
                "g++",
                "-std=c++20",
                "-O3",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-ffp-contract=off",
                "-I.",
                "-x",
                "c++",
                "-",
                "-o",
                str(path),
            ],
            input=PROBE.encode(),
            check=True,
            timeout=90,
        )
        for s in samples:
            stream.write(len(s["x"]).to_bytes(4, "little"))
            stream.write(np.array(s["budget"], dtype="<f4").tobytes())
            stream.write(s["x"].astype("<f4", copy=False).tobytes())
        stream.seek(0)
        result = subprocess.run(
            [str(path)], stdin=stream, stdout=subprocess.PIPE, check=True, timeout=300
        )
    values = np.frombuffer(result.stdout, dtype="<f8").reshape(sum(sizes), 20)
    require(np.isfinite(values).all(), "Nonfinite C++ predictions")
    return np.split(values, np.cumsum(sizes)[:-1])


def interpolate(prediction, ms):
    """Linear interpolation in milliseconds anchored at zero and capped at 136 ms."""
    ms = np.broadcast_to(np.asarray(ms, dtype=float), (len(prediction),))
    ms = np.where(np.isfinite(ms), np.clip(ms, 0.0, MS[-1]), 0.0)
    knots = np.r_[0.0, MS]
    left = np.searchsorted(MS, ms)
    ratio = (ms - knots[left]) / (knots[left + 1] - knots[left])
    y = np.column_stack([np.zeros(len(prediction)), prediction])
    row = np.arange(len(prediction))
    a = y[row, left]
    return a + (y[row, left + 1] - a) * ratio


def verify(samples, model):
    native_rows = native([*samples, samples[0]])
    require(np.array_equal(native_rows[0], native_rows[-1]), "Reset leakage")
    error = 0.0
    alert_count = 0
    for s, r in zip(samples, native_rows[:-1], strict=True):
        pred = offsets(features(s["x"]), model)
        checks = np.column_stack(
            [
                pred,
                interpolate(pred, r[:, 15]),
                interpolate(pred, 57.5),
                interpolate(pred, 131.0),
            ]
        )
        actual = r[:, [0, 1, 2, 3, 4, 5, 6, 16, 18, 19]]
        error = max(error, float(np.max(np.abs(actual - checks))))
        alerts = np.flatnonzero(r[:, 14] >= 0)
        require(len(alerts) == s["alerts"], "Historical warning count changed")
        require(
            np.all((r[alerts, 15] >= 40) & (r[alerts, 15] <= 120)),
            "Warning horizon out of bounds",
        )
        alert_count += len(alerts)
        s["warning"] = alerts
        s["first_warning"] = alerts[:1]
        s["out"] = r
    require(error < 1.0e-10, "Native mismatch")
    return dict(
        episodes=len(samples),
        ticks=sum(len(s["x"]) for s in samples),
        alerts=alert_count,
        max_abs_error_m=error,
        queries_per_tick=10,
        reset_exact=True,
        bounds_checked=True,
    )


def quality(true, estimates):
    """All comparators share identical finite labels, including censored tails."""
    valid = np.isfinite(true)
    result = dict(samples=int(valid.sum()), censored=int((~valid).sum()))
    if not valid.any():
        return result
    selection = true[valid]
    result["descending_10mm"] = int((selection < -0.01).sum())
    for name, estimate in zip(("static", "span", "tide"), estimates, strict=True):
        diff = (estimate[valid] - selection) * 1000
        result[name] = dict(
            rmse_mm=float(np.sqrt(np.mean(diff**2))),
            mae_mm=float(np.mean(np.abs(diff))),
            p95_abs_mm=float(np.quantile(np.abs(diff), 0.95)),
            bias_mm=float(np.mean(diff)),
            over_10mm=int((diff > 10.0).sum()),
            sign_miss_10mm=int(((estimate[valid] >= 0.0) & (selection < -0.01)).sum()),
        )
    return result


def summary(samples, key):
    near = key == "near"
    rows = np.concatenate([s["out"][s[key]] for s in samples])
    truth = np.concatenate([labels(s["z"], s[key]) for s in samples])
    result = dict(
        episodes=len(samples),
        active_episodes=sum(len(s[key]) > 0 for s in samples),
        ticks=len(rows),
    )
    for j, ms in enumerate(MS):
        y = truth[:, j]
        result[str(int(ms))] = quality(
            y, [np.zeros_like(y), rows[:, j + 7], rows[:, j]]
        )
    if not near:
        targets = []
        for s in samples:
            t = s[key]
            eta = s["out"][t, 15]
            future = np.interp(
                t + 0.5 * eta, np.arange(len(s["z"])), s["z"], right=np.nan
            )
            targets.append(future - s["z"][t])
        y = np.concatenate(targets)
        result["eta"] = quality(y, [np.zeros_like(y), rows[:, 17], rows[:, 16]])
    return result


def evaluate(baseline, samples, model, curve):
    import torch

    cpp = verify(samples, model)
    keys = ("near", "warning", "first_warning")
    scores = {}
    for split in baseline["splits"]:
        selected = [s for s in samples if s["split"] == split]
        scores[split] = {k: summary(selected, k) for k in keys}
        for horizon in prior.HORIZONS:
            a = scores[split]["near"][str(horizon)]
            b = baseline["scores"][str(horizon)][split]
            require(
                a["samples"] == b["samples"]
                and abs(a["static"]["rmse_mm"] - b["static_height_mm"]) < 1e-8
                and abs(a["span"]["rmse_mm"] - b["fit_height_mm"]) < 1e-8,
                "Span baseline did not reproduce",
            )
    courses = {
        course: {
            k: summary([s for s in samples if s["course"] == course], k) for k in keys
        }
        for course in baseline["splits"]["holdout"]
    }
    report = dict(
        capture_sha256=baseline["capture_sha256"],
        historical_sha256=baseline["historical_sha256"],
        source_sha256=sha(Path(__file__)),
        header_sha256=sha(RT / "vertical.hpp"),
        weights_sha256=sha(WEIGHTS),
        arc_fit_sha256=sha(ARC),
        span_fit_sha256=sha(prior.OUT),
        span_header_sha256=sha(Path("tools/span_future/predict.hpp")),
        span_weights_sha256=baseline["weights_sha256"],
        splits=baseline["splits"],
        episodes=baseline["episodes"],
        torch=torch.__version__,
        numpy=np.__version__,
        seed=SEED,
        steps=STEPS,
        features=WIDTH,
        knots_ms=MS.tolist(),
        gain=model["gain"],
        limit_mm=model["limit"],
        calibration_curve=curve,
        cpp=cpp,
        scores=scores,
        holdout_courses=courses,
        scope="Historical Cadence sender stream, same route split as Arc and Span Future. Historical holdout has "
        "been studied previously. No Span, Tide, hardware or new-route samples were used for fitting.",
        labels="Predict world vertical displacement of pelvis in metres from sender time. Pose labels only. "
        "No contact indicators or actuator outcomes as inputs. Interpolate the pose for fractional warning ETA.",
        selection="Training and near selection follow Span's decimated near-edge gate. Unobserved tails are "
        "masked at each knot. Choose minimum mean knot RMSE on course 217, breaking ties by listed order. "
        "All native Arc adaptive warnings, including false warnings, and each episode's first warning are separate.",
        comparison="Same sample masks for static, frozen Span Future and Tide. Span clamps requests outside "
        "40 to 120 ms to its endpoint. Positive bias overestimates future height. Counts of sign misses include "
        "only downward shifts larger than 10 mm. One tick is 2 ms.",
    )
    write_json(REPORT, report)
    print(cpp, flush=True)
    for key in keys:
        row = scores["holdout"][key]
        print(key, row["ticks"], row.get("eta", row["80"]), flush=True)


if __name__ == "__main__":
    evaluate(*run())
