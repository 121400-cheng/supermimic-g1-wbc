"""Train Landing multi-horizon pelvis drift, tilt and instability using the sealed historical sender stream only."""

from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from tools import tide_fit as tide
from tools import span_fit as prior
from tools.servo_stress import require
from tools.step_data import check, sha
from tools.train_step import write_json

RT = Path("tools/landing_rt")
WEIGHTS = RT / "landing_weights.hpp"
REPORT = Path("review/g1-landing/pred.json")
ARC = Path("review/g1-arc/fit.json")
MS = np.array([160.0, 220.0, 280.0, 340.0, 400.0, 460.0, 640.0, 700.0, 760.0])
SEED = 312407
STEPS = 1680
WIDTH = 46 + 3 * 26 + 3
TEMPERATURES = (1.0, 1.25, 1.5, 1.75, 2.0)
SCALES = np.array([0.06, 0.07, 0.18])


def orientation(q):
    w, x, y, z = (q / np.linalg.norm(q, axis=1)[:, None]).T
    return np.column_stack(
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]
    )


def features(x):
    edge = x[:, 109:111].astype(float)
    visible = edge[:, 0] < edge[:, 1]
    return np.column_stack(
        [
            tide.features(x),
            np.where(visible[:, None], np.clip(edge, -1, 1), 0.0),
            visible.astype(float),
        ]
    )


def geometry(pose):
    w, x, y, z = (pose[:, 4:8] / np.linalg.norm(pose[:, 4:8], axis=1)[:, None]).T
    yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    return dict(
        pos=pose[:, 1:4].copy(),
        left=np.column_stack([-np.sin(yaw), np.cos(yaw)]),
        tilt=np.arccos(np.clip(orientation(pose[:, 4:8])[:, 2], -1, 1)),
    )


def labels(s, ticks, ms=MS):
    """Deltas use the sender pose as origin. Retain falls, censor routine endings."""
    ticks = np.asarray(ticks, dtype=int)
    offset = np.broadcast_to(
        np.rint(np.asarray(ms) / 2).astype(int), (len(ticks), np.asarray(ms).shape[-1])
    )
    end = len(s["pos"]) - 1
    target = ticks[:, None] + offset
    t = target.clip(max=end)
    delta = s["pos"][t] - s["pos"][ticks, None]
    lateral = np.einsum("ijk,ik->ij", delta[:, :, :2], s["left"][ticks])
    values = np.stack([lateral, delta[:, :, 2], s["tilt"][t]], axis=2)
    values[t != target] = np.nan
    future = (ticks[:, None] + np.arange(1, int(offset.max(initial=1)) + 1)).clip(
        max=end
    )
    all_delta = s["pos"][future] - s["pos"][ticks, None]
    dy = np.einsum("ijk,ik->ij", all_delta[:, :, :2], s["left"][ticks])
    exceeds = (
        (np.abs(dy) > 0.12) | (all_delta[:, :, 2] < -0.10) | (s["tilt"][future] > 0.43)
    )
    event = np.take_along_axis(
        np.maximum.accumulate(exceeds, axis=1), offset - 1, axis=1
    )
    event |= (target >= end) & bool(s["fall"])
    risk = np.where((target <= end) | event, event.astype(float), np.nan)
    return np.concatenate((values, risk[:, :, None]), axis=2)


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
        t = np.flatnonzero(tide.nearby(x))
        samples.append(
            dict(
                split=split,
                x=x,
                **geometry(pose),
                fall=r["fall"],
                actor=r["actor"],
                case=r["case"],
                near=t,
                csv=r["csv"],
                csv_sha256=r["csv_sha256"],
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
    y = np.concatenate([labels(s, s["near"]) for s in rows])
    good = np.isfinite(y).any((1, 2))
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
    scaled = targets.copy()
    scaled[:, :, :3] = np.clip(scaled[:, :, :3] / SCALES, -5, 5)
    y = torch.tensor(np.nan_to_num(scaled), dtype=torch.float32)
    net = nn.Sequential(
        nn.Linear(WIDTH, 64),
        nn.SiLU(),
        nn.Linear(64, 32),
        nn.SiLU(),
        nn.Linear(32, 4 * len(MS)),
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.0025, weight_decay=0.012)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, STEPS, eta_min=0.00015)
    for _ in range(STEPS):
        i = torch.randint(len(x), (384,))
        out = net(x[i]).reshape(-1, len(MS), 4)
        delta = (out[:, :, :3] - y[i, :, :3]) * mask[i, :, :3]
        cost = nn.functional.binary_cross_entropy_with_logits(
            out[:, :, 3:], y[i, :, 3:], reduction="none"
        )
        loss = (
            (torch.sqrt(1.0 + delta.square()) - 1).sum()
            + 1.2 * (cost * mask[i, :, 3:]).sum()
        ) / mask[i].sum()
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
    return z.reshape(-1, len(MS), 4)


def calibrate(model, f, y):
    prediction = raw(f, model)
    costs = []
    for temp in TEMPERATURES:
        scores = 1.0 / (1.0 + np.exp(-np.clip(prediction[:, :, 3] / temp, -60, 60)))
        scores = np.maximum.accumulate(scores, axis=1)
        costs.append(float(np.nanmean((scores - y[:, :, 3]) ** 2)))
    model.update(temperature=TEMPERATURES[np.argmin(costs)])
    return dict(temperature_grid=TEMPERATURES, brier=costs)


def header(model):
    lines = [
        "#pragma once",
        "// Generated by tools.landing_pred from historical observations.",
        "namespace landing::weights {",
    ]
    for name, v in dict(knots=MS, units=SCALES, **model).items():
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
    x, y = examples(samples, "train")
    print("training", len(x), np.nanmean(y[:, :, 3], axis=0), flush=True)
    model = fit(x, y)
    curve = calibrate(model, *examples(samples, "calibrate"))
    blob = header(model)
    RT.mkdir(exist_ok=True, parents=True)
    if WEIGHTS.exists():
        require(WEIGHTS.read_bytes() == blob, "Frozen weights changed")
    else:
        WEIGHTS.write_bytes(blob)
    print("Frozen", sha(WEIGHTS), model["temperature"], flush=True)
    return baseline, samples, model, curve


EARLY = Path("review/g1-reach/early.json")
PROBE = r"""
#include "tools/landing_rt/landing.hpp"
#include "tools/arc_rt/horizon.hpp"
#include "tools/reach_rt/early.hpp"
#include <cstdint>
#include <cstdio>
#include <limits>

int main(){
    landing::Forecast body;
    std::uint32_t n;
    while(std::fread(&n,sizeof(n),1,stdin)==1){
        float bus;
        if(std::fread(&bus,sizeof(bus),1,stdin)!=1)return 1;
        arc::Horizon old;
        reach::Early early;
        int near=0;
        body.reset();
        if(body.predict(.2).risk!=1.) return 2;
        std::array<float,116> x{};
        for(std::uint32_t t=0;t<n;++t){
            if(std::fread(x.data(),sizeof(float),116,stdin)!=116)return 3;
            body.step(x);
            if(near) --near;
            if(t%10==0 && x[109]<x[110] && x[109]<.40f && x[110]>-.34f)near=120;
            const bool permit=near && x[112]==1 && x[111]>=0 && x[111]<=20 &&
                              x[115]>=0 && x[115]+bus<60;
            const auto a=old.step(x,bus,true),b=early.step(x,permit);
            const auto h=a.hit>=0 ? a:b;
            std::array<double,54> out{};
            double last=0.;
            for(int i=0;i<12;++i){
                const double dt=i<9 ? landing::weights::knots[i]*.001 :
                    .001*((h.hit>=0 ? h.eta_ms : 83.25)+(i==9?120:i==10?300:600));
                const auto v=body.predict(dt);
                if(!(v.risk>=0. && v.risk<=1. && v.tilt_rad>=0. && v.tilt_rad<=1.6))return 4;
                if(i<9 && v.risk<last)return 5;
                last=v.risk;
                out[i*4]=v.dy_m; out[i*4+1]=v.dz_m; out[i*4+2]=v.tilt_rad; out[i*4+3]=v.risk;
            }
            out[48]=a.hit; out[49]=a.eta_ms;
            out[50]=b.hit; out[51]=b.eta_ms;
            out[52]=h.hit; out[53]=h.eta_ms;
            if(body.predict(1.).risk!=body.predict(.76).risk ||
               body.predict(.01).dy_m!=body.predict(.16).dy_m ||
               body.predict(-1.).risk!=1.)return 6;
            if(std::fwrite(out.data(),sizeof(double),out.size(),stdout)!=out.size())return 7;
        }
        x[0]=std::numeric_limits<float>::quiet_NaN();
        body.step(x);
        if(body.predict(.33).risk!=1.) return 8;
    }
    return std::ferror(stdin)?9:0;
}
"""


def native(samples):
    with (
        tempfile.TemporaryDirectory() as directory,
        tempfile.TemporaryFile() as source,
        tempfile.TemporaryFile() as sink,
    ):
        exe = Path(directory) / "probe"
        subprocess.run(
            [
                "g++",
                "-std=c++20",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-O3",
                "-ffp-contract=off",
                "-I.",
                "-Icpp_deploy/include",
                "-x",
                "c++",
                "-",
                "-o",
                str(exe),
            ],
            input=PROBE.encode(),
            check=True,
            timeout=90,
        )
        for s in samples:
            source.write(len(s["x"]).to_bytes(4, "little"))
            source.write(np.asarray(s["budget"], dtype="<f4").tobytes())
            source.write(s["x"].astype("<f4", copy=False).tobytes())
        source.seek(0)
        subprocess.run([str(exe)], stdin=source, stdout=sink, check=True, timeout=300)
        sink.seek(0)
        for s in samples:
            rows = np.fromfile(sink, dtype="<f8", count=len(s["x"]) * 54).reshape(
                len(s["x"]), 54
            )
            require(np.isfinite(rows).all(), "Invalid native predictions")
            yield rows
        require(not sink.read(1), "Unexpected native output")


OFFSETS = np.array([120.0, 300.0, 600.0])


def predict(x, model, eta):
    """Full-stream Python reference, including the non-decreasing cumulative risk."""
    values = raw(features(x), model)
    values[:, :, :3] = np.clip(
        values[:, :, :3] * SCALES, [-0.5, -0.5, 0], [0.5, 0.5, 1.6]
    )
    p = 1.0 / (
        1.0 + np.exp(-np.clip(values[:, :, 3] / model["temperature"], -60.0, 60.0))
    )
    values[:, :, 3] = np.maximum.accumulate(p, axis=1)
    t = np.clip(eta[:, None] + OFFSETS, MS[0], MS[-1])
    i = np.clip(MS.searchsorted(t), 1, len(MS) - 1)
    delta = (t - MS[i - 1]) / (MS[i] - MS[i - 1])
    j = np.arange(len(values))[:, None]
    query = values[j, i - 1] + delta[:, :, None] * (values[j, i] - values[j, i - 1])
    return np.concatenate([values, query], axis=1)


def touchdown(mask, tick):
    """CSV row k is the state at 2(k+1) ms. Exclude pre-existing load."""
    for k in range(max(1, tick), min(len(mask) - 4, tick + 200)):
        if not mask[k - 1] and mask[k : k + 5].all():
            return k + 1
    return None


def observed(s, tick, side):
    """Physics is opened only after compiling the native observational predictions."""
    import io

    raw = (prior.HISTORY / s["csv"]).read_bytes()
    require(sha256(raw).hexdigest() == s["csv_sha256"], "Load signal mismatch")
    f = io.BytesIO(raw)
    header = f.readline().decode("ascii").strip().split(",")
    names = ["t"] + [
        foot + "_" + unit
        for foot in ("left", "right")
        for unit in ("support", "support_fz", "pit")
    ]
    a = np.loadtxt(f, delimiter=",", usecols=[header.index(k) for k in names])
    require(
        len(a) == len(s["x"])
        and np.isfinite(a).all()
        and np.allclose(a[:, 0], 0.002 * (np.arange(len(a)) + 1), rtol=0, atol=1e-8),
        "Load clock mismatch",
    )
    i = 1 + 3 * side
    mask = (a[:, i] > 0) & (a[:, i + 1] >= 40.0)
    when = touchdown(mask, tick)
    return (
        when,
        bool(tick > 0 and mask[tick - 1]),
        bool(when is not None and a[when - 1, i + 2] > 0),
    )


def verify(samples, model):
    early = json.loads(EARLY.read_bytes())
    check(Path("tools/reach_rt/early.hpp"), early["header_sha256"])
    check(Path("tools/reach_rt/early_weights.hpp"), early["weights_sha256"])
    probe = native([*samples, samples[0]])
    peak = np.zeros(4)
    first = None
    total = {k: 0 for k in early["totals"]}
    for s in samples:
        rows = next(probe)
        if first is None:
            first = rows.copy()
        query = np.where(rows[:, 52] >= 0, rows[:, 53], 83.25)
        ref = predict(s["x"], model, query)
        output = rows[:, :48].reshape(-1, 12, 4)
        peak = np.maximum(peak, np.abs(ref - output).max((0, 1)))
        require(int((rows[:, 48] >= 0).sum()) == s["alerts"], "Changed Arc alerts")
        total[s["split"]] += int((rows[:, 50] >= 0).sum())
        ticks = s["alarm"] = np.flatnonzero(rows[:, 52] >= 0)
        eta = query[ticks]
        adaptive = np.flatnonzero(rows[:, 48] >= 0)[:1]
        match = adaptive[:0]
        delay = np.empty(0)
        s["matching"] = dict(previous=False, pit=False, error=delay)
        if len(adaptive):
            j = adaptive[0]
            when, previous, pit = observed(s, j, int(rows[j, 48]))
            if when is not None:
                match = adaptive
                delay = np.array([2 * (when - j)])
            s["matching"] = dict(previous=previous, pit=pit, error=delay - query[match])
        s["data"] = {}

        def pack(key, t, p, horizons):
            y = labels(s, t, horizons)
            current = np.arccos(np.clip(-s["x"][t, 41].astype(float), -1.0, 1.0))
            s["data"][key] = (p, y, current)

        pack("near", s["near"], output[s["near"], :9], MS)
        pack("alarm", ticks, output[ticks, 9:], eta[:, None] + OFFSETS)
        s["data"]["first"] = tuple(v[:1] for v in s["data"]["alarm"])
        s["data"]["later"] = tuple(v[1:] for v in s["data"]["alarm"])
        pack(
            "adaptive_first",
            adaptive,
            output[adaptive, 9:],
            query[adaptive, None] + OFFSETS,
        )
        pack("paired_eta", match, output[match, 9:], query[match, None] + OFFSETS)
        pack("load", match, output[match, 9:], delay[:, None] + OFFSETS)

    require(
        np.array_equal(first, next(probe)) and next(probe, None) is None,
        "State leakage",
    )
    require(
        all(n == early["totals"][key]["alarms"] for key, n in total.items()),
        "Changed Reach alarms",
    )
    require(peak.max() < 1e-10, "Native estimate mismatch")
    return dict(
        episodes=len(samples),
        ticks=sum(len(s["x"]) for s in samples),
        reset_exact=True,
        bounds_checked=True,
        queries_per_tick=12,
        peak_dy_error=float(peak[0]),
        peak_dz_error=float(peak[1]),
        peak_tilt_error=float(peak[2]),
        peak_risk_error=float(peak[3]),
        baseline_counts_checked=True,
    )


def classify(y, p, threshold):
    valid = p >= threshold
    correct = (y == 1) & valid
    return dict(
        selected=int(valid.sum()),
        true=int(correct.sum()),
        false=int((valid & ~correct).sum()),
        precision=float(y[valid].mean()) if valid.any() else None,
        recall=float(correct.sum() / y.sum()) if y.sum() else None,
    )


def reliability(y, p):
    if not len(p):
        return dict(samples=0)
    bins = np.minimum(np.floor(p * 5).astype(int), 4)
    evidence = []
    ece = 0.0
    for i in range(5):
        mask = bins == i
        if not mask.any():
            continue
        prediction = float(p[mask].mean())
        fraction = float(y[mask].mean())
        ece += float(np.mean(mask)) * abs(prediction - fraction)
        evidence.append(
            dict(bin=i, n=int(mask.sum()), mean=prediction, observed=fraction)
        )
    return dict(
        samples=len(y),
        positive=int(y.sum()),
        brier=float(np.mean((p - y) ** 2)),
        expected_calibration_error=ece,
        bins=evidence,
        threshold_50=classify(y, p, 0.5),
        threshold_70=classify(y, p, 0.7),
        threshold_90=classify(y, p, 0.9),
    )


def summarize(prediction, truth, tilt, prior_risk):
    result = dict(issued=len(prediction))
    for j, (key, scale) in enumerate(
        (("dy_mm", 1000.0), ("dz_mm", 1000.0), ("tilt_deg", 180.0 / np.pi))
    ):
        ok = np.isfinite(truth[:, j])
        if not ok.any():
            result[key] = dict(samples=0, censored=len(ok))
            continue
        observed = truth[ok, j]
        scored = prediction[ok, j]
        base = tilt[ok] if j == 2 else np.zeros(len(observed))
        err = np.abs(observed - scored) * scale
        result[key] = dict(
            samples=len(err),
            censored=int((~ok).sum()),
            mae=float(err.mean()),
            p90=float(np.quantile(err, 0.9)),
            hold_mae=float((np.abs(observed - base) * scale).mean()),
            bias=float((scored - observed).mean() * scale),
            predicted_abs_p50=float(np.quantile(np.abs(scored) * scale, 0.5)),
            predicted_abs_p90=float(np.quantile(np.abs(scored) * scale, 0.9)),
        )
    ok = np.isfinite(truth[:, 3])
    y = truth[ok, 3]
    p = prediction[ok, 3]
    score = reliability(y, p)
    score.update(censored=int((~ok).sum()), train_rate=prior_risk)
    if ok.any():
        score.update(
            train_brier=float(np.mean((prior_risk - y) ** 2)),
            tilt_now_brier=float(np.mean(((tilt[ok] > 0.43).astype(float) - y) ** 2)),
            p50=float(np.quantile(p, 0.5)),
            p90=float(np.quantile(p, 0.9)),
        )
    result["risk"] = score
    return result


def merged(samples, key):
    return tuple(
        np.concatenate(c) for c in zip(*(s["data"][key] for s in samples), strict=True)
    )


def metrics(selection, priors):
    errors = np.concatenate([s["matching"]["error"] for s in selection])
    result = dict(
        matching=dict(
            loaded=len(errors),
            already_loaded=sum(s["matching"]["previous"] for s in selection),
            pit=sum(s["matching"]["pit"] for s in selection),
            actual_minus_eta_ms=float(errors.mean()) if len(errors) else None,
            mae_ms=float(np.abs(errors).mean()) if len(errors) else None,
        )
    )
    for key, rates in priors.items():
        p, y, tilt = merged(selection, key)
        result[key] = {
            str(int(t)): summarize(p[:, i], y[:, i], tilt, rates[i])
            for i, t in enumerate(MS if key == "near" else OFFSETS)
        }
    return result


def assess(baseline, samples, model, curve):
    import torch

    proof = verify(samples, model)
    train = [s for s in samples if s["split"] == "train"]
    priors = {}
    for key in samples[0]["data"]:
        rates = np.nanmean(merged(train, key)[1][:, :, 3], axis=0)
        require(np.isfinite(rates).all(), "Missing train rate")
        priors[key] = rates.tolist()
    totals = {
        k: metrics([s for s in samples if s["split"] == k], priors)
        for k in baseline["splits"]
    }
    courses = {
        c: metrics([s for s in samples if s["course"] == c], priors)
        for c in baseline["splits"]["holdout"]
    }
    paths = [
        Path(tide.__file__),
        Path(prior.__file__),
        prior.OUT,
        ARC,
        EARLY,
        Path("tools/arc_rt/horizon.hpp"),
        Path("tools/arc_rt/horizon_weights.hpp"),
        Path("tools/reach_rt/early.hpp"),
        Path("tools/reach_rt/early_weights.hpp"),
    ]
    report = dict(
        source_sha256=sha(Path(__file__)),
        weights_sha256=sha(WEIGHTS),
        header_sha256=sha(RT / "landing.hpp"),
        capture_sha256=baseline["capture_sha256"],
        historical_sha256=baseline["historical_sha256"],
        dependencies={
            str(p.name) if p.is_absolute() else p.as_posix(): sha(p) for p in paths
        },
        splits=baseline["splits"],
        episodes=baseline["episodes"],
        seed=SEED,
        steps=STEPS,
        features=WIDTH,
        knots_ms=MS.tolist(),
        offsets_ms=OFFSETS.tolist(),
        temperature=model["temperature"],
        calibration=curve,
        torch=torch.__version__,
        numpy=np.__version__,
        cpp=proof,
        scores=totals,
        holdout_courses=courses,
        scope="Historical Cadence simulation only. Previously analyzed routes. No Landing run used. Conditional forecast under historical control, not a counterfactual response to a selected plan.",
        labels="Relative to sender pose, displacement left in initial heading, upward, and final pelvis tilt. Risk is any |dy|>0.12 m, dz<−0.10 m, tilt>0.43 rad or fall by horizon, sampled every 2 ms. Censor unavailable targets individually. Confirmed events remain positive.",
        training="Masked smooth L1-type regression plus binary cross-entropy, train-only normalization. Temperature by 217 mm calibration-route Brier. Clamp and linearly interpolate horizons. Use cumulative maximum for risks.",
        metrics="Near uses sender-relative knots. Other keys use offsets from alarm ETA. Arc takes precedence over Early. First means first union alarm in an episode. Adaptive_first uses only first Arc. Paired_eta restricts those to observed subsequent same-foot load. Load reuses those exact predictions against observed load plus offsets, never feeding actual load time to model.",
        matching="First new same-foot upward support >=40 N for five successive 2 ms samples, onset within 400 ms after first adaptive warning. Exclude any load already ongoing at sender, report its presence and later matches. Count pit onsets separately. Signed error is load onset minus ETA.",
        baselines="Keep initial displacement zero and instantaneous observed pelvis tilt. Constant risk from historical training events per subgroup and horizon is an offline comparison. Tilt-now flags instantaneous observed tilt above 0.43 rad.",
        limits="No independence between alarms on one trajectory. Alarms include false positives and controller rejections. Pose errors only where the trajectory still exists. Risk is cumulative, not the probability of falling after landing. Observed load does not certify foothold quality.",
    )
    write_json(REPORT, report)
    print("Native", proof, flush=True)
    for key, group in totals["holdout"].items():
        if key == "matching":
            print(key, group)
        elif key != "near":
            print(
                key,
                [
                    (
                        g["issued"],
                        g["risk"].get("positive"),
                        *(round(g["risk"][j], 4) for j in ("brier", "train_brier")),
                        *(
                            round(g[k][m], 2)
                            for k in ("dy_mm", "dz_mm", "tilt_deg")
                            for m in ("mae", "hold_mae")
                        ),
                    )
                    for g in group.values()
                ],
            )


if __name__ == "__main__":
    assess(*run())
