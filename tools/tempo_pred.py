"""Train Tempo forward progress, slowdown and renewed support predictions using the sealed historical sender stream only."""

from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from tools import landing_pred as previous
from tools import span_fit as prior
from tools.servo_stress import require
from tools.step_data import check, sha
from tools.train_step import write_json

RT = Path("tools/tempo_rt")
WEIGHTS = RT / "forecast_weights.hpp"
REPORT = Path("review/g1-tempo/pred.json")
ARC = Path("review/g1-arc/fit.json")
MS = np.array(
    [
        340.0,
        400.0,
        460.0,
        550.0,
        640.0,
        700.0,
        760.0,
        850.0,
        940.0,
        1000.0,
        1060.0,
        1160.0,
    ]
)
SEED = 312537
STEPS = 1690
WIDTH = previous.WIDTH + 2 + 3 * 7
TEMPERATURES = (1.0, 1.25, 1.5, 1.75, 2.0)
SCALES = np.array([0.25, 0.40])
GAINS = (0.45, 0.65, 0.85, 1.0)
OFFSETS = np.array([300.0, 600.0, 900.0])


def features(x):
    base = previous.features(x)
    a = x[:, 39:45].astype(float)
    frame = np.column_stack([a[:, [0, 2, 3, 4, 5]], base[:, -3:-1]])
    t = np.arange(len(frame))
    return np.column_stack(
        [base, a[:, 4:6]]
        + [frame - frame[np.maximum(t - lag, 0)] for lag in (30, 60, 120)]
    )


def load_counts(mask):
    """Cumulative new 5-sample contacts by onset tick, with a leading t=0 row."""
    result = np.zeros((len(mask) + 1, 2), dtype=int)
    runs = np.lib.stride_tricks.sliding_window_view(mask, 6, axis=0)
    result[2 : len(mask) - 3] = (~runs[:, :, 0]) & runs[:, :, 1:].all(axis=2)
    return np.cumsum(result, axis=0)


def physical(s):
    """Physical logs provide offline labels only."""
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
    s["contacts"] = (a[:, [1, 4]] > 0) & (a[:, [2, 5]] >= 40.0)
    s["pit"] = a[:, [3, 6]] > 0
    s["counts"] = load_counts(s["contacts"])


def observed(s, tick, side):
    mask = s["contacts"][:, side]
    when = previous.touchdown(mask, tick)
    return (
        when,
        bool(tick > 0 and mask[tick - 1]),
        bool(when is not None and s["pit"][when - 1, side]),
    )


def load():
    baseline, samples = previous.load()
    for sample in samples:
        physical(sample)
    return baseline, samples


def labels(s, ticks, ms=MS):
    """dx in sender heading. vx is average progress over the last 100 ms."""
    ticks = np.asarray(ticks, dtype=int)
    offset = np.broadcast_to(
        np.rint(np.asarray(ms) / 2).astype(int), (len(ticks), np.asarray(ms).shape[-1])
    )
    end = len(s["pos"]) - 1
    goal = ticks[:, None] + offset
    t = goal.clip(max=end)
    basis = s["left"][ticks, ::-1] * [1.0, -1.0]

    def forward(origin):
        return np.einsum(
            "ijk,ik->ij", (s["pos"][t] - s["pos"][origin])[:, :, :2], basis
        )

    dx = forward(ticks[:, None])
    speed = forward(np.maximum(t - 50, 0)) / 0.1
    dx[t != goal] = np.nan
    speed[t != goal] = np.nan
    risk = previous.labels(s, ticks, ms)[:, :, 3]
    fell = (goal >= end) & bool(s["fall"])
    slow = np.where(
        fell,
        1.0,
        np.where(
            goal <= end, dx <= (s["x"][ticks, None, 42] - 0.20) * offset * 0.002, np.nan
        ),
    )
    both = (s["counts"][np.maximum(0, t - 4)] > s["counts"][ticks, None]).all(axis=2)
    support = np.where((goal <= end) | both | fell, both.astype(float), np.nan)
    return np.stack([dx, speed, risk, slow, support], axis=2)


def examples(samples, split):
    rows = [s for s in samples if s["split"] == split and len(s["near"])]
    f = np.concatenate([features(s["x"])[s["near"]] for s in rows])
    y = np.concatenate([labels(s, s["near"]) for s in rows])
    good = np.isfinite(y).any((1, 2))
    # Regress velocity residuals against the current sender command.
    y[:, :, 0] /= MS * 0.001
    y[:, :, :2] -= f[:, None, 42, None]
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
    scaled[:, :, :2] = np.clip(scaled[:, :, :2] / SCALES, -5, 5)
    y = torch.tensor(np.nan_to_num(scaled), dtype=torch.float32)
    net = nn.Sequential(
        nn.Linear(WIDTH, 64),
        nn.SiLU(),
        nn.Linear(64, 32),
        nn.SiLU(),
        nn.Linear(32, 5 * len(MS)),
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.0025, weight_decay=0.012)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, STEPS, eta_min=0.00015)
    for _ in range(STEPS):
        i = torch.randint(len(x), (384,))
        out = net(x[i] + 0.035 * torch.randn_like(x[i])).reshape(-1, len(MS), 5)
        delta = (out[:, :, :2] - y[i, :, :2]) * mask[i, :, :2]
        cost = nn.functional.binary_cross_entropy_with_logits(
            out[:, :, 2:], y[i, :, 2:], reduction="none"
        )
        loss = (
            (torch.sqrt(1.0 + delta.square()) - 1).sum()
            + 0.75 * (cost * mask[i, :, 2:]).sum()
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
    return z.reshape(-1, len(MS), 5)


def probabilities(z, temps):
    p = 1.0 / (1.0 + np.exp(-np.clip(z / temps, -60.0, 60.0)))
    p[:, :, [0, 2]] = np.maximum.accumulate(p[:, :, [0, 2]], axis=1)
    return p


def calibrate(model, f, y):
    output = raw(f, model)
    brier = np.array(
        [
            np.nanmean(
                (probabilities(output[:, :, 2:], temp) - y[:, :, 2:]) ** 2, axis=(0, 1)
            )
            for temp in TEMPERATURES
        ]
    )
    mae = np.array(
        [
            np.nanmean(np.abs(output[:, :, :2] * SCALES * g - y[:, :, :2]), axis=(0, 1))
            for g in GAINS
        ]
    )
    model.update(
        temps=np.array(TEMPERATURES)[np.argmin(brier, axis=0)],
        gain=np.array(GAINS)[np.argmin(mae, axis=0)],
    )
    return dict(
        temperature_grid=TEMPERATURES,
        brier=brier.tolist(),
        gain_grid=GAINS,
        mae=mae.tolist(),
    )


def header(model):
    lines = [
        "#pragma once",
        "// Generated by tools.tempo_pred from historical observations.",
        "namespace tempo::weights {",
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
    print("training", len(x), np.nanmean(y[:, :, 2:], axis=0), flush=True)
    model = fit(x, y)
    curve = calibrate(model, *examples(samples, "calibrate"))
    blob = header(model)
    RT.mkdir(exist_ok=True, parents=True)
    if WEIGHTS.exists():
        require(WEIGHTS.read_bytes() == blob, "Frozen weights changed")
    else:
        WEIGHTS.write_bytes(blob)
    print("Frozen", sha(WEIGHTS), model["temps"], model["gain"], flush=True)
    return baseline, samples, model, curve


EARLY = Path("review/g1-reach/early.json")
PROBE = r"""
#include "tools/tempo_rt/forecast.hpp"
#include "tools/landing_rt/landing.hpp"
#include "tools/arc_rt/horizon.hpp"
#include "tools/reach_rt/early.hpp"
#include <cstdint>
#include <cstdio>
#include <limits>

int main(){
    tempo::Forecast body;
    std::uint32_t n;
    while(std::fread(&n,sizeof(n),1,stdin)==1){
        float bus;
        if(std::fread(&bus,sizeof(bus),1,stdin)!=1)return 1;
        arc::Horizon old;
        landing::Forecast baseline;
        reach::Early early;
        int near=0;
        body.reset();
        if(body.predict(.2).risk!=1.) return 2;
        std::array<float,116> x{};
        for(std::uint32_t t=0;t<n;++t){
            if(std::fread(x.data(),sizeof(float),116,stdin)!=116)return 3;
            body.step(x);
            baseline.step(x);
            if(near) --near;
            if(t%10==0 && x[109]<x[110] && x[109]<.40f && x[110]>-.34f)near=120;
            const bool permit=near && x[112]==1 && x[111]>=0 && x[111]<=20 &&
                              x[115]>=0 && x[115]+bus<60;
            const auto a=old.step(x,bus,true),b=early.step(x,permit);
            const auto h=a.hit>=0 ? a:b;
            std::array<double,96> out{};
            double last=0.,support=0.;
            for(int i=0;i<15;++i){
                const double dt=i<12 ? tempo::weights::knots[i]*.001 :
                    .001*((h.hit>=0 ? h.eta_ms : 83.25)+(i==12?300:i==13?600:900));
                const auto v=body.predict(dt);
                out[81+i]=dt<=.760000001 ? baseline.predict(dt).risk : -1.;
                if(!(v.risk>=0. && v.risk<=1. && v.slow>=0. && v.slow<=1. && v.support>=0. && v.support<=1.))return 4;
                if(i<12 && (v.risk<last || v.support<support))return 5;
                last=v.risk;support=v.support;
                out[i*5]=v.dx_m; out[i*5+1]=v.vx_mps; out[i*5+2]=v.risk;
                out[i*5+3]=v.slow; out[i*5+4]=v.support;
            }
            out[75]=a.hit; out[76]=a.eta_ms;
            out[77]=b.hit; out[78]=b.eta_ms;
            out[79]=h.hit; out[80]=h.eta_ms;
            if(body.predict(1.5).risk!=body.predict(1.16).risk ||
               body.predict(.01).dx_m!=body.predict(.34).dx_m ||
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
            rows = np.fromfile(sink, dtype="<f8", count=len(s["x"]) * 96).reshape(
                len(s["x"]), 96
            )
            require(np.isfinite(rows).all(), "Invalid native predictions")
            yield rows
        require(not sink.read(1), "Unexpected native output")


def predict(x, model, eta):
    z = raw(features(x), model)
    y = np.empty_like(z)
    y[:, :, :2] = np.clip(
        x[:, None, 42, None].astype(float) + z[:, :, :2] * SCALES * model["gain"],
        -1.5,
        2.5,
    )
    y[:, :, 0] *= MS * 0.001
    y[:, :, 2:] = probabilities(z[:, :, 2:], model["temps"])
    t = np.clip(eta[:, None] + OFFSETS, MS[0], MS[-1])
    i = np.clip(MS.searchsorted(t), 1, len(MS) - 1)
    delta = (t - MS[i - 1]) / (MS[i] - MS[i - 1])
    j = np.arange(len(y))[:, None]
    query = y[j, i - 1] + delta[:, :, None] * (y[j, i] - y[j, i - 1])
    return np.concatenate([y, query], axis=1)


def verify(samples, model):
    early = json.loads(EARLY.read_bytes())
    check(Path("tools/reach_rt/early.hpp"), early["header_sha256"])
    check(Path("tools/reach_rt/early_weights.hpp"), early["weights_sha256"])
    probe = native([*samples, samples[0]])
    peak = np.zeros(5)
    first = None
    total = {k: 0 for k in early["totals"]}
    for s in samples:
        rows = next(probe)
        if first is None:
            first = rows.copy()
        query = np.where(rows[:, 79] >= 0, rows[:, 80], 83.25)
        ref = predict(s["x"], model, query)
        output = rows[:, :75].reshape(-1, 15, 5)
        peak = np.maximum(peak, np.abs(ref - output).max((0, 1)))
        require(int((rows[:, 75] >= 0).sum()) == s["alerts"], "Changed Arc alerts")
        total[s["split"]] += int((rows[:, 77] >= 0).sum())
        ticks = s["alarm"] = np.flatnonzero(rows[:, 79] >= 0)
        eta = query[ticks]
        adaptive = np.flatnonzero(rows[:, 75] >= 0)[:1]
        match = adaptive[:0]
        delay = np.empty(0)
        s["matching"] = dict(previous=False, pit=False, error=delay)
        if len(adaptive):
            j = adaptive[0]
            when, previous, pit = observed(s, j, int(rows[j, 75]))
            if when is not None:
                match = adaptive
                delay = np.array([2 * (when - j)])
            s["matching"] = dict(previous=previous, pit=pit, error=delay - query[match])
        s["data"] = {}

        def pack(key, t, p, horizons):
            y = labels(s, t, horizons)
            # Preserve the pre-landing baseline on the measured-load comparison.
            cmd = s["x"][t, 42].astype(float)
            selection = slice(0, 12) if key == "near" else slice(12, 15)
            prediction_times = MS if key == "near" else query[t, None] + OFFSETS
            command = np.empty_like(p[:, :, :2])
            command[:, :, 0] = cmd[:, None] * prediction_times * 0.001
            command[:, :, 1] = cmd[:, None]
            s["data"][key] = (p, y, command, rows[t, 81:96][:, selection])

        pack("near", s["near"], output[s["near"], :12], MS)
        pack("alarm", ticks, output[ticks, 12:], eta[:, None] + OFFSETS)
        s["data"]["first"] = tuple(v[:1] for v in s["data"]["alarm"])
        s["data"]["later"] = tuple(v[1:] for v in s["data"]["alarm"])
        pack(
            "adaptive_first",
            adaptive,
            output[adaptive, 12:],
            query[adaptive, None] + OFFSETS,
        )
        pack("paired_eta", match, output[match, 12:], query[match, None] + OFFSETS)
        pack("load", match, output[match, 12:], delay[:, None] + OFFSETS)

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
        queries_per_tick=15,
        peak_dx_error=float(peak[0]),
        peak_speed_error=float(peak[1]),
        peak_risk_error=float(peak[2]),
        peak_slow_error=float(peak[3]),
        peak_support_error=float(peak[4]),
        baseline_counts_checked=True,
    )


def summarize(pred, truth, command, old_risk, rates):
    result = dict(issued=len(pred))
    for j, (name, scale) in enumerate((("dx_mm", 1000.0), ("vx_mps", 1.0))):
        ok = np.isfinite(truth[:, j])
        if not ok.any():
            result[name] = dict(samples=0, censored=len(ok))
            continue
        estimate = pred[ok, j]
        y = truth[ok, j]
        cmd = command[ok, j]
        err = scale * (estimate - y)
        base = scale * (cmd - y)
        result[name] = dict(
            samples=len(err),
            censored=int((~ok).sum()),
            mae=float(np.abs(err).mean()),
            bias=float(err.mean()),
            p90=float(np.quantile(np.abs(err), 0.9)),
            command_mae=float(np.abs(base).mean()),
            command_bias=float(base.mean()),
            model_wins=int(np.sum(np.abs(err) < np.abs(base))),
            predicted_mean=scale * float(estimate.mean()),
            observed_mean=scale * float(y.mean()),
        )
    for j, key in enumerate(("risk", "slow", "support")):
        ok = np.isfinite(truth[:, j + 2])
        y = truth[ok, j + 2]
        p = pred[ok, j + 2]
        score = previous.reliability(y, p)
        score.update(censored=int((~ok).sum()), train_rate=rates[j])
        if ok.any():
            score.update(
                train_brier=float(np.mean((rates[j] - y) ** 2)),
                p50=float(np.median(p)),
                p90=float(np.quantile(p, 0.9)),
            )
            if key == "risk" and (old_risk[ok] >= 0).all():
                score["landing_brier"] = float(np.mean((old_risk[ok] - y) ** 2))
            if key == "support":
                score["absent"] = previous.classify(1 - y, 1 - p, 0.5)
        result[key] = score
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
        p, y, command, old_risk = merged(selection, key)
        result[key] = {
            str(int(t)): summarize(
                p[:, i], y[:, i], command[:, i], old_risk[:, i], rates[i]
            )
            for i, t in enumerate(MS if key == "near" else OFFSETS)
        }
    return result


def assess(baseline, samples, model, curve):
    import torch

    landing = json.loads(previous.REPORT.read_bytes())
    check(previous.RT / "landing.hpp", landing["header_sha256"])
    check(previous.WEIGHTS, landing["weights_sha256"])
    check(Path(previous.__file__), landing["source_sha256"])
    proof = verify(samples, model)
    train = [s for s in samples if s["split"] == "train"]
    priors = {}
    for key in samples[0]["data"]:
        rates = np.nanmean(merged(train, key)[1][:, :, 2:], axis=0)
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
        Path(previous.__file__),
        Path(previous.tide.__file__),
        Path(prior.__file__),
        prior.OUT,
        ARC,
        EARLY,
        previous.REPORT,
        previous.RT / "landing.hpp",
        previous.WEIGHTS,
        Path("tools/arc_rt/horizon.hpp"),
        Path("tools/arc_rt/horizon_weights.hpp"),
        Path("tools/reach_rt/early.hpp"),
        Path("tools/reach_rt/early_weights.hpp"),
    ]
    report = dict(
        source_sha256=sha(Path(__file__)),
        weights_sha256=sha(WEIGHTS),
        header_sha256=sha(RT / "forecast.hpp"),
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
        temperature=model["temps"].tolist(),
        gain=model["gain"].tolist(),
        calibration=curve,
        torch=torch.__version__,
        numpy=np.__version__,
        cpp=proof,
        scores=totals,
        holdout_courses=courses,
        scope="Historical Cadence trajectories only. Routes reused from earlier held-out evaluations. No Tempo run used. Conditional forecasts under recorded control, no counterfactual pose or action benefit.",
        labels="Forward progress projected onto sender heading and final 100 ms average speed. Slow flags average speed at least 0.20 m/s below the sender command or a fall. Risk reuses Landing cumulative instability. Support requires a new continuous load on each foot lasting 5 samples >=40 N by the horizon. Renewed pit loads count. This does not certify an alternating, stable gait.",
        training="Train-only normalization with standardized Gaussian perturbations. Masked smooth L1-type residual regression and binary cross-entropy. Calibration route 217 mm chooses each head separately. Cumulative maximum only for risk and support. Clamp and linearly interpolate knot outputs.",
        metrics="Near uses sender-relative knots. Other keys are offsets from forecast ETA. First is the first union alarm in an episode, Arc before Early if simultaneous. Adaptive_first is the first Arc alarm. Paired_eta restricts those to new observed same-foot load. Load keeps the same predictions and baselines but evaluates observed onset + offsets. Physical labels only use the clock offline.",
        matching=landing["matching"],
        baselines="Constant current command for distance and speed. Constant historical train event frequency per subgroup and horizon for probability. Compare Landing risk only where the exact query remains inside its trained time range.",
        limits="Multiple alarms within a trajectory are correlated. Displacement and speed require a surviving trajectory to the horizon. Completed events stay valid, while unresolved truncated labels are masked. Cumulative instability can precede the landing. Two load transitions do not imply two successful steps or a controlled terminal pose.",
    )
    write_json(REPORT, report)
    print("proof", proof)
    for key in ("alarm", "adaptive_first", "paired_eta", "load"):
        for h, r in totals["holdout"][key].items():
            print(
                key,
                h,
                r["issued"],
                r["dx_mm"]["samples"],
                [
                    round(r[j][k], 4)
                    for j in ("dx_mm", "vx_mps")
                    for k in ("mae", "command_mae")
                ],
                [
                    [
                        r[j]["positive"],
                        round(r[j]["brier"], 4),
                        round(r[j]["train_brier"], 4),
                    ]
                    for j in ("risk", "slow", "support")
                ],
                round(r["risk"].get("landing_brier", -1), 4),
            )


if __name__ == "__main__":
    assess(*run())
