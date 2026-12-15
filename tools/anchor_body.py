"""Fit Anchor body orientation and support using the sealed historical sender stream only."""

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

RT = Path("tools/anchor_rt")
WEIGHTS = RT / "body_weights.hpp"
REPORT = Path("review/g1-anchor/body.json")
ARC = Path("review/g1-arc/fit.json")
MS = np.array([24.0, 40.0, 60.0, 80.0, 100.0, 120.0, 144.0, 176.0])
SEED = 76118
STEPS = 1850
WIDTH = 46 + 3 * 26
TEMPERATURES = (1.0, 1.25, 1.5, 1.75, 2.0)
GAINS = (0.85, 1.0, 1.15)


def orientation(q):
    w, x, y, z = (q / np.linalg.norm(q, axis=1)[:, None]).T
    return np.column_stack(
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]
    )


def bearing(raw):
    mask = (raw[:, [1, 3]] > 0) & (raw[:, [2, 4]] > 60.0)
    sums = np.vstack((np.zeros((1, 2)), np.cumsum(mask, 0)))
    ticks = np.arange(len(sums))
    stable = (sums - sums[np.maximum(ticks - 7, 0)]) >= 5
    stable[1:] &= mask
    return stable.astype(float)


def labels(s, ticks):
    target = ticks[:, None] + (MS.astype(int) // 2)
    t = target.clip(max=len(s["x"]))
    gravity = s["orientation"][t]
    delta = (gravity + s["x"][ticks, None, 39:42]) * 1000 / MS[None, :, None]
    values = np.concatenate((delta, s["support"][t]), axis=2)
    values[t != target] = np.nan
    return values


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
    import io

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
        raw = (prior.HISTORY / r["csv"]).read_bytes()
        require(sha256(raw).hexdigest() == r["csv_sha256"], "Support trace changed")
        buf = io.BytesIO(raw)
        header = buf.readline().decode("ascii").strip().split(",")
        cols = [
            "t",
            "left_support",
            "left_support_fz",
            "right_support",
            "right_support_fz",
        ]
        plant = np.loadtxt(buf, delimiter=",", usecols=[header.index(k) for k in cols])
        require(
            len(plant) == len(x)
            and np.isfinite(plant).all()
            and np.allclose(plant[:, 0], pose[1:, 0], atol=1e-8, rtol=0),
            "Bad support clock",
        )
        samples.append(
            dict(
                split=split,
                x=x,
                orientation=orientation(pose[:, 4:8]),
                support=bearing(plant),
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
    f = np.concatenate([tide.features(s["x"])[s["near"]] for s in rows])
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
    y = torch.tensor(np.nan_to_num(targets), dtype=torch.float32)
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
        out = net(x[i]).reshape(-1, len(MS), 5)
        delta = (out[:, :, :3] - y[i, :, :3]) * mask[i, :, :3]
        cost = nn.functional.binary_cross_entropy_with_logits(
            out[:, :, 3:], y[i, :, 3:], reduction="none"
        )
        loss = (delta.square().sum() + 0.7 * (cost * mask[i, :, 3:]).sum()) / mask[
            i
        ].sum()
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


def calibrate(model, f, y):
    prediction = raw(f, model)
    gains = [
        float(
            np.nanmean(
                ((prediction[:, :, :3] * u - y[:, :, :3]) * MS[None, :, None]) ** 2
            )
        )
        for u in GAINS
    ]
    costs = []
    for temp in TEMPERATURES:
        scores = 1.0 / (1.0 + np.exp(-np.clip(prediction[:, :, 3:] / temp, -60, 60)))
        costs.append(float(np.nanmean((scores - y[:, :, 3:]) ** 2)))
    model.update(
        gain=GAINS[np.argmin(gains)], temperature=TEMPERATURES[np.argmin(costs)]
    )
    return dict(
        gain_grid=GAINS, gain_cost=gains, temperature_grid=TEMPERATURES, brier=costs
    )


def header(model):
    lines = [
        "#pragma once",
        "// Generated by tools.anchor_body from historical observations.",
        "namespace anchor::body_weights {",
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
    print("Frozen", sha(WEIGHTS), model["gain"], model["temperature"], flush=True)
    return baseline, samples, model, curve


EARLY = Path("review/g1-reach/early.json")
PROBE = r"""
#include "tools/anchor_rt/body.hpp"
#include "tools/arc_rt/horizon.hpp"
#include "tools/reach_rt/early.hpp"
#include "tools/span_rt/planner.hpp"
#include <cstdint>
#include <cstdio>
#include <limits>

int main(){
    anchor::Body body;
    std::uint32_t n;
    while(std::fread(&n,sizeof(n),1,stdin)==1){
        float bus;
        if(std::fread(&bus,sizeof(bus),1,stdin)!=1)return 1;
        arc::Horizon old;
        reach::Early early;
        span::Terrain terrain;
        int near=0;
        body.reset();
        if(body.up(.05)[2]!=1. || body.support(1,.1)!=0.) return 2;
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
            std::array<double,53> out{};
            for(int i=0;i<9;++i){
                const double dt=i<8 ? anchor::body_weights::knots[i]*.001 :
                    h.hit>=0 ? .001*h.eta_ms : .08325;
                const auto u=body.up(dt);
                if(std::abs(std::hypot(u[0],u[1],u[2])-1.)>1.e-12)return 4;
                for(int j=0;j<3;++j)out[5*i+j]=u[j];
                for(int j=0;j<2;++j){
                    const auto p=body.support(j,dt);
                    if(!(p>=0. && p<=1.))return 5;
                    out[5*i+3+j]=p;
                }
            }
            // Reconstruct the original instantaneous Reach stance gate.
            terrain.update(x,t%10==0);
            double sole[2]{};
            for(int side=0;side<2;++side){
                std::array<double,6> q{};
                std::copy_n(x.begin()+6*side,6,q.begin());
                sole[side]=arc::geometry(q,side,{-x[39],-x[40],-x[41]}).sole;
            }
            for(int side=0;side<2;++side){
                out[45+side]=double(sole[1-side]-sole[side]>=.002 &&
                    std::abs(sole[side]-terrain.deck)<=.050 &&
                    x[6*side+3]>=.19 && x[6*side+3]<=1.55);
            }
            out[47]=a.hit; out[48]=a.eta_ms;
            out[49]=b.hit; out[50]=b.eta_ms;
            out[51]=h.hit; out[52]=h.eta_ms;
            if(body.support(2,.1)!=0. || body.support(0,-.1)!=0. ||
               body.support(0,.2)!=body.support(0,.176) || body.up(.8)!=body.up(.176))return 6;
            if(std::fwrite(out.data(),sizeof(double),out.size(),stdout)!=out.size())return 7;
        }
        x[0]=std::numeric_limits<float>::quiet_NaN();
        body.step(x);
        if(body.support(0,.1)!=0. || body.up(.04)[2]!=1.) return 8;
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
            rows = np.fromfile(sink, dtype="<f8", count=len(s["x"]) * 53).reshape(
                len(s["x"]), 53
            )
            require(np.isfinite(rows).all(), "Invalid native predictions")
            yield rows
        require(not sink.read(1), "Unexpected native output")


def unit(x):
    norm = np.linalg.norm(x, axis=-1, keepdims=True)
    return np.where(norm > 0.5, x / np.maximum(0.5, norm), np.array([0.0, 0.0, 1.0]))


def predict(x, model, query):
    y = raw(tide.features(x), model)
    up = -x[:, 39:42].astype(float)
    delta = np.clip(y[:, :, :3] * MS[None, :, None] * 0.001 * model["gain"], -0.2, 0.2)
    h = up[:, None, :] + delta
    p = 1.0 / (1.0 + np.exp(-np.clip(y[:, :, 3:] / model["temperature"], -60.0, 60.0)))
    knots = np.concatenate((h, p), 2)
    origin = np.column_stack((up, p[:, 0, :]))
    values = np.concatenate((origin[:, None, :], knots), axis=1)
    t = np.clip(query, 0.0, MS[-1])
    k = np.searchsorted(MS, t)
    clock = np.r_[0.0, MS]
    a = (t - clock[k]) / (clock[k + 1] - clock[k])
    row = np.arange(len(x))
    interp = (1.0 - a[:, None]) * values[row, k] + a[:, None] * values[row, k + 1]
    result = np.concatenate((knots, interp[:, None, :]), axis=1)
    result[:, :, :3] = unit(result[:, :, :3])
    return result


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
        query = np.where(rows[:, 51] >= 0, rows[:, 52], 83.25)
        ref = predict(s["x"], model, query)
        peak = np.maximum(
            peak, np.abs(ref - rows[:, :45].reshape(len(rows), 9, 5)).max((0, 1))
        )
        require(int((rows[:, 47] >= 0).sum()) == s["alerts"], "Changed Arc alerts")
        total[s["split"]] += int((rows[:, 49] >= 0).sum())
        alert = np.flatnonzero(rows[:, 51] >= 0)
        s["alarm"] = alert
        s["first"] = alert[:1]
        s["later"] = alert[1:]
        s["estimate"] = {
            key: rows[s[key]] for key in ("near", "alarm", "first", "later")
        }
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
        queries_per_tick=9,
        peak_up_error=float(peak[:3].max()),
        peak_support_error=float(peak[3:].max()),
        baseline_counts_checked=True,
    )


def rate_up(now, omega, dt):
    """World-up vector in the rotating pelvis under constant local angular velocity."""
    speed = np.linalg.norm(omega, axis=1)
    axis = omega / np.maximum(speed, 1.0e-12)[:, None]
    angle = dt * speed
    c, s = np.cos(angle)[:, None], np.sin(angle)[:, None]
    return unit(
        c * now
        - s * np.cross(axis, now)
        + (1.0 - c) * axis * (axis * now).sum(1, keepdims=True)
    )


def measure(sample, key, k):
    rows = sample["estimate"][key]
    t = sample[key]
    alarm = key != "near"
    ms = rows[:, 52] if alarm else np.full(len(rows), MS[k])
    valid = (t + ms * 0.5) <= len(sample["x"])
    t = t[valid]
    rows = rows[valid]
    ms = ms[valid]
    x = sample["x"][t].astype(float)
    now = unit(-x[:, 39:42])
    gyro = rate_up(now, x[:, 36:39], 0.001 * (ms + x[:, 111]))
    future = t + ms * 0.5
    j = future.astype(int)
    a = (future - j)[:, None]
    orientation = sample["orientation"]
    truth = unit(
        (1.0 - a) * orientation[j]
        + a * orientation[np.minimum(j + 1, len(orientation) - 1)]
    )
    estimates = rows[:, 5 * k : 5 * k + 5]
    errors = [
        np.degrees(np.arccos(np.clip((v * truth).sum(1), -1.0, 1.0)))
        for v in (now, gyro, estimates[:, :3])
    ]
    # A binary contact label uses the nearest actual integration, with ties forward.
    y = sample["support"][np.floor(future + 0.5).astype(int)]
    position = sample["support"][t]
    p = estimates[:, 3:5]
    gate = rows[:, 45:47]
    if alarm:
        sides = 1 - rows[:, 51].astype(int)
        support = np.column_stack(
            [v[np.arange(len(t)), sides] for v in (position, y, gate, p)]
        )
    else:
        support = np.column_stack([v.ravel() for v in (position, y, gate, p)])
    return np.column_stack(errors), support, int((~valid).sum())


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


def summary(samples, key, k):
    a, b, c = zip(*(measure(s, key, k) for s in samples), strict=True)
    angle = np.concatenate(a)
    initial, y, old, p = np.concatenate(b).T
    result = dict(
        episodes=len(samples), ticks=len(angle), censored=sum(c), foot_labels=len(y)
    )
    if not len(angle):
        return result
    result["angle_deg"] = {
        name: dict(
            mean=float(d.mean()),
            median=float(np.median(d)),
            p95=float(np.percentile(d, 95)),
            rms=float(np.sqrt(np.mean(d * d))),
            over_5_deg=int((d > 5.0).sum()),
        )
        for name, d in zip(("static", "gyro", "body"), angle.T, strict=True)
    }
    result["improved_over_static"] = int((angle[:, 2] < angle[:, 0]).sum())
    changed = initial != y
    result["support"] = dict(
        instant_gate=reliability(y, old),
        body=reliability(y, p),
        static_half_brier=0.25,
        transitions=dict(
            count=int(changed.sum()),
            loss=int((changed & (y == 0)).sum()),
            gain=int((changed & (y == 1)).sum()),
            instant_gate=reliability(y[changed], old[changed]),
            body=reliability(y[changed], p[changed]),
        ),
    )
    return result


def assess(baseline, samples, model, curve):
    import torch

    proof = verify(samples, model)

    def metrics(selection):
        return dict(
            near={
                str(int(ms)): summary(selection, "near", i) for i, ms in enumerate(MS)
            },
            **{k: summary(selection, k, 8) for k in ("alarm", "first", "later")},
        )

    totals = {
        k: metrics([s for s in samples if s["split"] == k]) for k in baseline["splits"]
    }
    courses = {
        c: metrics([s for s in samples if s["course"] == c])
        for c in baseline["splits"]["holdout"]
    }
    paths = [
        Path(tide.__file__),
        Path("tools/arc_rt/swing.hpp"),
        Path("tools/span_rt/planner.hpp"),
        ARC,
        EARLY,
    ]
    write_json(
        REPORT,
        dict(
            source_sha256=sha(Path(__file__)),
            weights_sha256=sha(WEIGHTS),
            header_sha256=sha(RT / "body.hpp"),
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
            gain=model["gain"],
            temperature=model["temperature"],
            calibration=curve,
            torch=torch.__version__,
            numpy=np.__version__,
            cpp=proof,
            scores=totals,
            holdout_courses=courses,
            scope="Historical Cadence trajectories only. Previously analyzed whole-course split, no Anchor evaluation "
            "or real hardware. Same sender inputs as Tide, with pose and normal load only as offline labels.",
            labels="Pelvis-frame unit world-up. Support on a side requires final upward load >60 N and at least "
            "five qualifying samples among the last seven at the target tick. Includes upward pit support. "
            "The support score does not estimate slip risk, ground identity or a safe contact.",
            training="Cross-entropy of both support logits and MSE of unit-up vector change per second. Train-only "
            "standardization. Calibration on the 217 mm course chooses gain by vector increment MSE before "
            "component clipping or normalization, and temperature by Brier score.",
            metrics="Near-edge rows compare both possible stance feet. Alarm rows compare only the opposite foot "
            "against the Reach geometry gate before authority and motion checks. Arc has priority over simultaneous "
            "Early proposals. ETA pose labels use normalized linear interpolation. Contact labels round to nearest "
            "2 ms integration, with ties forward. Unknown futures are censored. Transitions compare actual current "
            "and target support labels, an offline subgroup. Five equal-width calibration bins.",
            limits="Forecast movement does not include a new intervention. Static and constant local gyro estimates "
            "use the original delayed field; gyro propagation includes sensor age. No yaw is inferred from gravity.",
        ),
    )
    print(proof, flush=True)
    for k in ("alarm", "first", "later"):
        row = totals["holdout"][k]
        print(
            k,
            row["ticks"],
            [round(v["mean"], 3) for v in row["angle_deg"].values()],
            [row["support"][q]["brier"] for q in ("instant_gate", "body")],
            row["support"]["body"]["threshold_70"],
            flush=True,
        )


if __name__ == "__main__":
    assess(*run())
