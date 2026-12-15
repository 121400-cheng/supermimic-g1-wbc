"""Arc event-time model and fixed versus adaptive sender window validation.

The only supervision is the onset of wall contact in the historical Cadence
rollouts. The runtime sees the 116 controller inputs and configured actuator
budget. The evaluation clock is sender time, not acquisition or reception.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import tempfile
import numpy as np

from tools import foresight_fit as prev
from tools.cadence_fit import digest, checked, need

RT = Path("tools/arc_rt")
REPORT = Path("review/g1-arc/fit.json")
INDEX = "c27e4a30fd8dbd654165684cdae702b154ffa274f295d90e135422b8b11a3a92"
SPLITS = prev.SPLITS
MODES = ("fixed", "adaptive")
RANGES = ((40, 58), (60, 78), (80, 98), (100, 120))
CENTERS = np.array([49.0, 69.0, 89.0, 110.0])
WIDTH = 90
SEEDS = (382, 913)
STEPS = 1550


def onset(n, events):
    """Nearest strictly future same-foot onset. Later events cannot steal an alert."""
    ids = np.zeros((n, 2), np.int32)
    target = np.zeros((n, 2), np.int64)
    observed = np.repeat((np.arange(n)[:, None] + 60 <= n), 2, axis=1)
    for foot in range(2):
        last = 0
        for idx, (j, side, _) in enumerate(events, 1):
            if side != foot:
                continue
            need(0 < j <= n and j > last, "Bad event ordering")
            # Never label an actual onset tick as an early warning of a recurrence.
            begin = max(last + 1 if last else 0, j - 60)
            observed[begin:j, foot] = True
            k = np.arange(begin, max(begin, j - 19))
            ids[k, foot] = idx
            target[k, foot] = np.minimum(4, 1 + (j - k - 20) // 10)
            last = j
    return ids, target, observed


def permission(x, actuator_ms):
    k = np.arange(len(x))
    edge = (
        (k % 10 == 0)
        & (x[:, 109] < x[:, 110])
        & (x[:, 109] < np.float32(0.4))
        & (x[:, 110] > np.float32(-0.34))
    )
    recent = k - np.maximum.accumulate(np.where(edge, k, -120)) < 120
    return (
        recent
        & (x[:, 41] < np.float32(-0.64))
        & (x[:, 42] > np.float32(0.34))
        & (x[:, 42] < np.float32(1.18))
        & (x[:, 112] == 1.0)
        & (x[:, 111] >= 0.0)
        & (x[:, 111] <= 20.0)
        & (x[:, 115] >= 0.0)
        & (x[:, 115] + np.float32(actuator_ms) < 60.0)
    )


def centers(x, actuator_ms, adaptive):
    """Bounded urgency rule in ms. Larger motion or latency requests earlier warnings."""
    if not adaptive:
        return np.full(len(x), 80.0, dtype=np.float32)
    z = x.astype(np.float64, copy=False)
    leg_speed = np.max(np.abs(z[:, [12, 15, 18, 21]]), axis=1)
    attitude = (np.abs(z[:, 36]) + np.abs(z[:, 37])) * 0.35 + 2.5 * (
        np.abs(z[:, 39]) + np.abs(z[:, 40])
    )
    return (
        (
            52.0
            + np.clip(z[:, 111], 0.0, 20.0) * 0.75
            + actuator_ms
            + 16.0 * np.minimum(leg_speed / 8.0, 1.0)
            + 10.0 * np.minimum(attitude, 1.0)
        )
        .clip(52.0, 108.0)
        .astype(np.float32)
    )


def features(x):
    """Mirror legs. Add long-range sole estimates and velocity changes at 40 and 80 ms."""
    z = x.astype(float)
    n = len(x)
    steps = np.arange(n)
    q = z[:, :12].reshape(n, 2, 6)
    v = z[:, 12:24].reshape(n, 2, 6)
    edge = np.where(z[:, 109] < z[:, 110], z[:, 110], 0.0)
    terms = [prev.features(x)]
    for dt in (0.068, 0.110):
        pose = q + v * (dt + z[:, None, 111:112] * 0.001)
        hip = pose[:, :, 0]
        knee = hip + pose[:, :, 3]
        ankle = knee + pose[:, :, 4]
        toe_x = (
            -0.30 * (np.sin(hip) + np.sin(knee))
            + 0.132 * np.cos(ankle)
            - 0.043 * np.sin(ankle)
        )
        toe_z = (
            -0.30 * (np.cos(hip) + np.cos(knee))
            - 0.132 * np.sin(ankle)
            - 0.043 * np.cos(ankle)
        )
        heel_z = toe_z + 0.186 * np.sin(ankle)
        low = np.minimum(toe_z, heel_z)
        forward = toe_x - edge[:, None] + dt * z[:, 42:43]
        terms.append(np.stack((forward, toe_z, heel_z, low - low[:, ::-1]), axis=2))
    for lag in (20, 40):
        terms.append(
            (v - v[np.maximum(steps - lag, 0)])
            * np.array([[1] * 6, [1, -1, -1, 1, 1, -1]])
        )
    x = np.concatenate(terms, axis=2)
    need(x.shape == (n, 2, WIDTH) and np.isfinite(x).all(), "Invalid input features")
    return x


def load():
    cap = json.loads(checked(prev.CAPTURE / "index.json", INDEX))
    budget = {}
    for r in cap["episodes"]:
        f = r["flags"]
        budget[r["actor"], r["case"]] = float(f[f.index("--actuator-ms") + 1])
    samples = prev.load()
    for s in samples:
        m = s["meta"]
        u = budget[m["actor"], m["case"]]
        need(0 <= u <= 20, "Unknown actuator budget")
        ids, target, observed = onset(m["ticks"], s["events"])
        s.update(
            budget=u,
            ids=ids,
            target=target,
            visible=observed,
            allow=permission(s["x"], u),
        )
    return samples


def train(samples):
    import torch
    from torch import nn

    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    features_train = []
    target = []
    for s in samples:
        if s["part"] != "train":
            continue
        valid = s["allow"][:, None] & s["visible"]
        features_train.append(features(s["x"])[valid])
        target.append(s["target"][valid])
    x = np.concatenate(features_train)
    y = np.concatenate(target)
    mean = x.mean(0).round(8)
    scale = x.std(0).clip(min=0.001).round(8)
    X = torch.tensor(np.clip((x - mean) / scale, -5, 5), dtype=torch.float32)
    Y = torch.from_numpy(y)
    pos = torch.tensor(np.flatnonzero(y > 0))
    neg = torch.tensor(np.flatnonzero(y == 0))
    need(np.bincount(y, minlength=5).min() > 0, "Missing target class")
    models = []
    for seed in SEEDS:
        torch.manual_seed(seed)
        net = nn.Sequential(
            nn.Linear(WIDTH, 64),
            nn.SiLU(),
            nn.Linear(64, 32),
            nn.SiLU(),
            nn.Linear(32, 5),
        )
        opt = torch.optim.AdamW(net.parameters(), lr=0.002, weight_decay=0.02)
        loss_fn = nn.CrossEntropyLoss()
        for step in range(STEPS):
            if step == 1200:
                opt.param_groups[0]["lr"] = 0.0006
            idx = torch.cat(
                [
                    pos[torch.randint(len(pos), (128,))],
                    neg[torch.randint(len(neg), (384,))],
                ]
            )
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(net(X[idx]), Y[idx])
            loss.backward()
            opt.step()
        models.append([p.detach().double().numpy().round(7) for p in net.parameters()])
    return (mean, scale, models), dict(
        seeds=SEEDS,
        steps=STEPS,
        torch=str(torch.__version__),
        class_counts=np.bincount(y).tolist(),
        positive_draws=128,
        negative_draws=384,
        input_width=WIDTH,
    )


def predict(x, model):
    mean, scale, models = model
    values = np.clip((features(x) - mean) / scale, -5, 5)
    output = 0.0
    for a, b, c, d, e, f in models:
        h = values @ a.T + b
        h = h * prev.sigmoid(h)
        h = h @ c.T + d
        h = h * prev.sigmoid(h)
        logits = h @ e.T + f
        z = np.exp(logits - logits.max(axis=2, keepdims=True))
        output += z[:, :, 1:] / z.sum(axis=2, keepdims=True)
    return output / len(models)


def window(distribution, allow, center):
    distance = np.abs(CENTERS - center[:, None, None].astype(float))
    weight = 1.0 - 0.6 * np.minimum(distance / 50.0, 1.0)
    scoped = distribution * weight
    score = scoped.sum(axis=2)
    eta = (scoped * CENTERS).sum(axis=2) / np.maximum(score, 1.0e-30)
    score[~allow] = 0.0
    return score.astype(np.float32), eta.astype(np.float32)


def prepare(samples, model):
    for s in samples:
        mass = predict(s["x"], model)
        for mode in MODES:
            center = centers(s["x"], s["budget"], mode == "adaptive")
            scores, eta = window(mass, s["allow"], center)
            s[mode] = dict(scores=scores, eta=eta, center=center)


def signals(s, mode, threshold):
    v = s[mode]
    pulse = prev.alarms(v["scores"], s["allow"], threshold)
    k = np.flatnonzero(pulse >= 0)
    eta = np.zeros(len(pulse), np.float32)
    eta[k] = v["eta"][k, pulse[k]]
    return pulse, eta


def metrics(samples, mode, threshold, detail=True):
    alarms = events = detected = short = short_hit = first = contacts = nongap = (
        nonalerts
    ) = 0
    delays = []
    residual = []
    center = []
    bins = [dict(detected=0, short=0, eta_abs_ms=0.0) for _ in RANGES]
    for s in samples:
        pulse, eta = signals(s, mode, threshold)
        k = np.flatnonzero(pulse >= 0)
        ids = s["ids"][k, pulse[k]]
        alarms += len(k)
        events += len(s["events"])
        contacts += int(bool(s["events"]))
        short += sum(e[2] <= 10 for e in s["events"])
        if not s["meta"]["course"].startswith("gap"):
            nongap += 1
            nonalerts += len(k)
        center.extend(s[mode]["center"][k].tolist())
        matches = ids[ids > 0]
        need(len(matches) == len(set(matches)), "Duplicate credit")
        for i, idx in zip(k, ids, strict=True):
            if not idx:
                continue
            j, foot, duration = s["events"][idx - 1]
            lead = int(2 * (j - i))
            need(
                40 <= lead <= 120 and pulse[i] == foot and 40 <= eta[i] <= 120,
                "Invalid lead",
            )
            detected += 1
            first += int(j == min(t[0] for t in s["events"]))
            short_hit += int(duration <= 10)
            delays.append(lead)
            err = abs(float(eta[i]) - lead)
            residual.append(err)
            b = bins[min(3, (lead - 40) // 20)]
            b["detected"] += 1
            b["short"] += int(duration <= 10)
            b["eta_abs_ms"] += err
    result = dict(
        episodes=len(samples),
        alarms=alarms,
        false=alarms - detected,
        events=events,
        detected=detected,
        precision=detected / alarms if alarms else None,
        recall=detected / events if events else None,
        f1=2 * detected / (alarms + events) if events + alarms else None,
        short_events=short,
        short_detected=short_hit,
        first_detected=first,
        contact_episodes=contacts,
        nongap_episodes=nongap,
        nongap_alarms=nonalerts,
    )
    if detail:
        result.update(
            lead_ms_median=float(np.median(delays)) if delays else None,
            eta_mae_ms=float(np.mean(residual)) if residual else None,
            eta_within_20_ms=sum(v <= 20 for v in residual),
            center_ms=[min(center), float(np.median(center)), max(center)]
            if center
            else None,
            by_lead_ms={
                f"{a}_{b}": counts for (a, b), counts in zip(RANGES, bins, strict=True)
            },
        )
    return result


def select(samples):
    cal = [s for s in samples if s["part"] == "calibrate"]
    curve = []
    for i in range(10, 96, 2):
        t = i / 100
        curve.append(
            dict(threshold=t, **{mode: metrics(cal, mode, t, False) for mode in MODES})
        )
    need(curve[0]["fixed"]["events"] > 0, "No calibration events")

    def rank(row):
        a, b = (row[k] for k in MODES)
        return (
            min(a["f1"], b["f1"]),
            a["f1"] + b["f1"],
            -a["false"] - b["false"],
            row["threshold"],
        )

    return max(curve, key=rank)["threshold"], curve


def header(model, threshold):
    return (
        prev.header(model, threshold)
        .replace(b"foresight::forecast_weights", b"arc::horizon_weights")
        .replace(b"Frozen Cadence onset", b"Arc multi-horizon onset")
    )


PROBE = r"""
#include "horizon.hpp"
#include <cstdint>
#include <cstdio>
#include <limits>

int main() {
    arc::Horizon model[2];
    std::array<float,116> x{};
    x[0]=std::numeric_limits<float>::quiet_NaN();
    auto bad=model[0].step(x,0,true);
    if (bad.hit!=-1 || bad.scores[0] || bad.scores[1] || bad.eta_ms) return 1;
    std::uint32_t n;
    while(std::fread(&n,sizeof(n),1,stdin)==1) {
        model[0].reset();
        model[1].reset();
        float budget;
        if(std::fread(&budget,sizeof(float),1,stdin)!=1) return 2;
        for(std::uint32_t i=0;i<n;++i) {
            if(std::fread(x.data(),sizeof(float),116,stdin)!=116) return 3;
            for(int mode=0;mode<2;++mode) {
                auto e=model[mode].step(x,budget,mode==1);
                float row[5]{e.scores[0],e.scores[1],float(e.hit),e.eta_ms,e.window_ms};
                if(std::fwrite(row,sizeof(float),5,stdout)!=5) return 4;
            }
        }
    }
    return std::ferror(stdin) ? 5 : 0;
}
"""


def native(samples, wsl=False):
    prefix = ["wsl.exe", "-d", "Ubuntu", "--exec"] if wsl else []
    with tempfile.TemporaryDirectory(dir=RT) as tmp:
        name = Path(tmp).name
        (Path(tmp) / "probe.cpp").write_bytes(PROBE.encode("ascii"))
        subprocess.run(
            prefix
            + [
                "g++",
                "-std=c++20",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-O3",
                "-ffp-contract=off",
                "-I.",
                name + "/probe.cpp",
                "-o",
                name + "/probe",
            ],
            cwd=RT,
            check=True,
            timeout=90,
        )
        with tempfile.TemporaryFile() as file:
            for s in samples:
                file.write(len(s["x"]).to_bytes(4, "little"))
                file.write(np.array([s["budget"]], dtype="<f4").tobytes())
                file.write(s["x"].astype("<f4").tobytes())
            file.seek(0)
            raw = subprocess.run(
                prefix + ["./" + name + "/probe"],
                cwd=RT,
                stdin=file,
                stdout=subprocess.PIPE,
                check=True,
                timeout=240,
            ).stdout
    steps = [len(s["x"]) for s in samples]
    out = np.frombuffer(raw, dtype="<f4").reshape(sum(steps), 2, 5)
    return np.split(out, np.cumsum(steps)[:-1])


def verify(samples, t, wsl=False):
    actual = native([*samples, samples[0]], wsl)
    need(np.array_equal(actual[0], actual[-1]), "Cross-episode leakage")
    peak = np.zeros((2, 5))
    changed = 0
    for s, r in zip(samples, actual[:-1], strict=True):
        rows = []
        for mode in MODES:
            hits, eta = signals(s, mode, t)
            rows.append(
                np.column_stack((s[mode]["scores"], hits, eta, s[mode]["center"]))
            )
        ref = np.stack(rows, axis=1)
        changed += int((ref[:, 0, 2] != ref[:, 1, 2]).sum())
        peak = np.maximum(peak, np.abs(ref - r).max(axis=0))
    need(
        np.all(peak <= [1.0e-6, 1.0e-6, 0.0, 1.0e-5, 1.0e-5]), f"Native mismatch {peak}"
    )
    ticks = sum(len(s["x"]) for s in samples)
    return dict(
        ticks=ticks,
        modes=2,
        foot_frames=ticks * 4,
        max_score_error=float(peak[:, :2].max()),
        max_eta_error_ms=float(peak[:, 3].max()),
        max_center_error_ms=float(peak[:, 4].max()),
        alarm_exact=True,
        reset_exact=True,
        different_alarm_ticks=changed,
    )


def run(out=REPORT, wsl=False):
    samples = load()
    print("Checked", len(samples), "historical episodes", flush=True)
    model, training = train(samples)
    print("Fit", training, flush=True)
    prepare(samples, model)
    threshold, curve = select(samples)
    weights = RT / "horizon_weights.hpp"
    raw = header(model, threshold)
    if weights.exists():
        need(weights.read_bytes() == raw, "Changed frozen weights")
    else:
        weights.write_bytes(raw)
    print("Shared threshold", threshold, flush=True)
    parity = verify(samples, threshold, wsl)

    def both(rows):
        return {mode: metrics(rows, mode, threshold) for mode in MODES}

    totals = {k: both([s for s in samples if s["part"] == k]) for k in SPLITS}
    courses = {
        c: both([s for s in samples if s["meta"]["course"] == c])
        for group in SPLITS.values()
        for c in group
    }
    budgets = {
        k: {
            str(int(u)): both(
                [s for s in samples if s["part"] == k and s["budget"] == u]
            )
            for u in (0.0, 8.0)
        }
        for k in SPLITS
    }
    report = dict(
        summary_sha256=prev.SOURCE,
        capture_sha256=INDEX,
        source_sha256=digest(Path(__file__)),
        header_sha256=digest(RT / "horizon.hpp"),
        weights_sha256=digest(weights),
        signals_sha256=digest(prev.RT / "signals.hpp"),
        feature_source_sha256=digest(Path(prev.__file__)),
        splits=SPLITS,
        threshold=threshold,
        training=training,
        calibration_curve=curve,
        cpp=parity,
        totals=totals,
        courses=courses,
        by_actuator_ms=budgets,
        episodes=[
            dict(**s["meta"], split=s["part"], actuator_ms=s["budget"], **both([s]))
            for s in samples
        ],
        scope="Historical Cadence SIL only, 246 trajectories with correlated prefixes. Entire routes kept together. "
        "The historical holdout was examined in earlier stages and is a regression check, not new validation. No hardware or Arc evaluation data.",
        training_rule="Two mirrored 90-64-32-5 SiLU networks, train-only scaling, four softmax onset bins plus background. "
        "Causal 80 ms velocity history, unmodified policy target, inertial signals, edges, planar sole projections, "
        "measured state and policy ages. Exclude unknown trailing negatives. Class resampling makes the output a ranking score.",
        window_rule="Centers of 49,69,89,110 ms weighted by 1-0.6*min(1,abs(distance)/50). Weighted sum is risk. "
        "Conditional weighted mean is ETA, only reported on alerts. Fixed center 80 ms. Adaptive center clipped at 52..108 ms: "
        "52 + 0.75*sensor_age_ms + configured_actuator_ms + 16*min(1,peak_abs_hip_knee_pitch_rate/8) + "
        "10*min(1,0.35*sum_absolute_roll_pitch_rates+2.5*sum_abs_horizontal_gravity).",
        selection="Only 217 mm calibration, threshold 0.10..0.94 step 0.02. Maximize worse F1 of fixed and adaptive, "
        "then total F1, fewer aggregate false alarms, higher threshold. Two adjacent dominant frames (>0.08 margin), 100 ms global lockout.",
        scoring="Same-foot gaps <=40 ms merged. Closest strictly future event only, onset after integration j-1. "
        "Require 40..120 ms inclusive lead at send and credit each event once. No credit for predicting a recurrence "
        "on an onset tick. Short span <=10 ms. Bins group true positives by observed lead. ETA error in ms on hits only. "
        "Reported center min, median and max are over all alerts.",
    )
    out.parent.mkdir(exist_ok=True, parents=True)
    out.write_bytes((json.dumps(report, indent=2, allow_nan=False) + "\n").encode())
    print("Parity", parity)
    for k, v in totals.items():
        for mode, r in v.items():
            print(
                k,
                mode,
                *(
                    r[key]
                    for key in (
                        "alarms",
                        "detected",
                        "events",
                        "short_detected",
                        "short_events",
                        "lead_ms_median",
                        "eta_mae_ms",
                        "center_ms",
                    )
                ),
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--wsl", action="store_true")
    p.add_argument("--out", type=Path, default=REPORT)
    args = p.parse_args()
    run(args.out, args.wsl)
