"""Forecast same-foot wall onset, before contact, from delayed controller packets only."""

from __future__ import annotations
import argparse
import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from tools.cadence_fit import checked, columns, digest, need

PRIOR = Path("runs/g1_cadence/eval")
CAPTURE = Path("runs/g1_foresight/capture")
RT = Path("tools/foresight_rt")
REPORT = Path("review/g1-foresight/fit.json")
SOURCE = "b12347fa71602cd48f1493e72b68be6ad9089b1be2ed394a7e084876297f5aee"
SPLITS = dict(
    train=(
        "gap201_offset78",
        "gap242_offset36",
        "gap274_offset126",
        "gap224_offset116",
        "gap239_offset-94",
        "gap276_offset-128",
        "flat_cadence",
    ),
    calibrate=("gap217_offset-117",),
    holdout=("gap261_offset-101", "gap255_offset67", "h6_x102_w32"),
)
SEEDS = (131, 937)
STEPS = 1200
WIDTH = 70


def labels(walls):
    """Positive ticks are 8..20 ticks BEFORE onset. Terminal contacts count."""
    n = len(walls)
    y = np.zeros((n, 2), np.int32)
    events = []
    for foot in (0, 1):
        t = np.flatnonzero(walls[:, foot]) + 1
        if not t.size:
            continue
        for chunk in np.split(t, np.flatnonzero(np.diff(t) > 20) + 1):
            j = int(chunk[0])
            events.append((j, foot, 2 * int(chunk[-1] - j + 1)))
            if j >= 8:
                y[max(0, j - 20) : j - 7, foot] = len(events)
    return y, events


def eligible(x):
    edge = (
        (x[:, 109] < x[:, 110])
        & (x[:, 109] < np.float32(0.4))
        & (x[:, 110] > np.float32(-0.34))
    )
    i = np.arange(len(x))
    recent = (i - np.maximum.accumulate(np.where(edge, i, -120))) < 120
    return (
        recent
        & (x[:, 112] > 0.5)
        & (x[:, 41] < np.float32(-0.64))
        & (x[:, 42] > np.float32(0.34))
        & (x[:, 42] < np.float32(1.18))
    )


def features(x):
    """Mirror sagittal leg coordinates and include a planar toe/heel projection."""
    n = len(x)
    z = x.astype(np.float64)
    valid = z[:, 109] < z[:, 110]
    edge = np.where(valid[:, None], z[:, 109:111], 0.0)
    steps = np.arange(n)
    joint = z[:, 0:12].reshape(n, 2, 6)
    velocity = z[:, 12:24].reshape(n, 2, 6)
    error = z[:, 24:36].reshape(n, 2, 6) - joint
    signatures = []
    for dt in (0.0, 0.028):
        pose = joint + velocity * (dt + z[:, None, 111:112] * 0.001)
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
        forward = toe_x - edge[:, 1:2] + dt * z[:, 42:43]
        low = np.minimum(toe_z, heel_z)
        signatures.append(
            np.stack((forward, toe_z, heel_z, low - low[:, ::-1]), axis=2)
        )
    output = []
    for side in (0, 1):
        m = -1 if side else 1
        signs = np.array([1, m, m, 1, 1, m])
        terms = []
        for leg in (side, 1 - side):
            terms.extend(v[:, leg, :] * signs for v in (joint, velocity, error))
        terms.append(z[:, 36:42] * [m, 1, m, 1, m, 1])
        for lag in (4, 10):
            terms.append(
                (velocity[:, side] - velocity[np.maximum(0, steps - lag), side]) * signs
            )
        terms.extend(
            [
                z[:, 42:43],
                edge,
                valid[:, None],
                z[:, 111:112],
                z[:, 115:116],
                z[:, 113 + side : 114 + side],
                z[:, 114 - side : 115 - side],
            ]
        )
        terms.extend(f[:, side] for f in signatures)
        output.append(np.column_stack(terms))
    result = np.stack(output, axis=1)
    need(
        result.shape == (n, 2, WIDTH) and np.isfinite(result).all(), "Invalid features"
    )
    return result


def load():
    cad = json.loads(checked(PRIOR / "summary.json", SOURCE))
    prior = {
        (r["actor"], r["case"]): r
        for r in cad["episodes"]
        if r["actor"][:-3] in ("cadence", "pivot", "relay")
    }
    split = {c: p for p, group in SPLITS.items() for c in group}
    index = json.loads((CAPTURE / "index.json").read_bytes())
    need(
        index["summary_sha256"] == SOURCE
        and index["shape"] == ["ticks", 116]
        and index["dtype"] == "<f4",
        "Unknown capture",
    )
    rows = index["episodes"]
    need(
        len(prior) == len(rows) == 246
        and {(r["actor"], r["case"]) for r in rows} == prior.keys()
        and len(split) == sum(map(len, SPLITS.values())),
        "Bad capture coverage",
    )
    samples = []
    for item in sorted(rows, key=lambda r: (r["actor"], r["case"])):
        r = prior[item["actor"], item["case"]]
        n = r["ticks"]
        x = np.frombuffer(
            checked(CAPTURE / item["features"], item["features_sha256"]), dtype="<f4"
        ).reshape(n, 116)
        p = columns(
            checked(PRIOR / r["csv"], r["csv_sha256"]), ["t", "left_wall", "right_wall"]
        )
        need(
            np.isfinite(x).all()
            and np.allclose(p[:, 0], 0.002 * (np.arange(n) + 1), atol=1e-8, rtol=0)
            and np.isin(p[:, 1:], (0, 1)).all()
            and np.isin(x[:, 112], (0, 1)).all(),
            "Invalid source",
        )
        y, events = labels(p[:, 1:])
        meta = {k: r[k] for k in ("actor", "case", "course", "ticks", "csv_sha256")}
        samples.append(
            dict(
                x=x,
                allow=eligible(x),
                y=y,
                events=events,
                part=split[r["course"]],
                meta=dict(**meta, features_sha256=item["features_sha256"]),
            )
        )
    return samples


def train(samples):
    import torch
    from torch import nn

    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    xs = []
    ys = []
    for s in samples:
        if s["part"] != "train":
            continue
        # A trailing unknown future must not become a negative example.
        valid = s["allow"][:, None] & (
            (np.arange(len(s["x"]))[:, None] + 20 <= len(s["x"])) | (s["y"] > 0)
        )
        xs.append(features(s["x"])[valid])
        ys.append(s["y"][valid] > 0)
    x = np.concatenate(xs)
    y = np.concatenate(ys)
    need(y.any() and not y.all(), "Both classes required")
    mean = x.mean(0).round(8)
    scale = x.std(0).clip(min=0.001).round(8)
    X = torch.tensor(np.clip((x - mean) / scale, -5, 5), dtype=torch.float32)
    target = torch.from_numpy(y.astype(np.float32))
    pos = torch.tensor(np.flatnonzero(y))
    neg = torch.tensor(np.flatnonzero(~y))
    models = []
    for seed in SEEDS:
        torch.manual_seed(seed)
        net = nn.Sequential(
            nn.Linear(WIDTH, 48),
            nn.SiLU(),
            nn.Linear(48, 24),
            nn.SiLU(),
            nn.Linear(24, 1),
        )
        optimizer = torch.optim.AdamW(net.parameters(), lr=0.002, weight_decay=0.02)
        loss_fn = nn.BCEWithLogitsLoss()
        for step in range(STEPS):
            idx = torch.cat(
                [
                    pos[torch.randint(len(pos), (96,))],
                    neg[torch.randint(len(neg), (416,))],
                ]
            )
            if step == 900:
                optimizer.param_groups[0]["lr"] = 0.0006
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(net(X[idx]).flatten(), target[idx])
            loss.backward()
            optimizer.step()
        models.append([p.detach().double().numpy().round(7) for p in net.parameters()])
    return (mean, scale, models), dict(
        seed=SEEDS,
        steps=STEPS,
        positives=int(y.sum()),
        negatives=int((~y).sum()),
        torch=str(torch.__version__),
        batch_positive=96,
        batch_negative=416,
    )


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -60, 60)))


def predict(x, model):
    mean, scale, models = model
    values = np.clip((features(x) - mean) / scale, -5, 5)
    total = 0.0
    for a, b, c, d, e, f in models:
        h = values @ a.T + b
        h = h * sigmoid(h)
        h = h @ c.T + d
        h = h * sigmoid(h)
        total += sigmoid(h @ e.T + f)[:, :, 0]
    return (total / len(models)).astype(np.float32)


def alarms(scores, allow, threshold):
    """Global 100 ms lockout. Two adjacent dominant predictions must agree."""
    i = np.arange(len(scores))
    foot = np.argmax(scores, axis=1)
    high = scores[i, foot]
    gated = np.where(
        allow & (high >= np.float32(threshold)) & (high - scores[i, 1 - foot] > 0.08),
        foot,
        -1,
    )
    confirmed = np.flatnonzero((gated[1:] == gated[:-1]) & (gated[1:] >= 0)) + 1
    hits = np.full(len(scores), -1, np.int8)
    ready = 0
    for k in confirmed:
        if k >= ready:
            hits[k] = foot[k]
            ready = k + 50
    return hits


def score(samples, threshold):
    hits = detected = short = short_hit = events = pre = 0
    leads = []
    nongap = nongap_hits = 0
    for s in samples:
        y = s["y"]
        pulse = alarms(s["scores"], s["allow"], threshold)
        ticks = np.flatnonzero(pulse >= 0)
        if not s["meta"]["course"].startswith("gap"):
            nongap += 1
            nongap_hits += len(ticks)
        hits += len(ticks)
        ids = y[ticks, pulse[ticks]]
        events += len(s["events"])
        short += sum(duration <= 10 for _, _, duration in s["events"])
        # The lockout exceeds the width of the target window.
        good = ids[ids > 0]
        need(len(good) == len(set(good)), "Double credit")
        for k, idx in zip(ticks, ids, strict=True):
            if idx:
                onset, foot, duration = s["events"][idx - 1]
                need(pulse[k] == foot and 8 <= onset - k <= 20, "Wrong match")
                detected += 1
                short_hit += int(duration <= 10)
                leads.append(int(onset - k) * 2)
                pre += int(onset == min(e[0] for e in s["events"]))
    return dict(
        episodes=len(samples),
        alarms=hits,
        false=hits - detected,
        events=events,
        detected=detected,
        precision=detected / hits if hits else None,
        recall=detected / events if events else None,
        f1=2 * detected / (hits + events) if hits + events else None,
        short_events=short,
        short_detected=short_hit,
        lead_ms_median=float(np.median(leads)) if leads else None,
        first_detected=pre,
        contact_episodes=sum(bool(s["events"]) for s in samples),
        nongap_episodes=nongap,
        nongap_alarms=nongap_hits,
    )


def select(cal):
    curve = [dict(threshold=i / 100, **score(cal, i / 100)) for i in range(10, 100, 2)]
    need(curve[0]["events"] > 0, "Calibration events required")
    chosen = max(
        curve, key=lambda r: (r["f1"], r["short_detected"], -r["false"], r["threshold"])
    )
    return chosen["threshold"], curve


def header(model, threshold):
    mean, scale, models = model
    lines = [
        "#pragma once",
        "// Frozen Cadence onset model. Values are ranking scores, not probabilities.",
        "namespace foresight::forecast_weights {",
        f"inline constexpr int members={len(models)};",
        f"inline constexpr float threshold={threshold:.2f}f;",
    ]

    def add(name, vector):
        a = np.ravel(vector)
        lines.append(f"inline constexpr double {name}[{len(a)}] = {{")
        for i in range(0, len(a), 8):
            lines.append("    " + ", ".join(f"{x:.8f}" for x in a[i : i + 8]) + ",")
        lines.append("};")

    add("mean", mean)
    add("scale", scale)
    for i, name in enumerate(("w0", "b0", "w1", "b1", "w2", "b2")):
        add(name, [m[i] for m in models])
    lines.append("}  // namespace foresight::forecast_weights")
    return ("\n".join(lines) + "\n").encode("ascii")


PROBE = r"""
#include "forecast.hpp"
#include <cstdint>
#include <cstdio>
#include <limits>

int main() {
    foresight::Forecast f;
    std::array<float,116> x{};
    x[42]=std::numeric_limits<float>::quiet_NaN();
    auto bad=f.step(x);
    if (bad.hit!=-1 || bad.scores[0] || bad.scores[1]) return 1;
    std::uint32_t n;
    while(std::fread(&n,sizeof(n),1,stdin)==1) {
        f.reset();
        for(std::uint32_t i=0;i<n;++i) {
            if(std::fread(x.data(),sizeof(float),116,stdin)!=116) return 2;
            auto e=f.step(x);
            float row[3]{e.scores[0],e.scores[1],float(e.hit)};
            if(std::fwrite(row,sizeof(float),3,stdout)!=3) return 3;
        }
    }
    return std::ferror(stdin) ? 4 : 0;
}
"""


def native(packets, wsl=False):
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
            timeout=60,
        )
        with tempfile.TemporaryFile() as file:
            for x in packets:
                file.write(len(x).to_bytes(4, "little"))
                file.write(x.astype("<f4").tobytes())
            file.seek(0)
            raw = subprocess.run(
                prefix + ["./" + name + "/probe"],
                cwd=RT,
                stdin=file,
                stdout=subprocess.PIPE,
                check=True,
                timeout=180,
            ).stdout
    out = np.frombuffer(raw, dtype="<f4").reshape(sum(map(len, packets)), 3)
    return np.split(out, np.cumsum([len(x) for x in packets])[:-1])


def verify(samples, threshold, wsl):
    packets = [s["x"] for s in samples]
    actual = native([*packets, packets[0]], wsl)
    need(np.array_equal(actual[0], actual[-1]), "Cross-episode leakage")
    peak = 0.0
    for s, out in zip(samples, actual[:-1], strict=True):
        peak = max(peak, float(np.abs(s["scores"] - out[:, :2]).max()))
        need(
            peak < 1.0e-6
            and np.array_equal(out[:, 2], alarms(s["scores"], s["allow"], threshold)),
            "Forecast parity failure",
        )
    ticks = sum(map(len, packets))
    return dict(
        ticks=ticks,
        foot_frames=2 * ticks,
        max_error=peak,
        alarm_exact=True,
        reset_exact=True,
    )


def run(out=REPORT, wsl=False):
    samples = load()
    print("Validated", len(samples), "historical episodes", flush=True)
    model, training = train(samples)
    print("Fit", training, flush=True)
    for s in samples:
        s["scores"] = predict(s["x"], model)
        s["scores"][~s["allow"]] = 0.0
    parts = {p: [s for s in samples if s["part"] == p] for p in SPLITS}
    threshold, curve = select(parts["calibrate"])
    weights = RT / "forecast_weights.hpp"
    raw = header(model, threshold)
    if weights.exists():
        need(weights.read_bytes() == raw, "Retraining differs from frozen observer")
    else:
        weights.write_bytes(raw)
    print("Threshold", threshold, flush=True)
    parity = verify(samples, threshold, wsl)
    totals = {k: score(v, threshold) for k, v in parts.items()}
    courses = {
        c: score([s for s in samples if s["meta"]["course"] == c], threshold)
        for group in SPLITS.values()
        for c in group
    }
    report = dict(
        summary_sha256=SOURCE,
        capture_sha256=digest(CAPTURE / "index.json"),
        source_sha256=digest(Path(__file__)),
        header_sha256=digest(RT / "forecast.hpp"),
        weights_sha256=digest(weights),
        signals_sha256=digest(RT / "signals.hpp"),
        splits=SPLITS,
        threshold=threshold,
        training=training,
        calibration_curve=curve,
        cpp=parity,
        totals=totals,
        courses=courses,
        episodes=[
            dict(**s["meta"], split=s["part"], **score([s], threshold)) for s in samples
        ],
        scope="246 historical Cadence SIL episodes, Relay, Pivot, Cadence. Whole courses disjoint including source and policy seeds. Correlated episode prefixes. No hardware data or Foresight runs.",
        training_rule="Two 70-48-24-1 SiLU networks averaged across seeds. Feet mirrored and weights shared. "
        "Current and 8/20 ms historical proprioception, unmodified target, inertial, state and policy age, terrain edges, "
        "raw wall evidence and planar toe/heel projection. Training examples gated by motion and recent edge. "
        "Censored trailing negatives omitted. Class-balanced resampling makes scores unsuitable as probabilities.",
        selection="Only 217 mm calibration. F1 over one-to-one alerts with 16..40 ms lead. Sweep 0.10..0.98 in steps of 0.02. "
        "Break ties by short hits, fewer false alarms, then higher threshold.",
        scoring="Physical event onset j is the timestamp after integration j-1. Same-foot gaps <=40 ms merged. "
        "Send tick k must satisfy 8<=j-k<=20. Lead measured before transport, at sender. Includes terminal events. "
        "A short event spans <=10 ms inclusive. Two dominant predictions (>0.08 margin), same side, 100 ms global lockout. "
        "Scores outside eligible recent terrain are zeroed. All events and alerts retained in denominators.",
    )
    out.parent.mkdir(exist_ok=True, parents=True)
    out.write_bytes((json.dumps(report, indent=2, allow_nan=False) + "\n").encode())
    print(parity, totals)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--wsl", action="store_true")
    p.add_argument("--out", type=Path, default=REPORT)
    args = p.parse_args()
    run(args.out, args.wsl)
