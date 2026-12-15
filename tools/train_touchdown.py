"""Fit first-load time and ankle X from the fixed G1 Step corpus. Run as python -m tools.train_touchdown."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from step_policy import PhaseModel, features
from touchdown_policy import BIN_MS, HORIZON_MS, LOAD_N, NO_LOAD, TouchdownModel
from tools.foothold_phase import read_csv
from tools.step_data import MAX_TILT, SIDES, STRIDE, check, sha
from tools.train_step import BATCH, SCENES, SEEDS, write_json

INDEX = "53f76e54f912425a39a8039b27e175c282f2a5e3e3587955b4a98dabbda34cd2"
PHASE = {"s1": "423a4d4cacd74b36a792a060dfa47848bace32dd65a47404c4cb6fc91b2eb804",
         "s2": "7160c029f33c151774e36c74b523d0071ec35656037a239ce3899587432d9af3"}
TICK_MS = 2
HORIZON = HORIZON_MS // TICK_MS
EPOCHS = 42


def labels(d, tick):
    """Return only currently unloaded feet with an intact 160 ms window at 500 Hz."""
    if (tick.ndim != 1 or tick.dtype.kind not in "iu" or (tick < 1).any() or (tick > len(d)).any()
            or (tick[1:] <= tick[:-1]).any() or not np.allclose(
                d["t"], (np.arange(len(d)) + 1) / 500., atol=1e-8, rtol=0)):
        raise ValueError("Invalid observation or post-step telemetry clock")
    tick = tick.astype(np.int64)
    load = np.stack([d[side + "_support_fz"] for side in SIDES], axis=1)
    ankle = np.stack([d[side + "_ankle_x"] for side in SIDES], axis=1)
    if not (np.isfinite(load).all() and np.isfinite(ankle).all() and np.isfinite(d["x"]).all()):
        raise ValueError("Invalid load or position")
    healthy = ((d["stop"] == 0) & (d["survived"] == 1) & (d["fail_drop"] == 0)
               & (d["z_stance"] >= -.35) & (d["pelvis_tilt_deg"] <= MAX_TILT)
               & (d["torso_tilt_deg"] <= MAX_TILT))
    bad = np.r_[0, (~healthy).cumsum()]
    # At policy tick t, row t-1 describes the current state. Future rows are t ... t+79.
    full = tick[tick + HORIZON <= len(d)]
    good = np.flatnonzero(bad[full + HORIZON] == bad[full - 1])
    row, side = np.nonzero(load[full[good] - 1] < LOAD_N)
    idx = good[row]
    now = tick[idx] - 1
    future = load[tick[idx, None] + np.arange(HORIZON), side[:, None]] >= LOAD_N
    event = future.any(axis=1)
    delta = np.where(event, future.argmax(axis=1) + 1, -1)
    # Non-events receive a classification label only, never a fictitious landing position.
    x = np.full(len(now), np.nan, np.float32)
    x[event] = ankle[now[event] + delta[event], side[event]] - d["x"][now[event]]
    stats = dict(frames=len(tick), truncated=len(tick) - len(full), unhealthy=len(full) - len(good),
                 healthy=len(good), loaded_feet=2 * len(good) - len(now), free_feet=len(now),
                 events=int(event.sum()), no_load=int((~event).sum()))
    return idx, side, delta, x, stats


def classes(delta):
    # First index is +2 ms. A hit at exactly 20 ms stays in bin zero.
    return torch.where(delta > 0, (delta - 1) // (BIN_MS // TICK_MS), NO_LOAD)


def load_data(data, source):
    index = data / "index.json"
    check(index, INDEX)
    meta = json.loads(index.read_bytes())
    if not (meta["complete"] and meta["policy_hz"] == 50 and meta["physics_hz"] == 500
            and len(meta["episodes"]) == 208):
        raise ValueError("Expected the complete Step corpus")
    groups = {"regression": [], "holdout": []}
    counts = {split: Counter() for split in groups}
    courses = {}
    for r in meta["episodes"]:
        split = r["split"]
        if courses.setdefault(r["course"], split) != split:
            raise ValueError("Course crosses split boundary")
        csv = source / r["actor"] / (r["case"] + ".csv")
        file = data / r["file"]
        check(csv, r["csv_sha256"])
        check(file, r["sha256"])
        d = read_csv(csv)
        with np.load(file, allow_pickle=False) as inputs:
            tick, obs = inputs["tick"], inputs["obs"]
        if (len(d) != r["ticks"] or obs.shape != (r["frames"], 997) or len(obs) != len(tick)
                or not np.array_equal(tick, STRIDE * np.arange(1, len(obs) + 1))
                or obs.dtype != np.float32 or not np.isfinite(obs).all()):
            raise ValueError(f"Inconsistent observations for {file}")
        idx, side, delta, x, stats = labels(d, tick)
        f = features(torch.from_numpy(obs))[idx, side]
        scene = torch.full((len(idx),), SCENES.index(r["scene"]), dtype=torch.long)
        groups[split].append((f, torch.from_numpy(delta), torch.from_numpy(x), scene))
        counts[split].update(stats)
        counts[split]["episodes"] += 1
    samples = {split: tuple(map(torch.cat, zip(*episodes, strict=True))) for split, episodes in groups.items()}
    for split, (_, delta, _, _) in samples.items():
        counts[split]["courses"] = sum(s == split for s in courses.values())
        counts[split]["time_bins"] = torch.bincount(classes(delta), minlength=9).tolist()
    return samples, dict(index_sha256=INDEX, counts=counts, physics_hz=500, policy_hz=50,
                         labels="Unloaded feet with healthy full windows. First load >= 20 N at 2 ms resolution.",
                         x="Ankle world X at first load minus pelvis world X at the decision, metres.")


def objective(model, x, delta, target):
    raw = model.logits(x)
    logits = raw[:, :9]
    bins = classes(delta)
    # Penalize cumulative probability error at each deadline as well as exact-bin errors.
    cdf = logits.softmax(-1).cumsum(-1)[:, :NO_LOAD]
    truth = bins[:, None] <= torch.arange(NO_LOAD)
    loss = F.cross_entropy(logits, bins) + (cdf - truth.float()).square().mean()
    hit = delta > 0
    if hit.any():
        predicted_x = model.decode(raw[hit])[:, 9]
        loss = loss + F.smooth_l1_loss(predicted_x / .03, target[hit] / .03)
    return loss


@torch.no_grad()
def measure(model, phase, data):
    x, delta, target, scene = data
    p = model.decode(model.logits(x))
    old = phase.decode(phase.logits(x))
    out = {}
    for i, name in enumerate((*SCENES, "all")):
        keep = scene == i if name != "all" else torch.ones_like(scene, dtype=torch.bool)
        if not keep.any():
            continue
        y = delta[keep]
        prob = p[keep, :9]
        hits = keep & (delta > 0)
        metrics = dict(free_feet=int(keep.sum()), events=int(hits.sum()),
                       bin_accuracy=float((prob.argmax(1) == classes(y)).float().mean()),
                       load_brier=float((1 - prob[:, -1] - (y > 0).float()).square().mean()))
        if hits.any():
            # Timing and X are conditional on real events, including those missed by the classifier.
            times = delta[hits] * TICK_MS
            masses = p[hits, :NO_LOAD]
            means = (masses @ (torch.arange(NO_LOAD) * BIN_MS + (BIN_MS + TICK_MS) / 2)
                     / masses.sum(1).clamp_min(1e-8))
            err = (p[hits, 9] - target[hits]).abs() * 1000
            fixed = (old[hits, 2] - target[hits]).abs() * 1000
            metrics.update(x_mae_mm=float(err.mean()), x_p90_mm=float(err.quantile(.9)),
                           phase100_x_mae_mm=float(fixed.mean()), phase100_x_p90_mm=float(fixed.quantile(.9)),
                           time_mae_ms=float((means - times).abs().mean()),
                           fixed100_time_mae_ms=float((100 - times).abs().float().mean()))
        out[name] = metrics
    return out


def train(path, seed, phase_path, phase_sha, data, epochs=EPOCHS):
    check(phase_path, phase_sha)
    phase = PhaseModel().eval()
    phase.load_state_dict(torch.load(phase_path, map_location="cpu", weights_only=True)["model"])
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed + 1)
    x, delta, target, _ = data["regression"]
    model = TouchdownModel()
    model.center.copy_(x.mean(0))
    model.spread.copy_(x.std(0, correction=0).clamp_min(.02))
    optimizer = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=.0005)
    recipe = dict(version=1, seed=seed, index_sha256=INDEX, epochs=epochs, batch=BATCH,
                  horizon_ms=HORIZON_MS, load_n=LOAD_N, bin_ms=BIN_MS, phase_sha256=phase_sha)
    history = []
    for epoch in range(1, epochs + 1):
        lr = .002 if epoch <= 24 else .0007 if epoch <= 36 else .00025
        optimizer.param_groups[0]["lr"] = lr
        total = 0.
        for idx in torch.randperm(len(x), generator=generator).split(BATCH):
            optimizer.zero_grad(set_to_none=True)
            loss = objective(model, x[idx], delta[idx], target[idx])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2., error_if_nonfinite=True)
            optimizer.step()
            total += float(loss.detach()) * len(idx)
        history.append(dict(epoch=epoch, train=total / len(x), lr=lr))
        if epoch % 12 == 0 or epoch == epochs:
            print(seed, history[-1], flush=True)
    # Evaluate the held-out courses only after the predeclared last epoch.
    model.eval()
    result = dict(recipe=recipe, epoch=epochs, last=history[-1],
                  training=measure(model, phase, data["regression"]),
                  validation=measure(model, phase, data["holdout"]))
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save(dict(recipe=recipe, epoch=epochs, model=model.state_dict(), history=history), tmp)
    tmp.replace(path)
    result["sha256"] = sha(path)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("runs/g1_lead"))
    parser.add_argument("--step", type=Path, default=Path("runs/g1_step"))
    parser.add_argument("--source", type=Path, default=Path("runs/g1_stride/eval"))
    parser.add_argument("--review", type=Path, default=Path("review/g1-lead"))
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    data, source = load_data(args.step / "data", args.source)
    print(source, flush=True)
    models = {}
    for tag, seed in SEEDS.items():
        path = args.root / "train" / tag / "touchdown.pt"
        models[tag] = train(path, seed, args.step / "train" / tag / "phase.pt", PHASE[tag], data)
        print(tag, models[tag]["validation"]["all"], flush=True)
    write_json(args.review / "fit.json", dict(data=source, models=models, torch=str(torch.__version__)))


if __name__ == "__main__":
    main()
