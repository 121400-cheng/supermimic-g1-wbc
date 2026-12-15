"""Post-hoc 500 Hz contact feasibility study. No change to the frozen 50 Hz treatment."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from tools.fit_rebound import HOLD, TRAIN, SOURCE, TRIGGER
from tools.servo_stress import require
from tools.step_data import sha, check

SEEDS = (4301, 4302)
ROOT = Path("runs/g1_relay/eval")


def features(samples):
    """Only delivered encoder and inertial packets. The previous target precedes this decision."""
    mirror = np.array([[1] * 6, [1, -1, -1, 1, 1, -1]], np.float32)
    n = len(samples)

    def legs(k):
        return samples[k][:, :12].reshape(n, 2, 6) * mirror

    q, v = legs("q"), legs("dq")
    w = samples["imu_ang_vel"][:, None, :] * np.array([[1, 1, 1], [-1, 1, -1]], np.float32)
    g = samples["projected_gravity"][:, None, :] * np.array([[1, 1, 1], [1, -1, 1]], np.float32)
    previous = np.maximum(0, np.arange(n) - 1)
    terms = [q, v, legs("q_des")[previous] - q, w, g]
    for stride in (1, 3, 6, 10):
        i = np.maximum(0, np.arange(n) - stride)
        terms.extend([v - v[i], w - w[i]])
    # Tick 0 precedes the first post-step contact label and must never be used for training.
    return np.concatenate(terms, axis=-1)[1:]


def load():
    from cpp_deploy.run_sil import TRACE

    check(ROOT / "summary.json", SOURCE)
    blocks = []
    for row in json.loads((ROOT / "summary.json").read_bytes())["episodes"]:
        if not row["actor"].startswith("relay_"):
            continue
        for field in ("trace", "csv"):
            check(ROOT / row[field], row[field + "_sha256"])
        samples = np.fromfile(ROOT / row["trace"], dtype=TRACE)
        with (ROOT / row["csv"]).open() as f:
            keys = next(f).strip().split(",")
            data = np.loadtxt(f, delimiter=",", usecols=[keys.index(k) for k in ("t", "left_wall", "right_wall")])
        require(
            len(samples) == len(data) == row["ticks"]
            and np.allclose(data[:, 0] * 1e6, samples["now_us"] + 2000)
            and (samples["timestamp_us"] <= samples["now_us"]).all()
            and row["course"] in TRAIN + HOLD,
            "Cross-clock mismatch",
        )
        blocks.append(dict(x=features(samples), wall=data[:, 1:].astype(bool), row=row))
    require(len(blocks) == 48, "Wrong training source")
    return blocks


def train(blocks):
    fit = [b for b in blocks if b["row"]["course"] in TRAIN]
    x = np.concatenate([b["x"] for b in fit])
    x = x.reshape(-1, x.shape[-1])
    y = np.concatenate([b["wall"][:-1] for b in fit]).reshape(-1)
    mean = x.mean(axis=0, dtype=float).astype(np.float32)
    std = x.std(axis=0, dtype=float).clip(0.015).astype(np.float32)
    tensor = torch.from_numpy(((x - mean) / std).clip(-6, 6))
    target = torch.from_numpy(y.astype(np.float32))
    loss = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([2.0]))
    models = []
    for seed in SEEDS:
        torch.manual_seed(seed)
        net = nn.Sequential(nn.Linear(x.shape[1], 48), nn.SiLU(), nn.Linear(48, 24), nn.SiLU(), nn.Linear(24, 1))
        opt = torch.optim.AdamW(net.parameters(), lr=0.003)
        for epoch in range(22):
            if epoch == 17:
                opt.param_groups[0]["lr"] = 0.0008
            for i in torch.randperm(len(target)).split(2048):
                opt.zero_grad(set_to_none=True)
                loss(net(tensor[i]).flatten(), target[i]).backward()
                opt.step()
        models.append(net.eval().requires_grad_(False))
    return mean, std, models


def counts(wall, alarm, step):
    # Emit scores at 2,4,...ms or 20,40,...ms, never at the terminal state.
    k = np.arange(1, len(wall))
    sample = k % step == 0
    require(wall.shape == (len(alarm) + 1, 2) and alarm.shape[1] == 2, "Policy clock mismatch")
    hit = alarm & sample[:, None]
    actual = wall[:-1]
    total = observable = found = 0
    delays = []
    for side in (0, 1):
        ticks = np.flatnonzero(wall[:, side]) + 1
        if not len(ticks):
            continue
        for run in np.split(ticks, np.flatnonzero(np.diff(ticks) > 20) + 1):
            total += 1
            slots = run[(run % step == 0) & (run < len(wall))]
            observable += int(bool(len(slots)))
            detections = slots[hit[slots - 1, side]]
            if len(detections):
                found += 1
                delays.append(int(2 * (detections[0] - run[0])))
    return dict(
        tp=int((hit & actual).sum()),
        fp=int((hit & ~actual).sum()),
        fn=int((~hit & actual & sample[:, None]).sum()),
        observed_slots=int(sample.sum() * 2),
        events=total,
        observable=observable,
        hit=found,
        delays=delays,
    )


def pool(rows):
    sums = {k: sum(r[k] for r in rows) for k in rows[0] if k != "delays"}
    delays = [t for row in rows for t in row["delays"]]
    tp, fp, fn = (sums[k] for k in ("tp", "fp", "fn"))
    return dict(
        **sums,
        episodes=len(rows),
        precision=tp / (tp + fp) if tp + fp else None,
        recall=tp / (tp + fn) if tp + fn else None,
        false_positive_fraction=fp / (sums["observed_slots"] - tp - fn)
        if sums["observed_slots"] > tp + fn
        else None,
        median_ms=float(np.median(delays)) if delays else None,
        p95_ms=int(np.quantile(delays, 0.95, method="higher")) if delays else None,
    )


def run(out):
    torch.set_num_threads(1)
    blocks = load()
    mean, std, nets = train(blocks)
    out.mkdir(parents=True, exist_ok=True)
    bundle = out / "fast_weights.npz"
    arrays = {f"m{i}_{k}": v.numpy() for i, net in enumerate(nets) for k, v in net.state_dict().items()}
    np.savez_compressed(bundle, mean=mean, std=std, **arrays)
    with np.load(bundle, allow_pickle=False) as saved:
        for i, net in enumerate(nets):
            net.load_state_dict({k: torch.from_numpy(saved[f"m{i}_{k}"]) for k in net.state_dict()})
    rows = []
    for b in blocks:
        row = b["row"]
        tensor = torch.from_numpy(((b["x"] - mean) / std).clip(-6, 6))
        y = torch.stack([net(tensor).sigmoid().squeeze(-1) for net in nets]).mean(0).numpy()
        group = "fit" if row["course"] in TRAIN else "gap" if row["scene"] == "gap" else "stairs"
        rows.append(
            dict(
                case=row["case"],
                actor=row["actor"],
                group=group,
                **{key: counts(b["wall"], y >= TRIGGER, step) for key, step in (("hz50", 10), ("hz500", 1))},
            )
        )
    totals = {
        group: {key: pool([r[key] for r in rows if r["group"] == group]) for key in ("hz50", "hz500")}
        for group in ("gap", "stairs", "fit")
    }
    data = dict(
        summary_sha256=SOURCE,
        threshold=TRIGGER,
        seeds=SEEDS,
        train=TRAIN,
        holdout=HOLD,
        latency_ms=[2, 6, 12, 20],
        weights_sha256=sha(bundle),
        source_sha256=sha(Path(__file__)),
        scope="Exploratory historical Relay only. Binary wall score from delivered IMU, q, dq and previous "
        "target. Same trained observer sampled at both cadences. The last post-step state has no decision. "
        "Wall clusters split at more than 40 ms. No policy feedback, transport or timed inference test.",
        totals=totals,
        episodes=rows,
    )
    (out / "fast.json").write_bytes((json.dumps(data, indent=2, allow_nan=False) + "\n").encode())
    print(totals["gap"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("review/g1-rebound"))
    run(p.parse_args().out)
