"""Causal, advisory-only two-foot load estimator. NumPy inference, CPU Torch training."""

from __future__ import annotations
import numpy as np

from tools import pulse_contact as pc
from tools.bridge_contact_data import D, N
from tools.pulse_contact_data import HISTORY, check

# Forecast offsets measured in simulation ticks (2 ms). Zero requests a
# complete plan-time trajectory using only the launch observation.
LEADS = (0, 1, 5, 10)
SEEDS = (17, 73)
EPOCHS = 32
TAPS = (0, 5, 12)
CENTER = np.array(
    [95, 0.3, -22, -0.74, 3, 0.15, 30, 0.2, 0.65, 0.3, 0.9, 0.25, 0, -20, 0.02, 64, 8]
)
RECENTER = np.array([0.0] * 10 + [82.0, -0.74, 18.0])
SCALE = np.array([0.5] * 10 + [10.0, 0.03, 10.0])


def sensor_stream(load, delay=4, gains=(1.0, 1.0)):
    """Optional instrument only. Frame j-1 ends at j, so 8 ms delay reads j-5."""
    a = np.asarray(load, float)
    check(
        isinstance(delay, int)
        and 1 <= delay < HISTORY
        and a.ndim == 3
        and a.shape[2] == 2
        and a.shape[1] >= HISTORY,
        "Invalid simulated sensor",
    )
    start = HISTORY - 1 - delay
    measured = a[:, start : start + a.shape[1] - HISTORY] * np.asarray(gains)
    check(
        np.isfinite(measured).all() and np.all(measured >= 0), "Invalid delayed sample"
    )
    return np.minimum(5 * np.rint(measured / 5), 800.0)


def features(x, z, lead, targets=None, sensor=None):
    """Return features for post-step target k, inclusive source k+1-lead.

    targets are zero-based. For targets earlier than the requested lead,
    the estimate comes from launch. Supplying only a prefix must suffice.
    """
    x, z = np.asarray(x, float), np.asarray(z, float)
    k = np.arange(N) if targets is None else np.asarray(targets)
    check(
        lead in LEADS
        and k.ndim == 1
        and k.dtype.kind in "iu"
        and len(k) > 0
        and k.min() >= 0
        and k.max() < N,
        "Invalid horizon",
    )
    check(
        x.ndim == 2
        and x.shape[1] == len(CENTER)
        and z.ndim == 3
        and z.shape[0] == len(x)
        and z.shape[2] == D,
        "Input shape",
    )
    issued = np.maximum(k + 1 - lead, 0) if lead else np.zeros_like(k)
    check(z.shape[1] > issued.max(), "Insufficient history")
    plan = np.broadcast_to(
        ((x - CENTER) / pc.SCALE)[:, None, :], (len(x), len(k), len(CENTER))
    )
    t = np.broadcast_to(k + 1, plan.shape[:2])
    phase = (2 * t - x[:, 0, None]) / 30.0
    gap = np.broadcast_to((k + 1 - issued) / 10.0, phase.shape)
    time = np.stack(
        (phase, np.tanh(phase * 2), (t - 50) / 25, gap, np.minimum(gap, 1)), axis=-1
    )
    taps = [(z[:, np.maximum(issued - i, 0)] - RECENTER) / SCALE for i in TAPS]
    if sensor is not None:
        check(sensor.shape == (len(x), len(z[0]), 2), "Missing aligned load samples")
        taps.extend(sensor[:, np.maximum(issued - i, 0)] / pc.BW for i in (0, 2, 5))
    a = np.concatenate([plan, time, *taps], axis=2)
    check(np.isfinite(a).all(), "Nonfinite plan or controller output")
    return a.clip(-4, 4).astype(np.float32)


def predict(models, x, z, lead=5, targets=None, sensor=None):
    """The estimator never consumes plant force, controller arm or route identifiers."""
    a = features(x, z, lead, targets, sensor)
    check(len(models) > 0, "Empty ensemble")
    output = []
    for model in models:
        h = a
        for i, (w, b) in enumerate(model):
            h = h @ np.asarray(w, np.float32).T + np.asarray(b, np.float32)
            if i + 1 < len(model):
                h = h / (1 + np.exp(-np.clip(h, -60, 60)))
        logits = h[..., :4].astype(float)
        p = np.exp(logits - logits.max(axis=-1, keepdims=True))
        force = pc.BW * np.logaddexp(0.0, h[..., 4:].astype(float))
        output.append(
            np.concatenate([p / p.sum(axis=-1, keepdims=True), force], axis=-1)
        )
    out = np.mean(output, axis=0)
    check(out.shape[-1] == 6 and np.isfinite(out).all(), "Invalid load forecast")
    return out


def train(rows, x, z, loads, sensor=None):
    """Reference loads are labels. Optional delayed, quantized samples enter separately."""
    import torch
    from torch import nn
    from torch.nn import functional as F

    torch.set_num_threads(1)
    check(
        loads.shape == (len(rows), HISTORY + N, 2)
        and np.isfinite(loads).all()
        and np.all(loads >= 0),
        "Invalid training load",
    )
    inputs = torch.from_numpy(
        np.stack([features(x, z, k, sensor=sensor) for k in LEADS])
    ).flatten(1, 2)
    mask = pc.stable(loads)
    modes = torch.from_numpy(
        (2 * mask[..., 0] + mask[..., 1]).reshape(-1).astype(np.int64)
    )
    force = torch.tensor(loads[:, HISTORY:] / pc.BW, dtype=torch.float32).flatten(0, 1)
    mass = pc.priors(rows)
    weight = torch.tensor(np.repeat(mass / mass.mean(), N), dtype=torch.float32)
    out = []
    for seed in SEEDS:
        torch.manual_seed(seed)
        model = nn.Sequential(
            nn.Linear(inputs.shape[-1], 48),
            nn.SiLU(),
            nn.Linear(48, 24),
            nn.SiLU(),
            nn.Linear(24, 6),
        )
        opt = torch.optim.AdamW(model.parameters(), lr=0.004, weight_decay=0.008)
        for epoch in range(EPOCHS):
            if epoch == EPOCHS * 3 // 4:
                opt.param_groups[0]["lr"] = 0.001
            for i in torch.randperm(len(modes)).split(1024):
                inp = inputs[torch.randint(len(LEADS), i.shape), i]
                h = model(inp)
                ce = F.cross_entropy(h[:, :4], modes[i], reduction="none")
                err = F.smooth_l1_loss(
                    F.softplus(h[:, 4:]), force[i], beta=0.3, reduction="none"
                )
                loss = (weight[i] * (ce + 0.6 * err.mean(1))).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
        out.append(
            [
                [m.weight.detach().numpy().tolist(), m.bias.detach().numpy().tolist()]
                for m in model
                if isinstance(m, nn.Linear)
            ]
        )
    return out
