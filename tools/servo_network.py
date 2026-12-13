"""Offline command-to-position Actuator Networks and residuals over a frozen servo.

Inputs use one joint's timestamped command differences only. Scaling, clipping
and weights come solely from A. No teacher forcing at inference. The fitted
network is a static numeric dictionary runnable without PyTorch or pickle.
"""
from __future__ import annotations

import numpy as np

from tools.anchor_history import window
from tools.fit_anchor_g1 import LAGS_MS, causal_indices

SEEDS = (1701, 4721, 9157)
EPOCHS = 60
STRIDE = 3
BATCH = 512
WIDTH = 32
START = 200_000_000
SECOND = 1_000_000_000


def features(t, u):
    t, u = np.asarray(t), np.asarray(u, dtype=np.float64)
    if (t.dtype != np.int64 or t.ndim != 1 or u.shape != t.shape or len(t) < 2 or t[0] != 0
            or not np.isfinite(u).all() or np.any(t[1:] <= t[:-1])):
        raise ValueError("Expected finite commands and a monotone nanosecond clock from zero")
    idx = causal_indices(t)
    # A constant change of joint reference cannot affect these features.
    x = np.zeros((len(t), len(LAGS_MS)-1), dtype=np.float64)
    x[-len(idx):] = u[idx[:,1:]] - u[idx[:,0],None]
    return x


def calibrate(t, values, prefix_q):
    """Use an expanding offset in [0.2,1) s, then freeze it for the entire trial."""
    lo, hi = np.searchsorted(t, (START, SECOND))
    if (lo >= hi or hi >= len(t) or np.shape(prefix_q) != (hi,)
            or not np.isfinite(prefix_q).all() or np.shape(values) != np.shape(t)
            or not np.isfinite(values).all()):
        raise ValueError("Require a full trace and exactly the first second of feedback")
    y = np.asarray(values, dtype=np.float64).copy()
    error = prefix_q[lo:hi] - y[lo:hi]
    y[lo:hi] += np.cumsum(error) / np.arange(1, 1+hi-lo)
    y[hi:] += error.mean()
    return y


def correction(x, weights):
    """Evaluate the exported linear and nonlinear paths in double precision."""
    linear, w1, b1, w2, b2, w3 = (np.asarray(weights[k], dtype=np.float64)
                                 for k in ("skip.weight","net.0.weight","net.0.bias",
                                           "net.2.weight","net.2.bias","net.4.weight"))
    h = np.tanh(x @ w1.T + b1)
    h = np.tanh(h @ w2.T + b2)
    return (h @ w3.T + x @ linear.T).reshape(len(x))


def predict_members(t, u, prefix_q, model, base):
    """base may be u or the uncalibrated physical response. Return one column per seed."""
    return infer_features(t, features(t, u), prefix_q, model, base)


def infer_features(t, x, prefix_q, model, base):
    scales = np.asarray(model["x_scale"])
    if (model["lags_ms"] != LAGS_MS[1:].tolist() or scales.shape != (len(LAGS_MS)-1,)
            or not np.isfinite(scales).all() or np.any(scales <= 0) or not 0 < model["y_scale"] < np.inf
            or x.shape != (len(t), len(scales)) or np.shape(base) != (len(t),)):
        raise ValueError("Invalid network metadata")
    z = np.clip(x / scales, -4., 4.)
    out = []
    for member in model["members"]:
        dynamic = model["y_scale"] * correction(z, member["weights"])
        out.append(calibrate(t, base + dynamic, prefix_q))
    return np.column_stack(out)


def _prepare(t, u, q, base):
    # Retain no fields beyond the end of the second fit burst.
    n = np.searchsorted(t, 62_000_000_000)
    t, u, q, base = (np.asarray(v[:n]) for v in (t, u, q, base))
    used = np.flatnonzero(window(t, "fit"))
    lo, hi = np.searchsorted(t, (START, SECOND))
    if lo >= hi or len(used)<100 or t[used[-1]] < 32_200_000_000 or t[used[0]]>=30_000_000_000:
        raise ValueError("Expected both fit bursts")
    idx = np.r_[lo:hi, used]
    x = features(t,u)[idx]
    error = q[idx]-base[idx]
    if not np.isfinite(error).all():
        raise ValueError("Non-finite position")
    return x, error-error[:hi-lo].mean(), hi-lo


def fit(train, validation, *, seeds=SEEDS, epochs=EPOCHS):
    """train and validation tuples are (t_ns, u, q, base). B picks checkpoints only."""
    import torch
    from torch import nn

    class ActuatorNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.skip = nn.Linear(len(LAGS_MS)-1, 1, bias=False)
            self.net = nn.Sequential(nn.Linear(len(LAGS_MS)-1, WIDTH), nn.Tanh(),
                                     nn.Linear(WIDTH, WIDTH//2), nn.Tanh(),
                                     nn.Linear(WIDTH//2, 1, bias=False))
            nn.init.zeros_(self.skip.weight)
            nn.init.zeros_(self.net[-1].weight)

        def forward(self, x):
            return (self.skip(x) + self.net(x)).squeeze(-1)

    a, b = _prepare(*train), _prepare(*validation)
    x_scale = np.maximum(a[0][a[2]:].std(0), 1e-7)
    y_scale = float(a[1][a[2]:].std())
    if y_scale <= 1e-9 or not np.isfinite(y_scale) or not seeds or epochs <= 0:
        raise ValueError("Insufficient excitation or training budget")

    def tensors(data):
        x, y, count = data
        z = torch.from_numpy(np.clip(x / x_scale,-4.,4.).astype(np.float32))
        target = torch.from_numpy((y / y_scale).astype(np.float32))
        return z[:count], z[count:], target[count:]

    ca, xa, ya = tensors(a)
    cb, xb, yb = tensors(b)
    members = []
    for seed in seeds:
        torch.manual_seed(seed)
        net = ActuatorNet()
        opt = torch.optim.AdamW(net.parameters(), lr=.003, weight_decay=.002)
        # Rotate which 2 ms sample starts the thinning. All windows are causal.
        curve, best = [], None
        for epoch in range(1, epochs+1):
            pool = torch.arange((epoch-1)%STRIDE, len(xa), STRIDE)
            for ids in pool[torch.randperm(len(pool))].split(BATCH):
                opt.zero_grad(set_to_none=True)
                loss = (net(xa[ids]) - net(ca).mean() - ya[ids]).square().mean()
                loss.backward()
                opt.step()
            if epoch % 3 == 0 or epoch in (1,epochs):
                with torch.no_grad():
                    err = net(xb) - net(cb).mean() - yb
                    val = float(err.square().mean().sqrt()) * y_scale
                if not np.isfinite(val):
                    raise ValueError("Training diverged")
                curve.append([epoch,val])
                if best is None or val < best["b_rmse"]:
                    best = dict(epoch=epoch,b_rmse=val,weights={k:w.tolist() for k,w in net.state_dict().items()})
        # Independent inference path checks the selected, serialized weights.
        z_np = np.clip(b[0]/x_scale,-4.,4.)
        pred = correction(z_np, best["weights"]) * y_scale
        pred = pred[b[2]:] - pred[:b[2]].mean()
        score = float(np.mean((pred - b[1][b[2]:])**2)**.5)
        if abs(score-best["b_rmse"]) > 1e-7:
            raise ValueError("Exported network disagrees with PyTorch")
        members.append(dict(seed=seed,curve=curve,**best))
    return dict(members=members, x_scale=x_scale.tolist(), y_scale=y_scale, lags_ms=LAGS_MS[1:].tolist(),
                a_samples=len(xa), b_samples=len(xb), architecture="linear+tanh32-tanh16-v1",
                epochs=epochs, batch=BATCH, stride=STRIDE)
