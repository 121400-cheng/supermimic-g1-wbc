"""Causal, nested-logit forecasts. No path key, measured force, or future output enters a decision."""

from pathlib import Path
import json

import numpy as np

from tools import confluence_contact_data as data
from tools import bridge_contact as bc, bridge_contact_score as bs
from tools import pulse_contact as pc, pulse_contact_data as raw
from tools.pulse_contact_data import check

OUT = Path("review/g1-confluence/contact-model.json")
N = data.data.N
STAGES = ("launch", "mid", "near")
BUDGET = 0.01
RIDGE = 20.0


def features(values, stage):
    """Output shape (...,d). Values are predictions for exactly one target per row."""
    n = STAGES.index(stage) + 2
    v = np.asarray(values, float)[..., :n, :]
    check(
        v.shape[-2:] == (n, 6)
        and np.isfinite(v).all()
        and np.all(v >= 0)
        and np.allclose(v[..., :4].sum(-1), 1, rtol=0, atol=1e-7),
        "Invalid causal prefix",
    )
    p = v[..., 3]
    logit = np.log((p + 0.02) / (1.02 - p))
    force = np.log1p(np.minimum(v[..., 4:] / pc.BW, 3.0) * 4.0)
    # Mode and load heads are separately trained, so load evidence is a useful covariate.
    return np.concatenate(
        [
            np.ones_like(p[..., :1]),
            p,
            logit,
            v[..., 1],
            v[..., 2],
            force[..., 0],
            force[..., 1],
            np.minimum(force[..., 0], force[..., 1]),
        ],
        axis=-1,
    )


def sigmoid(logit):
    return 1 / (1 + np.exp(-np.clip(logit, -50, 50)))


def fit(x, y, routes):
    """Route-balanced, ridge penalized Bernoulli log likelihood on Pact only."""
    _, id_, freq = np.unique(routes, return_inverse=True, return_counts=True)
    m = 1 / freq[id_]
    w = np.repeat(m / m.mean(), N)
    a = x.reshape(len(w), -1)
    b = y.astype(float).reshape(-1)
    reg = RIDGE * np.eye(a.shape[1])
    reg[0, 0] = 0.0
    beta = np.zeros(a.shape[1])
    for i in range(30):
        p = sigmoid(a @ beta)
        grad = a.T @ ((p - b) * w) + reg @ beta
        hess = a.T @ (a * (w * p * (1 - p))[:, None]) + reg
        step = np.linalg.solve(hess, grad)
        beta -= step
        if np.max(np.abs(step)) < 1e-8:
            break
    check(i < 29 and np.isfinite(beta).all(), "Unconverged calibration")
    return beta


def probability(model, values, stage):
    x = features(values, stage)
    b = np.array(model["weights"][stage])
    check(np.isfinite(b).all() and b.shape == (x.shape[-1],), "Invalid weights")
    return sigmoid(x @ b)


def choose(truth, p, routes):
    """Maximize timely recall with route-balanced cost for false forecasts."""
    pos = truth.astype(bool)
    ids = np.unique(routes)
    k = np.arange(1, N + 1) * 2
    best = None
    grid = []
    # A true launch forecast at least 40 ms ahead receives full bonus.
    for a in (0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 1.0):
        early = p[0] >= a
        for b in (0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 1.0):
            if b > a:
                continue
            mid = (p[1] >= b) & ~early
            for c in (0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75):
                if c > b:
                    continue
                all_ = early | mid | (p[2] >= c)
                fpr = []
                score = []
                for route in ids:
                    ix = routes == route
                    y = pos[ix]
                    hit = all_[ix] & y
                    tp = int(hit.sum())
                    fp = int((all_[ix] & ~y).sum())
                    extra = (
                        0.25 * (early[ix] & y & (k >= 40)).sum()
                        + 0.10 * (mid[ix] & y & (k >= 20)).sum()
                    )
                    score.append(2 * (tp + extra) / (y.sum() + tp + fp))
                    fpr.append(fp / (~y).sum())
                s = dict(
                    cut=[a, b, c], score=float(np.mean(score)), fpr=float(np.mean(fpr))
                )
                grid.append(s)
                if s["fpr"] <= BUDGET and (not best or s["score"] > best["score"]):
                    best = s
    check(best is not None, "No admissible operating point")
    return best, grid


def blend(values, stage):
    """Low-variance alternative. Never use a revision newer than the requested stage."""
    v = np.asarray(values, float)
    features(v, stage)
    j = STAGES.index(stage)
    return 0.25 * v[..., 0, 3] + 0.75 * v[..., j + 1, 3]


def calibrate():
    v, y, routes = data.folds()
    coeff = {}
    preds = []
    for key in STAGES:
        x = features(v, key)
        oof = np.empty(y.shape)
        for route in np.unique(routes):
            val = routes == route
            w = fit(x[~val], y[~val], routes[~val])
            oof[val] = sigmoid(x[val] @ w)
        coeff[key] = fit(x, y, routes).tolist()
        preds.append(oof)
    best, grid = choose(y, preds, routes)
    forecast = [blend(v, key) for key in STAGES]
    simple, grid2 = choose(y, forecast, routes)
    model = dict(
        choice="blend" if simple["score"] >= best["score"] else "stack",
        blend=simple,
        blend_grid=grid2,
        blend_warning=bs.choose_threshold(y, forecast[0], routes, True),
        blend_near=bs.choose_threshold(y, forecast[2], routes),
        schema=1,
        shadow_only=True,
        weights=coeff,
        stages=STAGES,
        ridge=RIDGE,
        budget=BUDGET,
        primary=best,
        grid=grid,
        warning=bs.choose_threshold(y, preds[0], routes, True),
        near=bs.choose_threshold(y, preds[2], routes),
        pact=raw.SIGN["pact"],
        bridge=raw.digest(bc.fit.OUT),
        sources=data.sources() | {Path(__file__).name: raw.digest(Path(__file__))},
        calibration={str(r): int((routes == r).sum()) for r in np.unique(routes)},
    )
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_bytes(json.dumps(model, allow_nan=False, separators=(",", ":")).encode())
    print(
        OUT,
        raw.digest(OUT),
        best,
        simple,
        model["warning"]["selected"],
        model["near"]["selected"],
    )


def load():
    model = json.loads(OUT.read_bytes())
    check(
        model["sources"]
        == data.sources() | {Path(__file__).name: raw.digest(Path(__file__))}
        and model["bridge"] == raw.digest(bc.fit.OUT)
        and model["pact"] == raw.SIGN["pact"]
        and model["shadow_only"],
        "Stale calibration",
    )
    return model


def observe(model, prior, weights, x, history, target, stage):
    """One forecast for post-step index target, using controller pre-step diagnostics 0..issue."""
    check(
        stage in STAGES and isinstance(target, int) and 0 <= target < N,
        "Invalid deadline",
    )
    x = np.asarray(x, float)
    z = np.asarray(history, float)
    j = STAGES.index(stage)
    lead = data.LEADS[j] // 2
    issue = max(target + 1 - lead, 0) if lead else 0
    check(
        x.shape == (len(pc.SCALE),)
        and z.shape == (issue + 1, data.data.D)
        and np.isfinite(z).all()
        and np.isfinite(x).all(),
        "Invalid diagnostic prefix",
    )
    p = prior.predict(x[None])
    row = [np.r_[p["mode"][0, target], p["force"][0, target // 10]]]
    for ms in data.LEADS[: j + 1]:
        row.append(bc.bm.predict(weights, x[None], z[None], ms // 2, [target])[0, 0])
    simple = model["choice"] == "blend"
    value = float(blend(row, stage) if simple else probability(model, row, stage))
    return dict(
        issue_ms=issue * 2,
        target_ms=(target + 1) * 2,
        p=value,
        warning=stage == "launch"
        and bool(value >= model["blend_warning" if simple else "warning"]["selected"]),
        accept=bool(value >= model["blend" if simple else "primary"]["cut"][j]),
    )


if __name__ == "__main__":
    calibrate()
