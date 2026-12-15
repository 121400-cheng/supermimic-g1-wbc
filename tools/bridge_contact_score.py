"""Paired tick, event and force comparisons on the same complete windows."""

import numpy as np
from tools import pulse_contact as pc
from tools.bridge_contact_data import N
from tools.pulse_contact_data import check


def ratio(a, b):
    return float(a / b) if b else None


def counts(tp, fp, fn):
    return dict(
        hits=int(tp),
        false_alerts=int(fp),
        misses=int(fn),
        precision=ratio(tp, tp + fp),
        recall=ratio(tp, tp + fn),
        f1=ratio(2 * tp, 2 * tp + fp + fn),
    )


def ticks(y, p, threshold):
    check(
        y.shape == p.shape
        and np.all((y == 0) | (y == 1))
        and np.isfinite(p).all()
        and np.all((p >= 0) & (p <= 1 + 1e-10))
        and 0 < threshold <= 1,
        "Invalid double support",
    )
    truth = y.astype(bool)
    issued = p >= threshold
    return counts(
        (issued & truth).sum(), (issued & ~truth).sum(), (~issued & truth).sum()
    )


def spans(row, gap):
    ix = np.flatnonzero(row)
    if not len(ix):
        return []
    return [
        (int(g[0]), int(g[-1]))
        for g in np.split(ix, np.where(np.diff(ix) > gap + 1)[0] + 1)
    ]


def events(y, alert, lead, gap):
    """Pair each detected span once, only with a genuinely shared positive tick."""
    check(
        y.ndim == 2 and y.shape == alert.shape and lead >= 0 and gap >= 0, "Event shape"
    )
    actual = predicted = 0
    onset, notice = [], []
    for truth, guess in zip(y, alert, strict=True):
        a, b = spans(truth, gap), spans(guess, gap)
        actual += len(a)
        predicted += len(b)
        i = j = 0
        while i < len(a) and j < len(b):
            s, e = a[i]
            u, v = b[j]
            overlap = slice(max(u, s), min(e, v) + 1)
            if (truth[overlap] & guess[overlap]).any():
                issue = max(0, u + 1 - lead) if lead else 0
                onset.append(2 * (u - s))
                notice.append(2 * (s + 1 - issue))
                i += 1
                j += 1
            elif e < v:
                i += 1
            else:
                j += 1
    return dict(
        **counts(len(onset), predicted - len(onset), actual - len(onset)),
        onset_mae_ms=pc.summarize(np.abs(onset)),
        onset_bias_ms=pc.summarize(onset),
        onset_p90_abs_ms=float(np.percentile(np.abs(onset), 90)) if onset else None,
        median_notice_ms=float(np.median(notice)) if notice else None,
        alerted_before_onset=sum(t > 0 for t in notice),
        advance_recall=ratio(sum(t > 0 for t in notice), actual),
    )


def scores(y, prediction, threshold, lead):
    mode, force = prediction
    truth = y["mode"]
    check(
        mode.shape == truth.shape
        and mode.shape[1:] == (N, 4)
        and np.all(mode >= 0)
        and np.isfinite(mode).all()
        and np.allclose(mode.sum(2), 1, rtol=0, atol=1e-8)
        and force.shape == y["force"].shape
        and np.isfinite(force).all()
        and np.all(force >= 0),
        "Invalid output",
    )
    yds = truth[..., 3].astype(bool)
    p = mode[..., 3]
    pred = p >= threshold
    return dict(
        plans=len(p),
        positive_ticks=int(yds.sum()),
        ticks=ticks(yds, p, threshold),
        events=events(yds, pred, lead, 2),
        strict_events=events(yds, pred, lead, 0),
        double_brier=float(np.mean((yds - p) ** 2)),
        mode_brier=float(np.mean(np.sum((mode - truth) ** 2, axis=-1))),
        foot_impulse_mae_Ns=float(
            np.abs(pc.fraction(y) - 0.020 * force.sum(axis=1)).mean()
        ),
        force_mae_N=float(np.abs(y["force"] - force).mean()),
        other_duty_mae=float(np.abs(pc.duty(y) - pc.duty(dict(mode=mode))).mean()),
    )


def choose_threshold(y, p, routes, warning=False):
    """Strict F1 with 1% false-positive budget or advisory F2 with 2% on Pact."""
    grid = []
    for threshold in (
        0.2,
        0.25,
        0.3,
        0.35,
        0.4,
        0.45,
        0.5,
        0.55,
        0.6,
        0.65,
        0.7,
        0.8,
        0.9,
        0.99,
    ):
        f, rates = [], []
        for route in np.unique(routes):
            ix = routes == route
            c = ticks(y[ix], p[ix], threshold)
            f.append(
                (
                    ratio(
                        5 * c["hits"],
                        5 * c["hits"] + 4 * c["misses"] + c["false_alerts"],
                    )
                    if warning
                    else c["f1"]
                )
                or 0.0
            )
            rates.append(c["false_alerts"] / int((y[ix] == 0).sum()))
        grid.append(
            dict(
                threshold=threshold,
                macro_score=float(np.mean(f)),
                macro_fpr=float(np.mean(rates)),
            )
        )
    feasible = [r for r in grid if r["macro_fpr"] <= (0.02 if warning else 0.01)]
    check(bool(feasible), "No threshold meets development budget")
    best = max(feasible, key=lambda r: (r["macro_score"], r["threshold"]))
    return dict(selected=best["threshold"], grid=grid)
