"""Bounded coordinate search on previously published Span cases only."""

from __future__ import annotations
import numpy as np
from tools import tide_drive as sim

START = [35.0, 24.0, 1.0, 1.0, 0.4, 0.55, 1.0, 1.05, 1.12, 0.6, 1.0]
GRID = [
    [6.0, 20.0, 35.0, 50.0, 65.0],
    [0.0, 10.0, 24.0, 36.0, 52.0],
    [0.5, 1.0, 1.5, 2.0, 2.5],
    [0.0, 0.5, 1.0, 1.5, 2.0],
    [0.1, 0.25, 0.4, 0.55, 0.65],
    [0.1, 0.25, 0.4, 0.55, 0.65],
    [0.1, 0.4, 0.7, 1.0],
    [0.92, 1.0, 1.05, 1.12, 1.20],
    [0.96, 1.0, 1.06, 1.12, 1.2, 1.3],
    [0.0, 0.5, 1.0, 1.5, 2.0],
    [0.5, 1.0, 1.5, 2.0],
]


def search():
    doc = sim.previous()
    jobs = list(sim.historical(doc))
    packed = sim.pack(doc["geometry"], jobs)
    offsets = np.cumsum([0] + [len(r[3]) for r in jobs])
    positions = np.vstack([r[3][:, :, 0] for r in jobs])
    end = offsets[1:] - 101
    start = end - 62
    small = np.array([r[0]["shape"] == "small" for r in jobs])

    def scores(samples):
        delta = 1000 * (samples[:, :9:3] - positions)
        prefix = np.r_[0.0, np.cumsum((delta**2).mean(axis=1))]

        def rms(a, b):
            return np.sqrt((prefix[b] - prefix[a]) / (b - a))

        active = rms(offsets[:-1], end)
        after = rms(end, offsets[1:])
        returning = rms(start, end)
        peak = np.maximum.reduceat(np.abs(delta).max(axis=1), offsets[:-1])
        weights = 1.0 + small * 3.0
        tau = samples[:, 1:9:3]
        work = np.r_[0.0, np.cumsum(np.mean(tau**2, axis=1))]
        effort = np.sqrt((work[end] - work[offsets[:-1]]) / (end - offsets[:-1]))
        high = np.add.reduceat(
            (np.abs(tau) >= 0.95 * np.array([4.0, 4.0, 3.0])).sum(1), offsets[:-1]
        )
        lag = np.array(
            [
                abs(2 * np.argmax(samples[a:b, 3]) - r[0]["rise_ms"] - 12)
                for a, b, r in zip(offsets[:-1], offsets[1:], jobs, strict=True)
            ]
        )
        loss = (
            active
            + 1.8 * after
            + 0.5 * returning
            + 0.14 * peak
            + 0.7 * effort
            + 0.018 * high
            + 0.05 * lag
        ) * weights
        return np.array(
            [
                loss.mean(),
                active.mean(),
                after.mean(),
                returning.mean(),
                peak.mean(),
                active[small].mean(),
                after[small].mean(),
                returning[small].mean(),
                lag.mean(),
                lag[small].mean(),
            ]
        )

    with sim.engine(tune=True) as dll:

        def evaluate(x):
            dll.set_gains(np.asarray(x, float))
            return scores(sim.simulate(dll, "tide", packed))

        for arm in ("arc", "span"):
            print(arm, scores(sim.simulate(dll, arm, packed)).round(4), flush=True)
        x = list(START)
        best = evaluate(x)
        print("start", best.round(4), flush=True)
        for i in [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 0, 1, 2, 3, 7, 8]:
            for choice in GRID[i]:
                if choice == x[i]:
                    continue
                trial = x.copy()
                trial[i] = choice
                value = evaluate(trial)
                if value[0] < best[0]:
                    best = value
                    x = trial
            print(i, x, best.round(4), flush=True)
    return x


if __name__ == "__main__":
    search()
