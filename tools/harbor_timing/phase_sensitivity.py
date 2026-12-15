"""Exploratory one-sample sensitivity, held to identical matched offsets."""

import csv
import gzip

import numpy as np

from tools.bridge_review import digest, require
from tools.harbor_handoff.protocol import raw
from tools.harbor_timing import phase, plan, review


def report():
    receipt = raw(phase.OUT / "receipt.json")
    for k, h in receipt["tables"].items():
        require(digest(phase.OUT / k) == h, "Input table changed")
    with (phase.OUT / "signed.csv").open(encoding="utf8") as f:
        rows = list(csv.DictReader(f))
    results = []
    for b, g in plan.locked()["groups"].items():
        trace = plan.OUT / (b + ".csv.gz")
        require(digest(trace) == raw(plan.OUT / (b + ".json"))["trace"], "Trace drift")
        with gzip.open(trace, "rt", encoding="utf8") as f:
            w = review.validate(
                [r for r in csv.DictReader(f) if r["arm"] == "hwatch"],
                g,
                g["events"]["hwatch"],
            )
        ref = g["events"]["hwatch"]
        for arm in plan.ARMS[1:]:
            stop = min(
                t
                for t in (g["events"][arm]["wall_ms"], ref["wall_ms"])
                if t is not None
            )
            trials = {}
            for r in rows:
                if (
                    (r["width"], r["arm"], r["metric"]) != (b, arm, "L_x")
                    or not r["watch_phase_ms"]
                    or r["window"] == "at_admit"
                ):
                    continue
                dt = int(r["offset_ms"])
                side = r["window"]
                t = float(r["watch_phase_ms"])
                times = [t - 2, t, t + 2]
                samples = [phase.sample(w, u, stop) for u in times]
                if any(s is None or s[0] != r["support"] for s in samples):
                    continue
                if (side == "before" and max(times) >= ref["post_for_admit2_ms"]) or (
                    side == "after" and min(times) <= ref["admit2_ms"]
                ):
                    continue
                matched = [
                    x
                    for x in rows
                    if all(
                        x[k] == r[k] for k in ("width", "arm", "offset_ms", "window")
                    )
                ]
                require(
                    [x["metric"] for x in matched] == list(review.SIGNALS),
                    "Signal order",
                )
                residual = np.array([float(x["residual"]) for x in matched])
                trials.setdefault(dt, {})[side] = np.stack(
                    [residual + samples[1][1] - s[1] for s in samples]
                )
            if not trials:
                continue
            kept = [v for v in trials.values() if len(v) == 2]
            require(kept, "No common sensitivity offsets")
            pre, post = [
                np.sqrt(np.mean(np.stack([v[k] for v in kept]) ** 2, axis=0))
                for k in ("before", "after")
            ]
            for j, k in enumerate(review.SIGNALS):
                change = post[:, j] - pre[:, j]
                results.append(
                    dict(
                        width=b,
                        arm=arm,
                        metric=k,
                        n_pairs=len(kept),
                        minus2=float(change[0]),
                        aligned=float(change[1]),
                        plus2=float(change[2]),
                        sign_flip=bool(change.min() < 0 < change.max()),
                    )
                )
    return results


if __name__ == "__main__":
    plan.save_table(phase.OUT / "sensitivity.csv", report())
