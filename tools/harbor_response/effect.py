"""Single-step actuator effect before motion diverges, conditional on two received targets."""

import numpy as np

from tools.bridge_review import require
from tools.harbor_response import drive
from tools.harbor_timing.plan import save_table
from tools.harbor_handoff.protocol import save_once


def predict(
    target_a,
    target_b,
    prior_reference,
    previous_drive,
    position,
    velocity,
    kp,
    kd,
    velocity_target,
    ff,
    limit,
    width,
    alpha,
):
    # Common state and previous reference, two alternative position commands.
    def write(target):
        ref = np.clip(prior_reference, target - width, target + width)
        demand = ff + kp * (ref - position) + kd * (velocity_target - velocity)
        return previous_drive + alpha * (
            np.clip(demand, -limit, limit) - previous_drive
        )

    return write(target_b) - write(target_a)


def score():
    params = drive.fit(drive.load("262-noop")[1])
    rows = []
    for pair in ("262-fast", "262-half", "267-half"):
        meta, a, b = drive.load(pair)
        # Walk only until the first different input state. Never use its future to select commands.
        for i in range(1, 80):
            if not all(
                np.array_equal(a[k][i], b[k][i]) for k in ("q", "v", "previous")
            ):
                break
            require(
                all(
                    np.array_equal(a[k][i], b[k][i])
                    for k in ("kp", "kd", "velocity_target", "ff", "limit")
                )
                and np.array_equal(a["reference"][i - 1], b["reference"][i - 1]),
                "Non-position intervention",
            )
            ids = np.flatnonzero(a["target"][i] != b["target"][i])
            if not len(ids):
                continue
            inputs = [a["target"][i], b["target"][i], a["reference"][i - 1]]
            inputs.extend(
                a[k][i]
                for k in (
                    "previous",
                    "position",
                    "velocity",
                    "kp",
                    "kd",
                    "velocity_target",
                    "ff",
                    "limit",
                )
            )
            estimate = predict(*inputs, params["width_rad"], params["alpha"])
            naive = predict(*inputs, 0.0, params["alpha"])
            truth = b["write"][i] - a["write"][i]
            for j in ids:
                rows.append(
                    dict(
                        pair=pair,
                        tick=i + 920,
                        joint=meta["joint_names"][j],
                        full_nm=round(float(estimate[j]), 12),
                        no_play_nm=round(float(naive[j]), 12),
                        actual_nm=round(float(truth[j]), 12),
                    )
                )
    summary = {}
    for pair in sorted({r["pair"] for r in rows}):
        z = [r for r in rows if r["pair"] == pair]
        report = {"observations": len(z)}
        for field in ("full_nm", "no_play_nm"):
            errs = [abs(r[field] - r["actual_nm"]) for r in z]
            report[field] = dict(
                peak_error_nm=round(max(errs), 12),
                wrong_effect=sum(
                    (abs(r[field]) > 1e-9) != (abs(r["actual_nm"]) > 1e-9) for r in z
                ),
            )
        summary[pair] = report
    return rows, summary


if __name__ == "__main__":
    rows, summary = score()
    save_table(drive.OUT / "effect.csv", rows)
    save_once(drive.OUT / "effect.json", summary)
    print(summary)
