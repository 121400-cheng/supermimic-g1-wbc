"""Fit a causal second-stage scorer on frozen Pivot SIL trajectories."""

from __future__ import annotations

import argparse
from hashlib import sha256
import io
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np

ROOT = Path("runs/g1_pivot/eval")
RT = Path("tools/cadence_rt")
REPORT = Path("review/g1-cadence/fit.json")
SOURCE = "cc3188088750ec2c2d867e5f1610723c086effe01b4b1a79f8a1d0c5b774e440"
ARMS = ("relay", "impedance", "preview", "pivot", "coarse")
SPLITS = dict(
    train=(
        "gap199_offset41",
        "gap238_offset122",
        "gap257_offset-53",
        "gap278_offset94",
        "gap203_offset-36",
        "flat_pivot",
    ),
    calibrate=("gap224_offset116", "gap239_offset-94"),
    holdout=("gap255_offset67", "gap276_offset-128", "h6_x104_w32"),
)


def need(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def checked(path, expected):
    raw = path.read_bytes()
    need(sha256(raw).hexdigest() == expected, "Changed input " + str(path))
    return raw


def columns(raw, names):
    stream = io.BytesIO(raw)
    names_csv = stream.readline().decode("ascii").strip().split(",")
    return np.loadtxt(
        stream, delimiter=",", usecols=[names_csv.index(k) for k in names], ndmin=2
    )


def candidate(raw):
    return (raw >= np.float32(0.8)) & (raw - raw[:, ::-1] > np.float32(0.2))


def features(raw):
    """Features shared across feet, current sample plus at most 100 ms of history."""
    need(
        raw.ndim == 2 and raw.shape[1] == 2 and np.all((raw >= 0) & (raw <= 1)),
        "Invalid observer packets",
    )
    n = len(raw)
    p = raw.astype(float)
    q = p.clip(1.0e-5, 1.0 - 1.0e-5)
    padded = np.pad(p, ((50, 0), (0, 0)))
    terms = [np.ones_like(p), p, np.log(q / (1 - q)), p[:, ::-1], padded[49 : 49 + n]]
    start = 1
    for end in (3, 10, 24, 50):
        history = np.stack([padded[50 - k : 50 - k + n] for k in range(start, end + 1)])
        peak = history.max(axis=0)
        terms.extend([history.mean(axis=0), peak, peak[:, ::-1]])
        start = end + 1
    return np.stack(terms, axis=-1)


def align(touches):
    """One event per foot over samples separated by at most 40 ms. Include terminal contact."""
    n = len(touches)
    ids = np.zeros((n + 1, 2), dtype=int)
    durations = [0]
    for foot in range(2):
        times = np.flatnonzero(touches[:, foot]) + 1
        if not len(times):
            continue
        for cluster in np.split(times, np.flatnonzero(np.diff(times) > 20) + 1):
            ids[cluster, foot] = len(durations)
            durations.append(int(cluster[-1] - cluster[0] + 1) * 2)
    return ids[:-1], np.array(durations)


def load():
    doc = json.loads(checked(ROOT / "summary.json", SOURCE))
    splits = {course: part for part, courses in SPLITS.items() for course in courses}
    need(
        len(splits) == sum(map(len, SPLITS.values())) and doc["complete"],
        "Split mismatch",
    )
    samples = []
    for row in doc["episodes"]:
        if row["actor"][:-3] not in ARMS:
            continue
        diag = columns(
            checked(ROOT / row["diag"], row["diag_sha256"]),
            ["tick", "score_l", "score_r"],
        )
        plant = columns(
            checked(ROOT / row["csv"], row["csv_sha256"]),
            ["t", "left_wall", "right_wall"],
        )
        n = row["ticks"]
        need(
            np.array_equal(diag[:, 0], np.arange(n))
            and len(plant) == n
            and np.allclose(
                plant[:, 0], (np.arange(n) + 1) * 0.002, atol=1.0e-8, rtol=0
            )
            and not diag[0, 1:].any()
            and np.isin(plant[:, 1:], [0, 1]).all(),
            "Invalid tick alignment",
        )
        raw = diag[:, 1:].astype(np.float32)
        event, durations = align(plant[:, 1:])
        idx = candidate(raw)
        meta = {
            k: row[k]
            for k in (
                "actor",
                "case",
                "course",
                "ticks",
                "passed",
                "fall",
                "csv_sha256",
                "diag_sha256",
            )
        }
        samples.append(
            dict(
                raw=raw,
                event=event,
                durations=durations,
                idx=idx,
                x=features(raw)[idx],
                y=(event[idx] > 0).astype(float),
                meta=meta,
                split=splits[row["course"]],
            )
        )
    need(
        len(samples) == 250 and {s["meta"]["course"] for s in samples} == set(splits),
        "Incomplete source",
    )
    return samples


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def logistic(x, y, weight):
    """Convex ridge logistic regression. The intercept is unpenalized."""
    penalty = np.diag([0.0] + [6.0] * (x.shape[1] - 1))
    beta = np.zeros(x.shape[1])
    for _ in range(50):
        p = sigmoid(x @ beta)
        gradient = x.T @ (weight * (p - y)) + penalty @ beta
        curvature = (x.T * (weight * p * (1 - p))) @ x + penalty
        delta = np.linalg.solve(curvature, gradient)
        beta -= delta
        if np.max(np.abs(delta)) < 1.0e-10:
            return beta
    raise ValueError("Fit did not converge")


def train(samples):
    fit = [s for s in samples if s["split"] == "train"]
    x = np.concatenate([s["x"] for s in fit])
    y = np.concatenate([s["y"] for s in fit])
    failed = np.concatenate(
        [np.full(len(s["y"]), not s["meta"]["passed"]) for s in fit]
    )
    need(y.min() == 0 and y.max() == 1, "Both classes required")
    # Each raw candidate is already a difficult example. Repeat one mining pass
    # to emphasize high-confidence false candidates, especially on failed walks.
    baseline = logistic(x, y, np.ones(len(y)))
    hard = (y == 0) & (sigmoid(x @ baseline) >= 0.5)
    beta = logistic(x, y, 1.0 + hard * np.where(failed, 1.0, 0.5))
    return beta.round(9), dict(
        training_candidates=len(y),
        training_positive=int(y.sum()),
        hard_negatives=int(hard.sum()),
        hard_on_failures=int((hard & failed).sum()),
    )


def metrics(samples, threshold):
    """Measure the classifier alone; no terrain, refractory period or authorization."""
    alarms = tp = events = found = short = short_hit = 0
    for s in samples:
        ids = s["event"][s["idx"]][s["prediction"] >= np.float32(threshold)]
        alarms += len(ids)
        tp += int(np.count_nonzero(ids))
        matched = np.unique(ids[ids > 0])
        duration = s["durations"]
        events += len(duration) - 1
        found += len(matched)
        short += int(np.count_nonzero(duration[1:] <= 10))
        short_hit += int(np.count_nonzero(duration[matched] <= 10))
    return dict(
        episodes=len(samples),
        candidates=alarms,
        true=tp,
        false=alarms - tp,
        precision=tp / alarms if alarms else None,
        events=events,
        detected=found,
        recall=found / events if events else None,
        short_events=short,
        short_detected=short_hit,
    )


def select(samples):
    cal = [s for s in samples if s["split"] == "calibrate"]
    curve = [dict(threshold=t / 100, **metrics(cal, t / 100)) for t in range(0, 100, 5)]
    base = curve[0]
    need(base["detected"] > 0, "No calibration events")
    feasible = [
        r
        for r in curve
        if r["detected"] >= 0.90 * base["detected"]
        and r["short_detected"] >= 0.80 * base["short_detected"]
    ]
    return min(
        feasible, key=lambda r: (r["false"], -r["detected"], -r["true"], r["threshold"])
    )["threshold"], curve


def header(beta, threshold):
    coeffs = ",\n    ".join(f"{x:.9f}" for x in beta)
    return f"""#pragma once
// Frozen from tools/cadence_fit.py on Pivot SIL. Shared by both feet.
namespace cadence {{
inline constexpr float threshold = {threshold:.2f}f;
namespace calibration {{
inline constexpr double weights[17] = {{
    {coeffs}
}};
}}  // namespace calibration
}}  // namespace cadence
""".encode("ascii")


def fit():
    samples = load()
    beta, mining = train(samples)
    for s in samples:
        s["prediction"] = sigmoid(s["x"] @ beta).astype(np.float32)
    t, curve = select(samples)
    return samples, beta, mining, t, curve


PROBE = r"""
#include <array>
#include <cstdint>
#include <cstdio>
#include <limits>
#include "calibrated.hpp"
int main() {
    cadence::Calibrated m;
    const auto fault = m.step({std::numeric_limits<float>::quiet_NaN(),1.f});
    if(fault[0] || fault[1]) return 4;
    std::uint32_t n = 0;
    while (std::fread(&n, sizeof(n), 1, stdin) == 1) {
        m.reset();
        for (std::uint32_t k=0; k<n; ++k) {
            std::array<float,2> raw{};
            if(std::fread(raw.data(),sizeof(float),2,stdin)!=2) return 1;
            const auto p = m.step(raw);
            float values[4]{p[0], p[1], float(p[0]>=cadence::threshold), float(p[1]>=cadence::threshold)};
            if(std::fwrite(values,sizeof(float),4,stdout)!=4) return 2;
        }
    }
    return std::ferror(stdin) ? 3 : 0;
}
"""


def native(episodes, wsl=False):
    packets = b"".join(
        len(x).to_bytes(4, "little") + x.astype("<f4").tobytes() for x in episodes
    )
    prefix = ["wsl.exe", "-d", "Ubuntu", "--exec"] if wsl else []
    with tempfile.TemporaryDirectory(dir=RT) as tmp:
        name = Path(tmp).name
        (Path(tmp) / "probe.cpp").write_bytes(PROBE.encode("ascii"))
        subprocess.run(
            prefix
            + [
                "g++",
                "-O3",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-ffp-contract=off",
                "-std=c++20",
                "-I.",
                name + "/probe.cpp",
                "-o",
                name + "/probe",
            ],
            cwd=RT,
            check=True,
            timeout=90,
        )
        raw = subprocess.run(
            prefix + ["./" + name + "/probe"],
            cwd=RT,
            input=packets,
            stdout=subprocess.PIPE,
            check=True,
            timeout=90,
        ).stdout
    y = np.frombuffer(raw, dtype="<f4").reshape(sum(map(len, episodes)), 4)
    return np.split(y, np.cumsum([len(e) for e in episodes])[:-1])


def verify(samples, beta, threshold, wsl):
    packets = [s["raw"] for s in samples]
    actual = native([*packets, packets[0]], wsl)
    need(np.array_equal(actual[0], actual[-1]), "State leaked across episodes")
    peak = 0.0
    ticks = 0
    for s, y in zip(samples, actual[:-1], strict=True):
        x = s["raw"]
        reference = sigmoid(features(x) @ beta).astype(np.float32)
        need(
            np.array_equal(reference[s["idx"]], s["prediction"]), "Candidate alignment"
        )
        error = float(np.abs(y[:, :2] - reference).max())
        need(
            error <= 1.0e-6
            and np.array_equal(y[:, 2:], reference >= np.float32(threshold)),
            "C++ output mismatch",
        )
        peak = max(peak, error)
        ticks += len(x)
    return dict(
        ticks=ticks,
        foot_frames=ticks * 2,
        max_error=peak,
        threshold_exact=True,
        reset_exact=True,
    )


def compare(samples, threshold):
    return dict(raw=metrics(samples, 0), calibrated=metrics(samples, threshold))


def run(out=REPORT, wsl=False):
    samples, beta, mining, threshold, curve = fit()
    weights = RT / "calibrated_weights.hpp"
    payload = header(beta, threshold)
    if weights.exists():
        need(
            weights.read_bytes() == payload, "Trained weights differ from frozen export"
        )
    else:
        weights.write_bytes(payload)
    parity = verify(samples, beta, threshold, wsl)
    totals = {
        k: compare([s for s in samples if s["split"] == k], threshold) for k in SPLITS
    }
    courses = {
        c: compare([s for s in samples if s["meta"]["course"] == c], threshold)
        for group in SPLITS.values()
        for c in group
    }
    report = dict(
        summary_sha256=SOURCE,
        source_sha256=digest(Path(__file__)),
        header_sha256=digest(RT / "calibrated.hpp"),
        weights_sha256=digest(weights),
        observer_sha256=digest(Path("tools/pivot_rt/fast.hpp")),
        splits=SPLITS,
        arms=ARMS,
        threshold=threshold,
        training=mining,
        calibration_curve=curve,
        totals=totals,
        courses=courses,
        cpp=parity,
        episodes=[
            dict(**s["meta"], split=s["split"], **compare([s], threshold))
            for s in samples
        ],
        scope="Retrospective Pivot SIL. All profiles and seeds share the same course split. "
        "Only raw Fast wall scores from the present and preceding 50 ticks enter the classifier. "
        "All 5 synchronous arms are scored; coincident portions of trajectories are correlated. "
        "There are no hardware measurements or Cadence rollouts in this fit.",
        training_rule="One ridge logistic model shared by left and right. Penalty 6 except intercept. "
        "Use all candidates with raw >= 0.8 and a lead > 0.2 over the opposite foot. "
        "A negative with first-fit score >= 0.5 gets weight 2 on failed or 1.5 on successful episodes "
        "in the single mining pass. Other examples have weight 1. Failure flags are train-only weights. "
        "Round coefficients to nine decimals for export. Model scores are not physical probabilities.",
        selection="Thresholds 0 to 0.95 in 0.05 increments on calibration routes. Retain >=90% of raw event "
        "hits and >=80% of short event hits. Minimize false frames, then prefer more detected events, "
        "more true frames and the lower threshold.",
        scoring="Tick k uses same-foot contact from the end of integration k-1. No startup label. "
        "Merge same-foot contacts separated by <=40 ms. Short means <=10 ms inclusive span. "
        "Terminal contact is counted even if no further scores can cover it. Alarm precision is over "
        "candidate foot frames, recall over all physical events. Terrain, refractory, authorization and "
        "actuation are excluded. Cadence control results must be assessed separately.",
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes((json.dumps(report, indent=2, allow_nan=False) + "\n").encode())
    print(threshold, mining, parity)
    print(totals)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=REPORT)
    p.add_argument(
        "--wsl",
        action="store_true",
        help="Compile native verification probe from Windows via Ubuntu",
    )
    opts = p.parse_args()
    run(opts.out, opts.wsl)
