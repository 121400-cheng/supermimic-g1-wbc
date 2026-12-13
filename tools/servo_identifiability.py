"""A/B-only zero-parameter refits of the frozen closed-loop estimator."""

import argparse
import json
from pathlib import Path

import numpy as np

from tools import servo_physics as servo
from tools.anchor_history import digest
from tools.fetch_anchor_g1 import SINGLE, recordings, verify
from tools.fit_anchor_g1 import JOINTS, read

CASES = {"no_delay": (3,), "no_play": (4,), "neither": (3, 4)}
THRESHOLD = 0.01


def constrained(a, linear, full, fixed):
    """Optimize on A only. Eliminate fixed dimensions entirely from the simplex."""
    from scipy.optimize import minimize

    free = [i for i in range(6) if i not in fixed]
    scale = servo._SCALE[free]
    lower, upper = servo._LOWER[free], servo._UPPER[free]
    lo, hi = lower / scale, upper / scale

    def expand(theta):
        x = np.zeros(6)
        x[free] = np.clip(theta * scale, lower, upper)
        return x

    def objective(theta):
        return servo._score(a, expand(theta))

    # Same three starts as the full model, plus the projection of its fitted optimum.
    seeds = [full, linear, (*linear[:2], 1.0, 4.0, 0.004, 0.009), (4.0, 0.6, 1.0, 16.0, 0.001, 0.012)]
    best = None
    for seed in seeds:
        start = np.clip(np.asarray(seed)[free] / scale, lo, hi)
        delta = np.array([0.3, 0.24, 0.15, 0.3, 0.22, 0.25])[free]
        step = np.where(start + delta <= hi, delta, -delta)
        simplex = np.vstack([start, start + np.diag(step)])
        result = minimize(
            objective,
            start,
            method="Nelder-Mead",
            bounds=list(zip(lo, hi)),
            options=dict(initial_simplex=simplex, maxfev=420, xatol=0.00025, fatol=1.0e-8),
        )
        if best is None or result.fun < best.fun:
            best = result
    return expand(best.x)


def ab_trials(root, j, lock):
    trials, hashes = [], {}
    token = JOINTS[j][6:].replace("_", "-")
    for pose in ("a", "b"):
        prefix = f"g1-leg-single-joint-{token}-multisine-pose-{pose}-"
        matches = [path for path in lock if path.startswith(prefix)]
        if len(matches) != 1:
            raise ValueError(f"Expected exactly one locked {prefix} trial")
        path = root / matches[0]
        item = lock[path.name]
        verify(path, item)
        hashes[path.name] = item["sha256"]
        _, t, data = read(path)
        end = np.searchsorted(t, 62_000_000_000)
        trials.append((t[:end], data[:end, j, 0], data[:end, j, 1]))
    return trials, hashes


def comparison(rmse, reference):
    delta = rmse - reference
    return dict(
        rmse=rmse,
        delta=delta,
        relative=delta / reference,
        within_one_pct=abs(delta / reference) <= THRESHOLD,
    )


def evaluate(trials):
    a, b = [servo._data(*record) for record in trials]
    base = servo.fit(*trials[0], *trials[1])
    linear = servo._coefficients(base["linear"])
    full = servo._coefficients(base["nonlinear"])
    reference = base["validation_rmse"]["nonlinear"]
    outputs = {}
    for key, fixed in CASES.items():
        x = constrained(a, linear, full, fixed)
        outputs[key] = dict(
            coefficients=servo._model(x),
            fit_rmse=servo._score(a, x),
            validation=comparison(servo._score(b, x), reference),
        )
    return dict(
        a_samples=base["a_samples"],
        b_samples=base["b_samples"],
        full=dict(
            coefficients=base["nonlinear"],
            fit_rmse=base["fit_rmse"]["nonlinear"],
            validation_rmse=reference,
        ),
        refits=outputs,
    )


def pool(rows):
    sizes = [r["b_samples"] for r in rows]

    def pooled(errors):
        return float(np.sqrt(np.average(np.square(errors), weights=sizes)))

    reference = pooled([r["full"]["validation_rmse"] for r in rows])
    summary = dict(full_rmse=reference, b_samples=sum(sizes))
    for key in CASES:
        v = [r["refits"][key]["validation"] for r in rows]
        summary[key] = dict(
            **comparison(pooled([x["rmse"] for x in v]), reference),
            joints_within_one_pct=sum(x["within_one_pct"] for x in v),
            max_abs_relative=max(abs(x["relative"]) for x in v),
        )
    return summary


def run(root, output):
    import pyarrow as pa
    import scipy

    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    lock = {Path(item["path"]).name: item for _, item in recordings(single=True)}
    result = dict(
        procedure="First two A bursts only for fitting. B reports zero-restriction sensitivity. No C files opened.",
        units="source angle units; *_rad assumes radians, not a torque measurement",
        relative_threshold=THRESHOLD,
        source_revision=json.loads(SINGLE.read_bytes())["revision"],
        sha256_lf={
            path.name: digest(path)
            for path in (
                SINGLE,
                Path(__file__),
                Path(servo.__file__),
                SINGLE.with_name("anchor_history.py"),
                SINGLE.with_name("fit_anchor_g1.py"),
            )
        },
        versions=dict(scipy=scipy.__version__, numpy=np.__version__, pyarrow=pa.__version__),
        data_sha256={},
        joints={},
    )
    for j, name in enumerate(JOINTS):
        trials, hashes = ab_trials(root, j, lock)
        result["data_sha256"].update(hashes)
        result["joints"][name] = evaluate(trials)
        print(name, flush=True)
    result["pooled"] = pool(list(result["joints"].values()))
    payload = json.dumps(result, indent=2, allow_nan=False) + "\n"
    with output.open("x", encoding="utf-8", newline="\n") as f:
        f.write(payload)
    print(json.dumps(result["pooled"], indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("runs/g1_external/single"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.root, args.output)
