"""Offline paired CPU timings of Step and Fusion on the same archived SIL observations.

Run from the repository root after evaluation with python -m tools.fusion_latency.
The clock surrounds only Python ONNX Runtime session.run, including its dispatch
and output allocation. This does not measure end-to-end control latency.
"""

from __future__ import annotations

import argparse
import csv
import json
import platform
from pathlib import Path
from time import perf_counter_ns

import numpy as np

from fusion_policy import CONTRACT, UNAVAILABLE, filter_history
from tools.step_data import MATRIX, SUMMARY, check, sha

WARMUP = 128
BUDGET_NS = 20_000_000
ARMS = ("step", "fusion")


def inputs(obs, tick):
    """Restart the filter for each recording. The original scans had zero lag at 50 Hz."""
    n = len(obs)
    if (not n or obs.shape != (n, 997) or obs.dtype != np.float32 or not np.isfinite(obs).all()
            or tick.dtype.kind not in "iu" or not np.array_equal(tick, np.arange(1, n + 1) * 10)):
        raise ValueError("Invalid archived observations or policy clock")
    now_us = tick.astype(np.int64) * 2000
    edges = filter_history(obs[:, 934:], obs[:, 930], now_us, now_us)
    if edges.shape != (n, 2) or edges.dtype != np.float32 or not np.isfinite(edges).all():
        raise ValueError("Invalid edge filter output")
    return np.ascontiguousarray(np.column_stack((obs, edges)))


def recordings(index, seed):
    meta = json.loads(index.read_bytes())
    if not (meta["complete"] and meta["summary_sha256"] == SUMMARY and meta["matrix_sha256"] == MATRIX
            and meta["physics_hz"] == 500 and meta["policy_hz"] == 50):
        raise ValueError("Expected the audited Step dataset")
    selected = [r for r in meta["episodes"] if r["actor"] == f"default_{seed}"
                and r["profile"] == "combined" and r["split"] == "regression"]
    if len(selected) != 13 or len({r["case"] for r in selected}) != 13:
        raise ValueError("Missing or duplicate combined regression trajectory")
    frames = []
    for row in selected:
        file = index.parent / row["actor"] / (row["case"] + ".npz")
        check(file, row["sha256"])
        with np.load(file, allow_pickle=False) as d:
            tick = d["tick"]
            paired = inputs(d["obs"], tick)
        if len(paired) != row["frames"]:
            raise ValueError(f"Frame count mismatch in {file}")
        frames.extend((row["case"], int(t), x) for t, x in zip(tick, paired, strict=True))
    return frames


def session(path, width, source_sha256=None):
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = opts.inter_op_num_threads = 1
    opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    model = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
    (x,), (y,) = model.get_inputs(), model.get_outputs()
    if ((x.name, x.shape, x.type) != ("obs", [1, width], "tensor(float)")
            or (y.name, y.shape, y.type) != ("actions", [1, 29], "tensor(float)")):
        raise ValueError(f"Wrong input or action tensor in {path}")
    metadata = model.get_modelmeta().custom_metadata_map
    if width == 999 and (metadata.get("fusion_contract") != CONTRACT or not source_sha256
                         or metadata.get("fusion_source_sha256") != source_sha256):
        raise ValueError(f"Wrong fusion contract or source model in {path}")
    keys = ("joint_names", "action_scale", "default_joint_pos", "joint_stiffness", "joint_damping")
    return model, tuple(metadata[key] for key in keys)


def timed(model, feed, clock):
    start = clock()
    outputs = model.run(None, feed)
    elapsed = clock() - start
    (action,) = outputs
    if elapsed < 0 or action.shape != (1, 29) or not np.isfinite(action).all():
        raise ValueError("Invalid timing or policy action")
    return elapsed


def measure(step, fusion, frames, *, clock=perf_counter_ns):
    """Alternate AB/BA and invert the order on the second pass for every individual frame."""
    if not frames:
        raise ValueError("No frames")
    models = (step, fusion)
    rows = []
    for repeat in (-1, 0, 1):
        for i in range(WARMUP if repeat < 0 else len(frames)):
            case, tick, x = frames[i % len(frames)]
            feeds = ({"obs": x[None, :997]}, {"obs": x[None, :]})
            first = (repeat + i) % 2
            times = [0, 0]
            for arm in (first, 1 - first):
                times[arm] = timed(models[arm], feeds[arm], clock)
            if repeat >= 0:
                rows.append(dict(case=case, tick=tick, repeat=repeat, first=ARMS[first],
                                 step_ns=times[0], fusion_ns=times[1]))
    return rows


def summarize(rows):
    """Nearest-rank percentiles, with a strict over-budget comparison."""
    def distribution(ns, budget=True):
        percentiles = np.percentile(ns, [50, 95, 99, 100], method="inverted_cdf")
        stats = dict(zip(("p50_ms", "p95_ms", "p99_ms", "max_ms"), (percentiles / 1e6).tolist()))
        stats.update(n=len(ns), mean_ms=float(ns.mean() / 1e6))
        if budget:
            over = int(np.count_nonzero(ns > BUDGET_NS))
            stats.update(over_20ms=over, over_20ms_fraction=over / len(ns))
        return stats

    step, fusion = np.array([(r["step_ns"], r["fusion_ns"]) for r in rows], dtype=np.int64).T
    if (step < 0).any() or (fusion < 0).any():
        raise ValueError("Negative inference time")
    return dict(step=distribution(step), fusion=distribution(fusion),
                paired_fusion_minus_step=distribution(fusion - step, budget=False))


def run(step, root, out, raw):
    import onnxruntime as ort

    index = step / "data/index.json"
    evaluation = root / "eval/summary.json"
    summary = json.loads(evaluation.read_bytes())
    if not summary["complete"]:
        raise ValueError("Incomplete evaluation")
    models = summary["models"]
    rows, by_seed, hashes = [], {}, {}
    for seed in ("s1", "s2"):
        frames = recordings(index, seed)
        sessions, controls = [], []
        for arm, folder, width in (("step", step, 997), ("fusion", root, 999)):
            name = f"{arm}_{seed}"
            path = folder / "models" / name / "perceptive.onnx"
            hashes[name] = models[name]["sha256"]
            check(path, hashes[name])
            model, control = session(path, width, models[f"step_{seed}"]["sha256"])
            sessions.append(model)
            controls.append(control)
        if controls[0] != controls[1]:
            raise ValueError("Mismatched control metadata")
        measured = measure(*sessions, frames)
        by_seed[seed] = dict(frames=len(frames), frames_with_edges=sum(
            int(x[997] != UNAVAILABLE) for _, _, x in frames), **summarize(measured))
        rows.extend(dict(seed=seed, **r) for r in measured)

    raw.parent.mkdir(exist_ok=True, parents=True)
    with raw.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    report = dict(
        schema=1, protocol=dict(
            scope="Warm Python ORT session.run wall time including dispatch and output allocation. "
                  "Excludes scan filtering, input construction, simulation, transport and actuation. "
                  "Unpaced host replay, no end-to-end or hardware deadline claim.",
            source="Step dataset, default_s1/s2 regression combined, every stored frame from 20 ms, "
                   "fresh 50 Hz scans, filter reset per episode.",
            order="Alternating AB/BA, inverted second pass on each frame", passes=2,
            percentiles="nearest rank", budget_ms=BUDGET_NS // 1_000_000, warmup_per_model=WARMUP,
            clock="perf_counter_ns", provider="CPUExecutionProvider", threads=1, batch=1,
            python=platform.python_version(), platform=platform.platform(), cpu=platform.processor(),
            ort=ort.__version__, numpy=np.__version__, fusion_contract=CONTRACT),
        model_sha256=hashes, index_sha256=sha(index), eval_sha256=sha(evaluation),
        raw_sha256=sha(raw), by_seed=by_seed, pooled=summarize(rows))
    out.parent.mkdir(exist_ok=True, parents=True)
    out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--step", type=Path, default=Path("runs/g1_step"))
    parser.add_argument("--root", type=Path, default=Path("runs/g1_fusion"))
    parser.add_argument("--out", type=Path, default=Path("review/g1-fusion/latency.json"))
    parser.add_argument("--csv", type=Path)
    args = parser.parse_args()
    report = run(args.step, args.root, args.out, args.csv or args.root / "latency.csv")
    print(json.dumps(report["pooled"], indent=2))


if __name__ == "__main__":
    main()
