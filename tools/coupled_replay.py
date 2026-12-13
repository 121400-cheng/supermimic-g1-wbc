"""Recompute frozen C predictions from original timestamps without calling the FIR builder."""

import argparse
import json
from pathlib import Path

import numpy as np

from tools import coupled_fir as cf


def direct(t, u, prefix, taps):
    """Independent implementation. No post-prefix positions or precomputed histories."""
    end = int(np.searchsorted(t, cf.START_NS))
    warm = int(np.searchsorted(t, 200_000_000))
    if prefix.shape != (end, cf.AXES) or not warm < end < len(t):
        raise ValueError("Expected measurements strictly before one second")
    interval = t[warm:end]
    score = t[end:]
    base = np.broadcast_to(prefix[warm:].mean(0), (len(score), cf.AXES))
    result = {k: base.copy() for k in cf.SCORES}
    for lag_idx, lag in enumerate(cf.LAGS_MS * 1_000_000):
        offset = u[np.searchsorted(t, interval - lag, side="right") - 1].mean(0)
        x = u[np.searchsorted(t, score - lag, side="right") - 1] - offset
        late = u[np.searchsorted(t, score - lag - cf.EXTRA_NS, side="right") - 1] - offset
        if lag_idx == 0:
            result["command"] += x
        for key in cf.SCORES[1:]:
            matrix = taps["full" if key == "delayed_frozen" else key][:, :, lag_idx]
            if key.startswith("delayed"):
                result[key] += late @ matrix.T + (x - late) * np.diag(matrix)
            else:
                result[key] += x @ matrix.T
    return result


def delete_one(records):
    """Influence of a complete waveform; correlated ticks do not count as trials."""
    result = {}
    for omit in records:
        totals = np.sum([value for wave, value in records.items() if wave != omit], axis=0)
        result[omit] = float(np.sqrt(totals[1] / totals[0]) - 1.0)
    return result


def run(root, models, evidence, output):
    import pyarrow as pa

    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    paths = cf.locked_paths(root)
    summary = json.loads((evidence / "summary.json").read_bytes())
    design = json.loads((evidence / "design.json").read_bytes())
    frozen = models / "freeze.json"
    if cf.digest(frozen) != summary["freeze_sha256_lf"]:
        raise ValueError("Unexpected frozen model manifest")
    records = {}
    peaks = {}
    for w in cf.WAVES:
        model = models / f"{w}.json"
        trace = models / f"{w}.npz"
        if (
            cf.digest(model) != design["folds"][w]["model_sha256_lf"]
            or cf.sha(trace) != summary["waves"][w]["trace_sha256"]
        ):
            raise ValueError(f"Unexpected model or trace for {w}")
        fit = json.loads(model.read_bytes())
        outer, inner = cf.plan(w)
        expected = {"/".join(k): paths[k][1]["sha256"] for k in outer}
        if (
            fit["sources"] != expected
            or tuple(map(tuple, fit["train"])) != outer
            or len(fit["inner"]) != 8
            or any(
                tuple(map(tuple, row["train"])) != inner[tuple(row["validation"])]
                for row in fit["inner"]
            )
        ):
            raise ValueError("Unexpected split in frozen model")
        taps = {k: np.asarray(v) for k, v in fit["taps"].items()}
        path, item = paths["c", w]
        cf.verify(path, item)
        _, t, data = cf.read(path)
        test = t >= cf.START_NS
        replay = direct(t, data[:, :, 0], data[~test, :, 1], taps)
        target = data[test, :, 1]
        with np.load(trace, allow_pickle=False) as z:
            if not np.array_equal(z["actual"], target) or not np.array_equal(t[test], z["t_ns"]):
                raise ValueError("Reference or timestamp mismatch")
            peak = max(float(np.abs(replay[k] - z[k]).max()) for k in cf.SCORES)
            if not np.isfinite(peak) or peak > 1.0e-10:
                raise ValueError("Causal replay differs from recorded predictions")
        peaks[w] = peak
        records[w] = [float(np.sum(np.square(replay[k] - target))) for k in ("self", "full")]
    report = dict(
        script_sha256_lf=cf.digest(Path(__file__)),
        summary_sha256_lf=cf.digest(evidence / "summary.json"),
        peak_abs=peaks,
        excluded_wave_relative_vs_self=delete_one(records),
        scope="Score sensitivity only, no model refitting or reselection",
    )
    cf.write(output, report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("runs/g1_external/anchor"))
    p.add_argument("--models", type=Path, required=True)
    p.add_argument("--evidence", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    run(args.root, args.models, args.evidence, args.output)
