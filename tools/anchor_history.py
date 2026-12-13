"""Offline, joint-local Anchor-Lab command tracking with pose and spectrum holdouts.

Fit on A's first two bursts, select on B's first two bursts, then freeze before
scoring the last two bursts of C. Actual positions enter the predictor only in
the first-second calibration. No controller or hardware parameters are changed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

import numpy as np

from tools.fetch_anchor_g1 import SINGLE, recordings, verify
from tools.fit_anchor_g1 import JOINTS, LAGS_MS, causal_indices, read


ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / "review/g1-next/fit-model.json"
PREVIOUS = ROOT / "review/g1-next/transfer-summary.json"
SPLIT_MS = {"fit": ((1000, 30000), (32200, 62000)),
            "test": ((64200, 94000), (96200, 126000))}
PENALTIES = (1e-4, 1e-3, 1e-2, 0.1, 1.0, 10.0, 100.0)
EXTRA_MS = (0, 2, 4, 8, 16, 32)
HOLD_MS = (4, 10, 20, 40)


def digest(path):
  """Canonical LF for text sources checked out on either Windows or Linux."""
  return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def matches_text_hash(path, expected):
  """The archived transfer report hashes CRLF files. Git may check them out with LF."""
  lf = path.read_bytes().replace(b"\r\n", b"\n")
  return any(hashlib.sha256(data).hexdigest() == expected for data in (lf, lf.replace(b"\n", b"\r\n")))


def window(t, split):
  mask = np.zeros(t.shape, dtype=bool)
  for lo, hi in SPLIT_MS[split]:
    mask |= (lo * 1_000_000 <= t) & (t < hi * 1_000_000)
  return mask


def calibrated_history(t, command, prefix_q, *, hold_ms=0):
  """One prediction per shift. Inputs have no access to actual_q after the prefix."""
  if t.ndim != 1 or t.shape != command.shape or not len(t) or t[0] != 0:
    raise ValueError("Expected an aligned trial starting at zero")
  if prefix_q.shape != (np.searchsorted(t, 1_000_000_000),):
    raise ValueError("Only pass measured angles from the first second")
  if not np.isfinite(command).all() or not np.isfinite(prefix_q).all():
    raise ValueError("Nonfinite trial")
  indices = causal_indices(t)
  aligned = t[indices[:, 0]]
  prefix_rows = indices[:, 0]
  if hold_ms < 0:
    raise ValueError("Expected a nonnegative hold period")
  if hold_ms:
    # Query each lag at its most recent command update. Keep the measured
    # position at the original evaluation time, including during calibration.
    period = hold_ms * 1_000_000
    requested = aligned[:, None] - LAGS_MS * 1_000_000
    indices = np.searchsorted(t, (requested // period) * period, side="right") - 1
  prefix = aligned < 1_000_000_000
  if prefix.sum() < 100 or (~prefix).sum() < 100:
    raise ValueError("Insufficient calibration or evaluation samples")
  history = command[indices]
  # This is exactly the previous shifted prediction with its constant residual
  # removed: the fitted global intercept cancels in the prefix subtraction.
  offset = (prefix_q[prefix_rows[prefix], None] - history[prefix]).mean(axis=0)
  return aligned, history + offset


def lag_column(lag_ms):
  cols = np.flatnonzero(LAGS_MS == lag_ms)
  if len(cols) != 1:
    raise ValueError("Frozen shift is outside the previous lag grid")
  return int(cols[0])


def rmse(error):
  return float(np.sqrt(np.mean(np.square(error))))


def select_model(a, b, shift_ms):
  """Learn the correction on A. Choose shrinkage and a pure-shift control on B."""
  x, y = a
  xv, yv = b
  anchor = lag_column(shift_ms)
  dx = x - x[:, anchor, None]
  residual = y - x[:, anchor]
  gram = dx.T @ dx
  rhs = dx.T @ residual
  scale = np.trace(gram) / (len(LAGS_MS) - 1)
  if not scale > 1e-12:
    raise ValueError("Unexcited calibration joint")
  candidates = []
  for penalty in PENALTIES:
    weights = np.linalg.solve(gram + np.eye(len(LAGS_MS)) * (penalty * scale), rhs)
    weights[anchor] += 1.0 - weights.sum()
    candidates.append((rmse(xv @ weights - yv), penalty, weights))
  score, penalty, weights = min(candidates, key=lambda row: row[0])
  shift_scores = np.sqrt(np.mean((xv - yv[:, None]) ** 2, axis=0))
  tuned = int(shift_scores.argmin())
  return {
    "shift_ms": int(shift_ms), "tuned_shift_ms": int(LAGS_MS[tuned]), "penalty": penalty,
    "taps": weights.tolist(), "a_samples": len(x), "b_samples": len(xv),
    "validation_rmse": {"previous": float(shift_scores[anchor]), "tuned_shift": float(shift_scores[tuned]),
                        "history": score},
    "validation_curve": [r[0] for r in candidates],
  }


def residuals(x, y, model):
  return {
    "previous": x[:, lag_column(model["shift_ms"])] - y,
    "tuned_shift": x[:, lag_column(model["tuned_shift_ms"])] - y,
    "history": x @ np.asarray(model["taps"]) - y,
  }


def delay_indices(t, scored, extra_ms):
  """Hold back the entire calibrated feature vector. Do not recalibrate at each delay."""
  if extra_ms < 0 or np.any(np.diff(t) <= 0):
    raise ValueError("Expected a causal delay and monotone trial clock")
  idx = np.searchsorted(t, t[scored] - extra_ms * 1_000_000, side="right") - 1
  if not len(idx) or idx.min() < 0:
    raise ValueError("No complete delayed history")
  return idx


def frequency_peaks(t, command, start_s):
  """Descriptive check only. The model itself uses original timestamps."""
  grid = start_s * 1_000_000_000 + np.arange(15_000) * 2_000_000
  u = command[np.searchsorted(t, grid, side="right") - 1]
  spectrum = np.abs(np.fft.rfft(u - u.mean()))
  return sorted((np.argsort(spectrum)[-5:] / 30).round(3).tolist())


def trial(path, j, *, rate_stress=False):
  info, t, data = read(path)
  q, command = data[:, j, 1], data[:, j, 0]
  prefix = q[t < 1_000_000_000]
  clock, hist = calibrated_history(t, command, prefix)
  if clock[-1] < 126_000_000_000:
    raise ValueError(f"Incomplete trial: {path}")
  info["peaks_hz"] = [frequency_peaks(t, command, start) for start in (0, 32, 64, 96)]
  info.pop("split")  # fit_anchor_g1's split describes the multijoint experiment.
  rate_inputs = {}
  if rate_stress:
    for hold_ms in HOLD_MS:
      _, held = calibrated_history(t, command, prefix, hold_ms=hold_ms)
      rate_inputs[hold_ms] = held[window(clock, "test")]
  return info, clock, hist, q[-len(clock):], rate_inputs


def summarize(errors):
  merged = {k: np.concatenate([row[k] for row in errors]) for k in errors[0]}
  return {
    "samples": len(merged["history"]),
    "rmse": {k: rmse(v) for k, v in merged.items()},
    "p95_absolute": {k: float(np.quantile(np.abs(v), 0.95)) for k, v in merged.items()},
    "wins_over_previous": sum(rmse(e["history"]) < rmse(e["previous"]) for e in errors),
    "wins_over_tuned_shift": sum(rmse(e["history"]) < rmse(e["tuned_shift"]) for e in errors),
  }


def save(path, obj):
  with path.open("x", encoding="utf-8", newline="\n") as fp:
    json.dump(obj, fp, indent=2, allow_nan=False)
    fp.write("\n")


def run(root: Path, output: Path):
  import pyarrow as pa

  pa.set_cpu_count(1)
  pa.set_io_thread_count(1)
  prior = json.loads(PREVIOUS.read_bytes())
  original = json.loads(REFERENCE.read_bytes())
  if (not matches_text_hash(REFERENCE, prior["model_sha256"]) or
      not matches_text_hash(SINGLE, prior["source_lock_sha256"])
      or original["lags_ms"] != LAGS_MS.tolist() or original["revision"] != json.loads(SINGLE.read_bytes())["revision"]):
    raise ValueError("Previous baseline or data lock mismatch")
  paths = {}
  for _, item in recordings(single=True):
    path = root / Path(item["path"]).name
    verify(path, item)
    match = re.fullmatch(r"g1-leg-single-joint-([a-z-]+)-multisine-pose-([abc])-.*", path.stem)
    if not match:
      raise ValueError(path)
    key = ("right_" + match[1].replace("-", "_"), match[2])
    if key in paths:
      raise ValueError("Repeated joint/pose")
    paths[key] = path
  if paths.keys() != {(j, p) for j in JOINTS for p in "abc"}:
    raise ValueError("Expected 18 joint/pose records")
  output.mkdir(parents=True, exist_ok=False)
  seen = {m["experiment"] for m in original["trials"]}
  trials = []
  baseline_errors = []

  def load(joint, pose):
    m, t, x, q, held = trial(paths[joint, pose], JOINTS.index(joint), rate_stress=pose == "c")
    if m["experiment"] in seen:
      raise ValueError("Repeated experiment")
    seen.add(m["experiment"])
    trials.append(dict(m, joint=joint, pose=pose))
    full = t >= 1_000_000_000
    k = lag_column(original["joints"][joint]["shift_ms"])
    baseline_errors.append(x[full, k] - q[full])
    return t, x, q, held

  models = {}
  for joint in JOINTS:
    records = []
    for pose in "ab":
      t, x, q, _ = load(joint, pose)
      chosen = window(t, "fit")
      records.append((x[chosen], q[chosen]))
    models[joint] = select_model(*records, original["joints"][joint]["shift_ms"])
  # Serialize all coefficients before opening any C trial for measurement.
  frozen = output / "coefficients.json"
  save(frozen, dict(lags_ms=LAGS_MS.tolist(), penalties=PENALTIES, joints=models))
  models = json.loads(frozen.read_bytes())["joints"]
  by_delay = {d: [] for d in EXTRA_MS}
  by_rate = {d: [] for d in HOLD_MS}
  joint_metrics, full_pose = {}, []
  for joint, model in models.items():
    t, x, q, held = load(joint, "c")
    scored = window(t, "test")
    for delay in EXTRA_MS:
      aligned = delay_indices(t, scored, delay)
      by_delay[delay].append(residuals(x[aligned], q[scored], model))
    for period in HOLD_MS:
      by_rate[period].append(residuals(held[period], q[scored], model))
    full = t >= 1_000_000_000
    full_pose.append(residuals(x[full], q[full], model))
    joint_metrics[joint] = {
      "previous_ms": model["shift_ms"], "tuned_ms": model["tuned_shift_ms"],
      "penalty": model["penalty"], "samples": int(scored.sum()),
      "tap_l1": float(np.abs(model["taps"]).sum()),
      "rmse": {k: rmse(v) for k, v in by_delay[0][-1].items()},
      "hold_20ms_rmse": {k: rmse(v) for k, v in by_rate[20][-1].items()},
    }
  baseline = np.concatenate(baseline_errors)
  if (len(baseline) != prior["target_joint_ticks"] or
      abs(rmse(baseline) - prior["rmse"]["shifted_adapted"]) > 1e-12):
    raise ValueError("Previous first-second adjusted shift did not reproduce")
  save(output / "trials.json", trials)
  result = {
    "revision": original["revision"], "units": original["units"],
    "script_sha256_lf": digest(Path(__file__)), "coefficients_sha256": digest(frozen),
    "single_lock_sha256": prior["source_lock_sha256"], "previous_model_sha256": prior["model_sha256"],
    "selection": "A fit, B validation, C test. First-second calibration uses only complete histories.",
    "observed_peaks_hz": sorted({tuple(band) for m in trials for band in m["peaks_hz"]}),
    "windows_ms_half_open": SPLIT_MS, "all_18_previous": {"samples": len(baseline), "rmse": rmse(baseline)},
    "test": summarize(by_delay[0]), "joints": joint_metrics, "whole_c_secondary": summarize(full_pose),
    "extra_history_delay_ms": {str(k): summarize(v)["rmse"] for k, v in by_delay.items()},
    "command_hold_ms_posthoc": {str(k): summarize(v)["rmse"] for k, v in by_rate.items()},
  }
  save(output / "summary.json", result)
  return result


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("recordings", type=Path)
  parser.add_argument("output", type=Path)
  args = parser.parse_args()
  print(json.dumps(run(args.recordings, args.output), indent=2))
