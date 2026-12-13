"""Replay the frozen first servo fit, independently scoring the held-out recordings.

Run python -B -m tools.check_servo_fit. No optimization, simulator or GPU.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import re
import shutil
import tempfile

import numpy as np

from tools import assess_servos
from tools.fit_anchor_g1 import JOINTS, read

HERE = Path(__file__).resolve().parent
MANIFEST = "c745b20e02ec46c727b19ab22bcea259ded1d0d18ff71b98bca44570b24cb8e4"
SUMMARY = "8779eab223ea07ac364ecc1ac0adf9e63a47dee01a2b350d1978d5e29cf257cb"
SEEDS = (1701, 4721, 9157)
ARMS = ("command", "fir", "linear", "physics", "actuator", "residual")
FAMILIES = {"multisine": 178800, "step": 98994, "slow-ramp": 39558, "varying-amp": 374994, "multi": 1034730}
ATOL = 1e-10


def sha(path, text=False):
  data = path.read_bytes()
  return hashlib.sha256(data.replace(b"\r\n", b"\n") if text else data).hexdigest()


def check(value, expected, context):
  if isinstance(expected, dict):
    if not isinstance(value, dict) or value.keys() != expected.keys():
      raise ValueError(f"Different fields in {context}")
    for key in expected:
      check(value[key], expected[key], f"{context}.{key}")
  elif isinstance(expected, float):
    if not math.isclose(value, expected, rel_tol=0, abs_tol=ATOL):
      raise ValueError(f"Mismatch in {context}: {value} != {expected}")
  elif value != expected:
    raise ValueError(f"Mismatch in {context}: {value} != {expected}")


def indices(t, family):
  """Find exact half-open intervals using recorded time, never a nominal row count."""
  if family not in FAMILIES or len(t) == 0 or t[0] != 0 or (np.diff(t) <= 0).any():
    raise ValueError("Invalid trial or timestamps")
  cut = np.searchsorted(t, 10**9)
  if family == "multisine":
    a, b, c, d = np.searchsorted(t, np.array([64200, 94000, 96200, 126000]) * 10**6)
    if not cut < a < b < c < d < len(t):
      raise ValueError("Missing C bursts")
    ids = np.r_[a:b, c:d]
  else:
    ids = np.arange(cut, len(t))
  if not len(ids) or not cut or t[ids[0]] < 10**9:
    raise ValueError("Missing prefix or evaluation data")
  return cut, ids


def residuals(t, u, q, family, params, prior):
  cut, ids = indices(t, family)
  y = assess_servos.predict(t, u, q[:cut].copy(), params)
  if set(y) != set(ARMS):
    raise ValueError("Unexpected model outputs")
  errors = {}
  for arm in ARMS:
    n = 3 if arm in ("actuator", "residual") else 1
    if y[arm].shape != (len(t), n) or not np.isfinite(y[arm]).all():
      raise ValueError(f"Invalid output for {arm}")
    # The ensemble is averaged before computing the residual or squaring.
    errors[arm] = np.mean(y[arm][ids], axis=1) - q[ids]
    if n == 3:
      for k, seed in enumerate(SEEDS):
        errors[f"{arm}_{seed}"] = y[arm][ids, k] - q[ids]
  if family != "multi":
    # Independent reproduction of the old causal FIR and fixed prefix offset.
    start = np.searchsorted(t, 200_000_000)
    taps = prior["taps"]
    x = np.column_stack([u[np.searchsorted(t, t[start:] - k * 10_000_000, side="right") - 1]
                         for k in range(21)])
    pred = x @ taps
    offset = np.mean(q[start:cut] - pred[:cut-start])
    errors["legacy_fir"] = pred[ids-start] + offset - q[ids]
  return errors


def aggregate(records, detailed=False):
  """Sum per-trial squared errors with the original sample denominators."""
  if not records or any(not r for r in records):
    raise ValueError("Missing trials")
  keys = set(records[0])
  lengths = [len(next(iter(r.values()))) for r in records]
  if any(set(r) != keys or not n or any(v.shape != (n,) or not np.isfinite(v).all() for v in r.values())
         for r, n in zip(records, lengths)):
    raise ValueError("Unpaired, empty or non-finite trial")
  total = sum(lengths)
  local, rmses = {}, {}
  for key in sorted(keys):
    squared = [float(np.sum(np.square(r[key]), dtype=np.float64)) for r in records]
    local[key] = np.sqrt(np.array(squared) / lengths)
    rmses[key] = math.sqrt(math.fsum(squared) / total)
  data = dict(joint_trials=len(records), samples=total, rmse=rmses)
  if detailed:
    arms = [key for key in (*ARMS, "legacy_fir") if key in keys]
    wins = {k: {base: int(np.count_nonzero(local[k] < local[base])) for base in ("fir", "physics", "actuator")
                if base != k} for k in arms}
    data.update(paired_wins=wins, macro_rmse={k: float(local[k].mean()) for k in arms},
                p95_abs={k: float(np.percentile(abs(np.hstack([r[k] for r in records])), 95)) for k in arms},
                residual_change_pct_vs_physics=(100*(rmses["residual"]-rmses["physics"])/rmses["physics"]
                                                if rmses["physics"] else None))
  return data


def frozen(root, legacy):
  test, models = root / "test", root / "models"
  check(sha(models / "manifest.json"), MANIFEST, "V1 manifest")
  check(sha(test / "summary.json"), SUMMARY, "V1 scores")
  summary = json.loads((test / "summary.json").read_bytes())
  manifest = json.loads((models / "manifest.json").read_bytes())
  check(summary["manifest_sha256"], MANIFEST, "fit reference")
  check(sha(test / "joint_scores.csv"), summary["scores_sha256"], "score table")
  check(sha(test / "trials.json"), summary["trials_sha256"], "trial ledger")
  check(sha(legacy, text=True), summary["legacy_coefficients_sha256"], "legacy FIR")
  check(sha(HERE / "assess_servos.py", text=True), summary["evaluated_by"], "evaluation code")
  contract = manifest["contract"]
  check(contract["windows"], {"fit": [[1000, 30000], [32200, 62000]],
                              "test": [[64200, 94000], [96200, 126000]]}, "multisine splits")
  check(contract["calibration_ms"], [200, 1000], "calibration")
  check(contract["arms"], list(ARMS), "model arms")
  check(contract["seeds"], list(SEEDS), "ensemble seeds")
  check(contract["joints"], list(JOINTS), "joint names")
  for key, digest in {**contract["locks"], **contract["code"]}.items():
    check(sha(HERE / key, text=True), digest, key)
  params = {}
  for j in JOINTS:
    path = models / f"{j}.json"
    check(sha(path), manifest["models"][j], j)
    params[j] = json.loads(path.read_bytes())
    for arm in ("residual", "actuator"):
      check([m["seed"] for m in params[j][arm]["members"]], list(SEEDS), f"{j}.{arm}")
  return summary, manifest, params


def inventory(data, manifest, log):
  import pyarrow.parquet as pq
  dev = {r["file"]: r for r in manifest["trials"]}
  test = {r["file"]: r for r in log}
  if (len(dev) != len(manifest["trials"]) or len(dev) != 12 or len(test) != len(log)
      or len(test) != 39 or dev.keys() & test.keys()):
    raise ValueError("Duplicate, overlapping or missing trial records")
  experiments, hashes, heldout = set(), set(), []
  for file, group in (("anchor_single.lock.json", "single"), ("servo_holdout.lock.json", "servo_holdout"),
                      ("anchor_g1.lock.json", "anchor")):
    lock = json.loads((HERE / file).read_bytes())
    check(lock["revision"], manifest["contract"]["revision"], "revision")
    for item in lock["files"]:
      path = data / group / Path(item["path"]).name
      check(path.stat().st_size, item["size"], path.name)
      check(sha(path), item["sha256"], path.name)
      if group == "anchor":
        family, joints, pose = "multi", JOINTS, None
      else:
        match = re.fullmatch(r"g1-leg-single-joint-(.+?)-(multisine|step|slow-ramp|varying-amp)-pose-([abc])-.*", path.name)
        if not match:
          raise ValueError(f"Unrecognized source {path.name}")
        joints = ("right_" + match[1].replace("-", "_"),)
        family, pose = match[2], match[3]
      training = group == "single" and pose in ("a", "b")
      ledger = (dev if training else test).pop(path.name, None)
      if ledger is None:
        raise ValueError(f"Wrong partition or missing trial {path.name}")
      check(ledger["sha256"], item["sha256"], "ledger hash")
      exp, = pq.read_table(path, columns=["experiment"], use_threads=False)["experiment"].unique().to_pylist()
      check(exp, ledger["experiment"], "experiment")
      if exp in experiments or item["sha256"] in hashes:
        raise ValueError("Reused training, validation or test experiment")
      experiments.add(exp)
      hashes.add(item["sha256"])
      if training:
        check((ledger["joint"], ledger["split"]), (joints[0], pose), "training partition")
      else:
        check(ledger["family"], family, "holdout family")
        if group != "anchor" and pose != "c":
          raise ValueError("Only C may enter single-joint tests")
        heldout.append((path, family, joints, ledger))
  if dev or test or len(experiments) != 51:
    raise ValueError("Incomplete allocation")
  return heldout


def audit(root, data, legacy):
  summary, manifest, params = frozen(root, legacy)
  old = json.loads(legacy.read_bytes())
  check(old["lags_ms"], list(range(0, 201, 10)), "prior lag axis")
  test = root / "test"
  log = json.loads((test / "trials.json").read_bytes())
  trials = inventory(data, manifest, log)
  with (test / "joint_scores.csv").open(encoding="utf-8", newline="") as f:
    rows = list(csv.DictReader(f))
  scores = {(r["file"], r["joint"]): r for r in rows}
  if len(rows) != 114 or len(scores) != 114:
    raise ValueError("Duplicate or missing scores")
  counts, comparisons, max_diff = {}, 0, 0.
  for family, expected in FAMILIES.items():
    grouped = {name: [] for name in JOINTS}
    for path, group, joints, ledger in trials:
      if group != family:
        continue
      meta, t, values = read(path)
      check(len(t), ledger["ticks"], "clock length")
      check(meta["experiment"], ledger["experiment"], "raw experiment")
      for name in joints:
        j = JOINTS.index(name)
        e = residuals(t, values[:, j, 0], values[:, j, 1], family, params[name], old["joints"][name])
        grouped[name].append(e)
        r = scores.pop((path.name, name))
        check((r["family"], int(r["samples"])), (family, len(e["physics"])), "CSV labels")
        calculated = aggregate([e])["rmse"]
        expected_scores = {k: float(v) for k, v in r.items() if k not in ("family", "file", "joint", "samples") and v}
        check(calculated, expected_scores, f"{path.name}.{name}")
        max_diff = max(max_diff, max(abs(calculated[k] - expected_scores[k]) for k in calculated))
        comparisons += len(calculated)
    by_joint = {j: aggregate(g) for j, g in grouped.items()}
    check(by_joint, summary["by_joint"][family], f"{family}.by_joint")
    overall = aggregate([e for g in grouped.values() for e in g], True)
    check(overall, summary["groups"][family], family)
    check(overall["samples"], expected, family)
    counts[family] = {"samples": expected, "joint_trials": overall["joint_trials"]}
  if scores or sum(FAMILIES.values()) != summary["samples"] or summary["records"] != 39:
    raise ValueError("Incomplete test coverage")
  frozen(root, legacy)
  return dict(version=1, passed=True, recordings=39, joint_trials=114, samples=summary["samples"],
              dev_records=12, unique_experiments=51, calibration_ms=[200, 1000], seeds=list(SEEDS),
              multisine_ms=[[64200, 94000], [96200, 126000]], other_score_start_ms=1000,
              method="Frozen predict, independent windows, legacy FIR, RMSE, quantiles and paired counts",
              groups=counts, checked_csv_values=comparisons, max_csv_abs_error=max_diff, tolerance=ATOL,
              locks=manifest["contract"]["locks"], fit_code=manifest["contract"]["code"],
              coefficients=manifest["models"], manifest_sha256=MANIFEST, summary_sha256=SUMMARY,
              legacy_coefficients_sha256=summary["legacy_coefficients_sha256"],
              scores_sha256=summary["scores_sha256"], trials_sha256=summary["trials_sha256"],
              evaluator_sha256=summary["evaluated_by"], checker_sha256=sha(Path(__file__), text=True))


def publish(root, dest, result):
  if not result.get("passed"):
    raise ValueError("Refusing to publish an unverified audit")
  dest.parent.mkdir(parents=True, exist_ok=True)
  with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
    stage = Path(tmp) / "audit"
    stage.mkdir()
    for name, key in (("summary.json", "summary_sha256"), ("joint_scores.csv", "scores_sha256")):
      shutil.copyfile(root / "test" / name, stage / name)
      check(sha(stage / name), result[key], name)
    (stage / "audit.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n", encoding="utf-8", newline="\n")
    if dest.exists():
      for name in ("summary.json", "joint_scores.csv"):
        check(sha(dest / name), sha(stage / name), name)
      # Different BLAS builds can vary by a few ulps without changing the audit.
      original = json.loads((dest / "audit.json").read_bytes())
      if not 0 <= original["max_csv_abs_error"] <= ATOL:
        raise ValueError("Existing report exceeded tolerance")
      original["max_csv_abs_error"] = result["max_csv_abs_error"]
      if original != result:
        raise ValueError("Published audit data changed")
    else:
      stage.rename(dest)


if __name__ == "__main__":
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument("--root", type=Path, default=Path("runs/g1_sysid"))
  p.add_argument("--data", type=Path, default=Path("runs/g1_external"))
  p.add_argument("--legacy", type=Path, default=Path("runs/g1_ascent/anchor/final/coefficients.json"))
  p.add_argument("--output-dir", type=Path, default=Path("review/g1-servo-fit"))
  args = p.parse_args()
  result = audit(args.root, args.data, args.legacy)
  publish(args.root, args.output_dir, result)
  print("Verified", result["samples"], "points", result["checked_csv_values"], "RMSEs", result["max_csv_abs_error"])
