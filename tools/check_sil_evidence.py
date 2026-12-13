"""Check the full offline validation bundle and apply the flat or double-gap criteria."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def sha(path):
  return hashlib.sha256(path.read_bytes()).hexdigest()


def acceptance_keys(scene, seeds):
  """Scored cases, excluding deliberately degraded sensing and blind gap controls."""
  if scene not in ("flat", "gap") or len(seeds) != len(set(seeds)) or len(seeds) < 3:
    raise ValueError("Expected flat or gap with at least three distinct seeds")
  for model in ["blind.onnx", "perceptive.onnx"]:
    if scene == "gap" and model == "blind.onnx":
      continue
    profiles = ["imu", "lag4", "lag8", "lag16", "lag24", "lag64", "heavy", "slip", "async",
                "bias", "noisy", "combined", "async_combined"]
    if model == "perceptive.onnx":
      profiles += ["scan", "missing"]
    if scene == "flat":
      profiles += ["stale"] + (["stale_scan"] if model == "perceptive.onnx" else [])
    for profile in profiles:
      stochastic = profile in ("bias", "noisy", "combined", "async_combined", "missing")
      for seed in seeds if stochastic else seeds[:1]:
        yield model, scene, profile, seed


def check(models_dir, report_path, scene):
  report = json.loads(report_path.read_bytes())
  actor = json.loads((models_dir / "actor_replay.json").read_bytes())
  motor = json.loads((models_dir / "motor_verification.json").read_bytes())
  manifest = json.loads((models_dir / "manifest.json").read_bytes())
  failures = []
  if (not report["complete"] or not actor["passed"] or not motor["passed"]
      or not manifest["control_metadata"]["full_precision"]
      or sha(report_path) != actor["report_sha256"] or actor["report_sha256"] != motor["report_sha256"]
      or sha(models_dir / "manifest.json") != actor["manifest_sha256"]):
    raise ValueError("Missing verification, partial report or mismatched evidence")
  actor_traces = {t["trace"]: t for t in actor["episodes"]}
  motor_traces = {t["trace"]: t for t in motor["traces"]}
  rows = {}
  for row in report["episodes"]:
    key = (row["model"], row["scene"], row["profile"], row["seed"])
    if key in rows or sha(report_path.parent / row["csv"]) != row["csv_sha256"]:
      raise ValueError(f"Duplicate episode or changed telemetry {key}")
    rows[key] = row
    if "trace" in row:
      path = report_path.parent / row["trace"]
      item = actor_traces.get(path.name)
      if (not item or not item["passed"] or sha(path) != item["trace_sha256"]
          or not row["replay"]["passed"] or row["replay"]["model_sha256"] != report["models"][row["model"]]["sha256"]):
        raise ValueError(f"Unverified trace {path.name}")
      if row["profile"] in ("imu", "lag16"):
        motor_item = motor_traces.get(path.name)
        if not motor_item or not motor_item["passed"] or motor_item["ticks"] != row["ticks"]:
          raise ValueError(f"Missing motor verification for {path.name}")

  seeds = report["seeds"]
  for model in ["blind.onnx", "perceptive.onnx"]:
    if not (sha(models_dir / model) == actor["models"][model]["sha256"] == report["models"][model]["sha256"]):
      raise ValueError(f"Model hash mismatch {model}")
  keys = list(acceptance_keys(scene, seeds))
  for key in keys:
    row = rows.get(key)
    if not row or not row["passed"]:
      failures.append(key)
    if row and key[2] in ("imu", "lag16", "combined") and not row.get("trace"):
      raise ValueError(f"Required trace missing for {key}")

  # With a zero scan the 997 policy must collapse to the 934 backbone throughout a rollout.
  paths = [report_path.parent / rows[model, scene, profile, seeds[0]]["trace"]
           for model, profile in (("blind.onnx", "imu"), ("perceptive.onnx", "zero"))]
  with np.load(paths[0], allow_pickle=False) as blind, np.load(paths[1], allow_pickle=False) as zero:
    if np.any(zero["scan"]) or any(not np.array_equal(blind[k], zero[k]) for k in (
      "q", "dq", "cmd", "raw_action", "q_des"
    )):
      raise ValueError("Zero-scan baseline diverged")
  return {"scene": scene, "scope": "offline reference cases only", "checked": len(keys),
          "passed": not failures, "failed_cases": failures, "zero_scan_matches_blind": True}


if __name__ == "__main__":
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument("--models-dir", type=Path, required=True)
  p.add_argument("--report", type=Path, required=True)
  p.add_argument("--scene", required=True, choices=["flat", "gap"])
  args = p.parse_args()
  result = check(args.models_dir, args.report, args.scene)
  print(json.dumps(result, indent=2))
  raise SystemExit(0 if result["passed"] else 2)
