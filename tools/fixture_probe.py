"""Paired 30 s virtual-clock SIL trials with a synthetic joint reference.

The 2 mrad repeat covers the existing validation cases. The 8 mrad subset
reuses a known failure seed and cannot estimate generalization.
"""
from __future__ import annotations

import argparse
import csv
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from cpp_deploy.run_sil import CONTROLLERS, Profile, sha
from tools.drift_probe import measure
from tools.gyro_probe import validation_cases


def run(root, build, scene, out, review, jobs):
  baseline = root / "gyro_validation/results.csv"
  provenance = json.loads((root / "gyro_validation/manifest.json").read_bytes())
  candidate = root / "candidate/summary.json"
  original = json.loads(candidate.read_bytes())
  if sha(baseline) != provenance["results_sha256"] or sha(candidate) != provenance["candidate_sha256"]:
    raise ValueError("Original evidence changed")
  files = [build / f for f in ("g1_cpp_sim", "libg1_controller.so", "blind.onnx", "perceptive.onnx",
                               "blind.txt", "perceptive.txt")] + [scene]
  hashes = {p.name: sha(p) for p in files}
  if (hashes[scene.name] != original["scene_sha256"]["flat_mass1.0_friction1.0.mjb"] or
      list(CONTROLLERS["terrain"]) != provenance["controller"]):
    raise ValueError("Scene or terrain controller changed")
  for model in ("blind", "perceptive"):
    if (hashes[model + ".onnx"] != original["models"][model + ".onnx"]["sha256"] or
        hashes[model + ".txt"] != sha(root / "candidate" / (model + ".txt"))):
      raise ValueError(f"Unexpected {model} model or metadata")
  with baseline.open(newline="", encoding="utf-8") as f:
    prior = [r for r in csv.DictReader(f) if r["calibrated"] == "2"]
  lookup = {(r["model"], int(r["seed"]), float(r["injected_z"]), bool(int(r["noise"]))): r for r in prior}
  cases = list(validation_cases())
  if len(prior) != 30 or len(cases) != 30 or set(cases) != lookup.keys():
    raise ValueError("Unexpected validation cases")
  if review.exists() or out.exists() or jobs < 1:
    raise ValueError("Use new output paths and at least one worker")

  def evaluate(task):
    case, bound = task
    model, seed, z, noise = case
    before = lookup[case]
    profile = Profile(bias=True, noise=noise)
    with tempfile.TemporaryDirectory() as tmp:
      path = Path(tmp) / "trace.csv"
      args = [build / "g1_cpp_sim", scene, build / (model + ".onnx"), build / (model + ".txt"),
              "30", "0.75", "0", "0", "0.73", path, *profile.flags(seed), *CONTROLLERS["terrain"],
              "--bias-gyro-z", str(z), "--calibrate-gyro-checked"]
      if bound is not None:
        args += ["--fixture-error-mrad", str(bound)]
      proc = subprocess.run(args, check=True, stdout=subprocess.PIPE, text=True)
      digest = sha(path)
      if bound is None and digest != before["csv_sha256"]:
        raise ValueError(f"Unmodified 30 s control diverged for {case}")
      line = next(s for s in proc.stdout.splitlines() if s.startswith("gyro_estimate "))
      estimate = list(map(float, line.split()[1:]))
      if estimate != [float(before[k]) for k in ("est_x", "est_y", "est_z")]:
        raise ValueError(f"Gyro estimates changed for {case}")
      with path.open(encoding="utf-8") as f:
        fields = next(f).strip().split(",")
        data = np.loadtxt(f, dtype=[(key, "f8") for key in fields], delimiter=",", ndmin=1)
    info = measure(data, profile, .75)
    score = info["windows"]["30"]
    y = score["max_lateral_m"]
    old_y = float(before["max_abs_y_m"])
    if bound is None and (int(score["passed"]) != int(before["passed"]) or y != old_y):
      raise ValueError("Scoring mismatch")
    return dict(model=model, seed=seed, noise=int(noise), injected_z=z, calibrated=2,
                fixture_error_mrad=bound, est_x=estimate[0], est_y=estimate[1], est_z=estimate[2],
                baseline_passed=int(before["passed"]), passed=int(score["passed"]),
                fall=int(score["fall"]), stop=int(score["stop"]), baseline_max_abs_y_m=old_y,
                max_abs_y_m=y, delta_max_abs_y_m=y - old_y, first_outside_s=info["first_outside_s"],
                mean_vx=score["mean_vx_after_1s"], baseline_csv_sha256=before["csv_sha256"], csv_sha256=digest)

  controls = [(c, None) for c in cases if c[1] == 907 and c[2] == 0]
  probes = [(c, 2) for c in cases] + [(c, 8) for c in cases if c[1] == 907]
  with ThreadPoolExecutor(max_workers=jobs) as pool:
    rows = list(pool.map(evaluate, controls + probes))
  if any(hashes[p.name] != sha(p) for p in files):
    raise ValueError("Inputs changed during the probe")
  out.mkdir(parents=True)
  review.parent.mkdir(parents=True, exist_ok=True)
  results = out / "results.csv"
  with results.open("x", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
  with review.open("xb") as f:
    f.write(results.read_bytes())
  groups = {}
  for bound, seed in ((None, 907), (2, None), (2, 907), (8, 907)):
    block = [r for r in rows if r["fixture_error_mrad"] == bound and (seed is None or r["seed"] == seed)]
    label = f"{bound or 'off'}_mrad_seed_{seed or 'all'}"
    groups[label] = dict(n=len(block), baseline=sum(r["baseline_passed"] for r in block),
                         passed=sum(r["passed"] for r in block), worst_y_m=max(r["max_abs_y_m"] for r in block),
                         baseline_worst_y_m=max(r["baseline_max_abs_y_m"] for r in block),
                         fell=sum(r["fall"] for r in block), stopped=sum(r["stop"] for r in block))
    print(label, groups[label])
  manifest = dict(scope="simulation only, fixed validation cases, post-hoc 907 stress subset",
                  seconds=30, command=[.75, 0, 0, .73], controller=list(CONTROLLERS["terrain"]),
                  calibration="checked gyro, optional simulated joint reference with per-joint uniform errors",
                  controls="blank fixture_error_mrad means disabled, verified exact CSV SHA-256",
                  hashes=hashes, runner_sha256=sha(Path(__file__)), baseline_sha256=sha(baseline),
                  candidate_sha256=sha(candidate), results_sha256=sha(results), groups=groups)
  (out / "manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--root", type=Path, required=True)
  parser.add_argument("--build-dir", type=Path, required=True, help="Simulator, ONNX and matching metadata")
  parser.add_argument("--scene", type=Path, required=True)
  parser.add_argument("--output-dir", type=Path, required=True)
  parser.add_argument("--review", type=Path, required=True)
  parser.add_argument("--jobs", type=int, default=4)
  args = parser.parse_args()
  run(args.root, args.build_dir.resolve(), args.scene, args.output_dir, args.review, args.jobs)
