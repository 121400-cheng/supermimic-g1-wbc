"""Paired 30 s calibration experiment. Only the startup calibration switch changes."""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from cpp_deploy.run_sil import CONTROLLERS, Profile, scene_file, sha
from tools.drift_probe import measure


def cases():
  for model in ("blind", "perceptive"):
    for seed in (11, 29, 47):
      yield model, seed, .01, False
    for seed in (101, 307, 509):
      for bias in (-.012, 0., .015):
        yield model, seed, bias, True


def validation_cases():
  for model in ("blind", "perceptive"):
    for seed in (701, 907, 1103, 1301, 1601):
      for bias in (-.006, 0., .006):
        yield model, seed, bias, True


def run(root, build, jobs, validation=False):
  out = root / ("gyro_validation" if validation else "gyro")
  methods = [0, 1, 2] if validation else [0, 1]
  out.mkdir()
  candidate = json.loads((root / "candidate/summary.json").read_bytes())
  old = json.loads((root / "drift/summary.json").read_bytes())
  matches = {(r["model"], r["seed"]): r["csv_sha256"] for r in old
             if r["controller"] == "terrain" and r["profile"] == "bias"}
  binary = build / "g1_cpp_sim"
  with tempfile.TemporaryDirectory() as tmp, ThreadPoolExecutor(max_workers=jobs) as pool:
    scene = scene_file("flat", Profile(), Path(tmp))
    if sha(scene) != candidate["scene_sha256"][scene.name]:
      raise ValueError("Changed flat geometry")

    def pair(case):
      model, seed, z, noise = case
      path = root / "models" / (model + ".onnx")
      if sha(path) != candidate["models"][path.name]["sha256"]:
        raise ValueError("Model changed")
      profile = Profile(bias=True, noise=noise)
      results = []
      for calibrate in methods:
        target = out / f"{model}_{seed}_{z}_{int(calibrate)}.csv"
        args = [binary, scene, path, root / "candidate" / (model + ".txt"), "30", "0.75", "0", "0",
                "0.73", target, *profile.flags(seed), *CONTROLLERS["terrain"], "--bias-gyro-z", str(z)]
        if calibrate:
          args.append("--calibrate-gyro" if calibrate == 1 else "--calibrate-gyro-checked")
        process = subprocess.run(args, stdout=subprocess.PIPE, text=True, check=True)
        digest = sha(target)
        if not noise and not calibrate and digest != matches[path.name, seed]:
          raise ValueError(f"Uncalibrated 30 s run diverged from original {target}")
        estimate = [None] * 3
        if calibrate:
          line = next(s for s in process.stdout.splitlines() if s.startswith("gyro_estimate "))
          estimate = list(map(float, line.split()[1:]))
          if len(estimate) != 3 or not np.isfinite(estimate).all():
            raise ValueError("Invalid calibration")
        data = np.genfromtxt(target, names=True, delimiter=",", ndmin=1)
        info = measure(data, profile, .75)
        score = info["windows"]["30"]
        results.append(dict(model=model, seed=seed, noise=int(noise), injected_z=z, calibrated=int(calibrate),
                            est_x=estimate[0], est_y=estimate[1], est_z=estimate[2],
                            passed=int(score["passed"]), fall=int(score["fall"]), stop=int(score["stop"]),
                            max_abs_y_m=score["max_lateral_m"], first_outside_s=info["first_outside_s"],
                            mean_vx=score["mean_vx_after_1s"], csv_sha256=digest))
      return results

    trials = validation_cases() if validation else cases()
    rows = [r for pair_results in pool.map(pair, trials) for r in pair_results]
  with (out / "results.csv").open("x", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
  manifest = dict(controller=list(CONTROLLERS["terrain"]), command=[.75, 0, 0, .73], seconds=30,
                  calibration="Synthetic stationary samples, 500 Hz, separate noise stream",
                  methods={k: ["off", "2000 samples", "10000 samples, block checks"][k] for k in methods},
                  simulator_sha256=sha(binary), controller_sha256=sha(build / "libg1_controller.so"),
                  candidate_sha256=sha(root / "candidate/summary.json"), results_sha256=sha(out / "results.csv"))
  (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
  for z in sorted({r["injected_z"] for r in rows}):
    for cal in methods:
      group = [r for r in rows if r["injected_z"] == z and r["calibrated"] == cal]
      print("z", z, "cal", cal, "passes", sum(r["passed"] for r in group), "/", len(group),
            "worst y", round(max(r["max_abs_y_m"] for r in group), 4))


if __name__ == "__main__":
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument("--root", required=True, type=Path)
  p.add_argument("--build-dir", required=True, type=Path)
  p.add_argument("--jobs", type=int, default=4)
  p.add_argument("--validation", action="store_true")
  args = p.parse_args()
  run(args.root, args.build_dir.resolve(), args.jobs, args.validation)
