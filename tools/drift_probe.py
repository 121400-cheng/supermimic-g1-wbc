"""Extend selected 6 s runs, verifying their exact telemetry prefix before measuring drift."""
from __future__ import annotations

import argparse
import json
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from cpp_deploy.run_sil import CONTROLLERS, PROFILES, scene_file, sha, summarize


def measure(data, profile, speed):
  first = np.flatnonzero(np.abs(data["y"]) > .25)
  return {
    "first_outside_s": float(data["t"][first[0]]) if first.size else None,
    "windows": {str(s): summarize(data[:s*500], "flat", profile, command=(s, speed))
                for s in (6, 12, 30)},
    "end_y_m": float(data["y"][-1]),
    "end_estimated_y_m": float(data["estimated_y"][-1]),
  }


def run(root, build, jobs):
  out = root / "drift"
  out.mkdir()
  binary = build / "g1_cpp_sim"
  trials = []
  for folder, mode in [("baseline", "reference"), ("candidate", "terrain")]:
    path = root / folder / "summary.json"
    summary = json.loads(path.read_bytes())
    if (not summary["complete"] or summary["controller"] != mode or
        summary["controller_flags"] != list(CONTROLLERS[mode]) or
        summary["binary_sha256"]["g1_cpp_sim"] != sha(binary) or
        summary["binary_sha256"]["libg1_controller.so"] != sha(build / "libg1_controller.so")):
      raise ValueError(f"Check build and original matrix for {mode}")
    for row in summary["episodes"]:
      if row["scene"] == "flat" and row["profile"] in ("imu", "lag64", "bias", "combined"):
        trials.append((mode, path.parent, row, summary))

  with tempfile.TemporaryDirectory() as tmp, ThreadPoolExecutor(max_workers=jobs) as pool:
    scene = scene_file("flat", PROFILES["imu"], Path(tmp))

    def extend(args):
      mode, directory, row, summary = args
      profile, seed = PROFILES[row["profile"]], row["seed"]
      model = root / "models" / row["model"]
      original = directory / row["csv"]
      csv = out / (mode + "_" + row["csv"])
      if (sha(original) != row["csv_sha256"] or sha(scene) != summary["scene_sha256"][row["scene_file"]]
          or sha(model) != summary["models"][model.name]["sha256"]):
        raise ValueError(f"Changed evidence for {original}")
      cmd = summary["commands"]["flat"]["cmd"]
      subprocess.run([binary, scene, model, directory / (model.stem + ".txt"), "30", *map(str, cmd),
                      csv, *profile.flags(seed), *CONTROLLERS[mode]], check=True, stdout=subprocess.PIPE)
      with csv.open("rb") as f:
        if f.read(original.stat().st_size) != original.read_bytes():
          raise ValueError(f"First 6 s diverged from {original}")
      data = np.genfromtxt(csv, names=True, delimiter=",", ndmin=1)
      scores = measure(data, profile, cmd[0])
      if scores["windows"]["6"]["passed"] != row["passed"]:
        raise ValueError(f"Changed scoring at 6 s in {csv}")
      if mode == "reference":
        scores["end_estimated_y_m"] = None
      return dict(controller=mode, model=model.name, profile=row["profile"], seed=seed,
                  csv=csv.name, csv_sha256=sha(csv), prefix_sha256=row["csv_sha256"], **scores)

    results = list(pool.map(extend, trials))
  if len(results) != 32:
    raise ValueError("Expected two full matrices with seeds 11, 29 and 47")
  for mode in ["reference", "terrain"]:
    group = [r for r in results if r["controller"] == mode]
    print(mode, {s: sum(r["windows"][s]["passed"] for r in group) for s in ("6", "12", "30")})
  (out / "summary.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--root", type=Path, required=True)
  parser.add_argument("--build-dir", type=Path, required=True)
  parser.add_argument("--jobs", type=int, default=4)
  args = parser.parse_args()
  run(args.root, args.build_dir.resolve(), args.jobs)
