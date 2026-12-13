"""Offline development grid. Only the nominal terrain and three specified sensor conditions are used."""

import argparse
import concurrent.futures as cf
import itertools
import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from cpp_deploy.run_sil import PROFILES, sha


def trial(binary, model, meta, scene, params, profile):
  vx, height, approach = params
  with tempfile.TemporaryDirectory() as tmp:
    out = Path(tmp) / "data.csv"
    args = [binary, scene, model, meta, "7", "0.8", "0", "0", "0.73", out,
            *PROFILES[profile].flags(11), "--feedback", "--cross-vx", str(vx),
            "--cross-height", str(height), "--approach", str(approach)]
    subprocess.run(args, check=True, stdout=subprocess.PIPE)
    # Use the same columns and limits as run_sil. Avoid parsing unused contact detail during tuning.
    t, x, y, v, live, stop, last = np.loadtxt(
      out, delimiter=",", skiprows=1, usecols=(0, 1, 2, 6, 8, 9, 19), unpack=True, ndmin=2)
    cleared = len(t) == 3500 and live.all() and not stop.any() and (last[-500:] > 3.06).all()
    drift = float(np.abs(y).max())
    error = abs(float(v[500:].mean()) - 0.8) if len(t) > 500 else 0.8
    passed = cleared and drift <= 0.25 and error <= 0.15 and x[-1] >= 3.92
    return dict(profile=profile, passed=bool(passed), cleared=bool(cleared),
                time=float(t[-1]), x=float(x[-1]), drift=drift, speed_error=error)


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  for flag in ["binary", "model", "meta", "scene", "output"]:
    parser.add_argument("--" + flag, type=Path, required=True)
  parser.add_argument("--jobs", type=int, default=6)
  args = parser.parse_args()
  if args.output.exists():
    raise FileExistsError(args.output)
  profiles = ("imu", "lag16", "combined")
  params = list(itertools.product([0.80, 0.90, 1.00, 1.10, 1.20], [0.68, 0.72, 0.75], [0.4, 0.75, 1.1]))
  ranking = []
  with cf.ThreadPoolExecutor(max_workers=args.jobs) as pool:
    futures = [(p, [pool.submit(trial, args.binary, args.model, args.meta, args.scene, p, s)
                    for s in profiles]) for p in params]
    for p, batch in futures:
      results = [f.result() for f in batch]
      ranking.append(dict(vx=p[0], height=p[1], approach=p[2], trials=results,
                          passes=sum(r["passed"] for r in results), clears=sum(r["cleared"] for r in results),
                          worst_tracking=max(r["drift"] / 0.25 + r["speed_error"] / 0.15 for r in results)))
  ranking.sort(key=lambda r: (-r["passes"], -r["clears"], r["worst_tracking"]))
  hashes = {key: sha(getattr(args, key)) for key in ("binary", "model", "meta", "scene")}
  with args.output.open("x", encoding="utf-8") as f:
    json.dump(dict(inputs=hashes, seed=11, ranking=ranking), f, indent=2, allow_nan=False)
  for row in ranking[:8]:
    print({k:v for k,v in row.items() if k != "trials"})


if __name__ == "__main__":
  main()
