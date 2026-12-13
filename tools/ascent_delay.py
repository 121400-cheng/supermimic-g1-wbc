"""Complete the 2x2 proprioception and actuation delay matrix at 8 cm, CPU only."""

from __future__ import annotations

import argparse
import itertools
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from tools import stairs


ACTORS = ("initial", "control_s1", "ascent_s1", "control_s2", "ascent_s2")
CASES = tuple(itertools.product((88, 98, 112, 122), (47, 63)))
CELLS = ((0, 0), (8, 0), (0, 8), (8, 8))
METRICS = ("first_load", "both_first", "both_summit", "passed", "fall", "stop")


def check(path, expected):
  if stairs.sha(path) != expected:
    raise ValueError(f"Hash mismatch for {path}")


def contrasts(values):
  """Counts of paired gains/losses for each factor at each level of the other factor."""
  a, b, c, d = values

  def switches(x, y):
    return dict(gained=sum(not i and j for i, j in zip(x, y)),
                lost=sum(i and not j for i, j in zip(x, y)))

  return {
    "sensor_at_0": switches(a, b), "sensor_at_8": switches(c, d),
    "actuator_at_0": switches(a, c), "actuator_at_8": switches(b, d),
    "interaction_count": sum(d) - sum(b) - sum(c) + sum(a),
  }


def aggregate(rows, actors=ACTORS, cases=CASES):
  cells = {}
  for r in rows:
    k = (r["actor"], r["approach_cm"], r["speed_cm_s"], r["sensor_ms"], r["actuator_ms"])
    if k in cells:
      raise ValueError(f"Duplicate condition {k}")
    cells[k] = r
  keys = [(actor, *case) for actor in actors for case in cases]
  if set(cells) != {(*key, *delay) for key in keys for delay in CELLS}:
    raise ValueError("Incomplete delay matrix")
  grid = [[cells[(*key, *delay)] for key in keys] for delay in CELLS]
  return {
    "per_cell": len(keys),
    "counts": {k: [sum(r[k] for r in cell) for cell in grid] for k in METRICS},
    "paired": {k: contrasts([[r[k] for r in cell] for cell in grid]) for k in ("both_first", "passed")},
  }


def run(src, out, build, models, jobs):
  report = json.loads((src / "summary.json").read_bytes())
  check(src / "matrix.json", report["matrix_sha256"])
  matrix = json.loads((src / "matrix.json").read_bytes())
  hashes = matrix["protocol"]["hashes"]
  binary = build / "g1_cpp_sim"
  for path in (binary, build / "libg1_controller.so", Path(stairs.__file__)):
    check(path, hashes[path.name])
  for x, _ in CASES[::2]:
    course = f"h8_x{x}_w33"
    check(src / (course + ".mjb"), matrix["scenes"][course]["sha256"])
  identifiers = {}
  for actor in ACTORS:
    m = report["models"][actor]
    check(models / actor / "perceptive.onnx", m["sha256"])
    check(src / actor / "meta.txt", m["meta_sha256"])
    identifiers[actor] = {k: m[k] for k in ("sha256", "meta_sha256")}
  cases = {c["case"]: c for c in matrix["protocol"]["cases"] if c.get("height_cm") == 8}
  previous = {}
  for r in report["episodes"]:
    if r["actor"] not in ACTORS or r["case"] not in cases:
      continue
    key = r["actor"], r["case"]
    if key in previous or any(r[k] != v for k, v in cases[r["case"]].items()):
      raise ValueError(f"Mismatched source case {key}")
    previous[key] = r
  if len(previous) != len(ACTORS) * len(CASES) * 2:
    raise ValueError("Expected 80 complete reference rows")
  out.mkdir(exist_ok=False, parents=True)

  def evaluate(job):
    actor, (x, v), (sensor, actuator) = job
    course = f"h8_x{x}_w33"
    base = f"{course}_v{v}"
    case = cases[f"{base}_d0"]
    reused = sensor == actuator
    path = src / actor / f"{base}_d{sensor + actuator}.csv" if reused else out / f"{actor}_{base}_s{sensor}_a{actuator}.csv"
    cmd = [str(p) for p in (binary, src / (course + ".mjb"), models / actor / "perceptive.onnx",
                           src / actor / "meta.txt", case["duration_s"], v / 100, 0, 0, 0.73, path,
                           "--imu-heading", "--sensor-ms", sensor, "--actuator-ms", actuator)]
    if reused:
      ref = previous[actor, f"{base}_d{sensor + actuator}"]
      if ref["cli"][1:] != cmd[1:]:
        raise ValueError(f"Changed input or flag for {path}")
      check(path, ref["csv_sha256"])
    else:
      subprocess.run(cmd, check=True, stdout=subprocess.PIPE, text=True)
    d = stairs.diagnose(stairs.read_data(path), x / 100, 0.33, 0.08, round(case["duration_s"] * 500))
    if reused and (ref["passed"] != d["completed"] or ref["both_first"] != d["both_first"]):
      raise ValueError(f"Source score cannot be reproduced for {path}")
    return dict(actor=actor, approach_cm=x, speed_cm_s=v, sensor_ms=sensor, actuator_ms=actuator,
                reused=reused, csv=str(path), csv_sha256=stairs.sha(path), cli=cmd,
                first_load=d["first_load_s"] is not None, both_first=d["both_first"],
                both_summit=d["both_summit"], passed=d["completed"], fall=d["fell"], stop=d["stopped"],
                diagnosis=d)

  with ThreadPoolExecutor(max_workers=jobs) as pool:
    rows = list(pool.map(evaluate, itertools.product(ACTORS, CASES, CELLS)))
  result = dict(matrix_sha256=report["matrix_sha256"], hashes=hashes, models=identifiers,
                script_sha256=stairs.sha(Path(__file__)), cells_sensor_actuator_ms=CELLS,
                all=aggregate(rows), by_actor={
                  a: aggregate([r for r in rows if r["actor"] == a], (a,)) for a in ACTORS
                })
  for name, record in (("summary", result), ("episodes", rows)):
    with (out / f"{name}.json").open("x", encoding="utf-8") as fp:
      json.dump(record, fp, indent=2, allow_nan=False)
      fp.write("\n")
  print(json.dumps(result["all"], indent=2))


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--source", type=Path, default=Path("runs/g1_ascent/test"))
  parser.add_argument("--models", type=Path, default=Path("runs/g1_ascent/models"))
  parser.add_argument("--build-dir", type=Path, required=True)
  parser.add_argument("--output", type=Path, default=Path("runs/g1_ascent/timing"))
  parser.add_argument("--jobs", type=int, choices=(1, 2, 3), default=3)
  args = parser.parse_args()
  run(args.source, args.output, args.build_dir, args.models, args.jobs)
