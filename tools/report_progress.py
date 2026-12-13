"""Audit matched SIL inputs and export a compact table including controls and failures."""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from dataclasses import asdict
from pathlib import Path

from cpp_deploy.run_sil import CONTROLLERS, PROFILES, sha
from tools.check_sil_evidence import acceptance_keys, check
from tools import gyro_probe
from tools.paired_stress import cases


def key(row):
  return tuple(row[k] for k in ("model", "scene", "profile", "seed"))


def compatible(candidate, report, controller):
  if (not report["complete"] or report["controller"] != controller or
      report["controller_flags"] != list(CONTROLLERS[controller])):
    raise ValueError(f"Check completeness and controller for {controller}")
  for field in ("mujoco", "ort", "runner_sha256", "binary_sha256", "seeds"):
    if candidate[field] != report[field]:
      raise ValueError(f"Mismatched {field}")
  for field in ("scene_sha256", "models", "commands"):
    for name, value in report[field].items():
      if candidate[field].get(name) != value:
        raise ValueError(f"Mismatched {field} for {name}")
  for profile, values in report["profiles"].items():
    if values != asdict(PROFILES[profile]):
      raise ValueError(f"Changed intervention {profile}")


def brief(row):
  gap = row["scene"] == "gap"
  return dict(passed=int(row["passed"]), completed=int(row["completed"]), fall=int(row["fall"]),
              stop_ms=row["stop_at_ms"], sim_s=row["sim_s"], x_m=row["end_x_m"],
              max_abs_y_m=row["max_lateral_m"], mean_vx=row["mean_vx_after_1s"],
              wall="+".join(row["wall_contact_feet"]) if gap else "",
              pit="+".join(row["pit_contact_feet"]) if gap else "",
              clean_pass=int(row["passed"] and not row["wall_contact_feet"] and
                             not row["pit_contact_feet"]) if gap else None,
              termination="+".join(row.get("failure_reasons", [])),
              late_ticks=row["late_by_period_ticks"], csv_sha256=row["csv_sha256"])


def audit(root):
  def read(path):
    return json.loads((root / path).read_bytes())

  def entry(group, index, mode, folder, row, speed, width=0., offset=0.):
    if sha(root / folder / row["csv"]) != row["csv_sha256"]:
      raise ValueError(f"Changed {row['csv']}")
    return dict(group=group, case=index, controller=mode, model=row["model"], scene=row["scene"],
                profile=row["profile"], seed=row["seed"], vx=speed, gap1_m=width or None,
                gap_offset_m=offset if width else None, **brief(row))

  candidate = read("candidate/summary.json")
  seeds = candidate["seeds"]
  scored = set(acceptance_keys("flat", seeds)) | set(acceptance_keys("gap", seeds))
  deterministic_gap = {k for k in scored if k[1] == "gap" and not PROFILES[k[2]].async_clock}
  order = {key(r): i for i, r in enumerate(candidate["episodes"])}
  if seeds != [11, 29, 47] or len(order) != 107 or not scored <= order.keys():
    raise ValueError("Incomplete 107-case matrix")
  for scene in ("flat", "gap"):
    check(root / "models", root / "candidate/summary.json", scene)
  rows = []
  prefixes = {}
  for folder, mode in [("candidate", "terrain"), ("baseline", "reference"),
                       ("odometry", "odometry"), ("transport", "terrain")]:
    path = folder + "/summary.json"
    report = read(path)
    compatible(candidate, report, mode)
    seen = {key(row) for row in report["episodes"]}
    if folder == "transport":
      expected = {(m, scene, p, s) for m in candidate["models"] for scene in ("flat", "gap")
                  for p in ("motor4", "burst", "jitter", "expired_source", "stale_command")
                  if scene == "flat" or p in ("motor4", "burst", "jitter")
                  for s in (seeds if p == "jitter" else seeds[:1])}
      motor = read("transport/motor_verification.json")
      if (not motor["passed"] or len(motor["traces"]) != 20 or
          motor["report_sha256"] != sha(root / path)):
        raise ValueError("Transport replay incomplete")
    else:
      expected = deterministic_gap if folder == "odometry" else set(order)
    if len(seen) != len(report["episodes"]) or seen != expected:
      raise ValueError(f"Missing or duplicate cases for {folder}")
    if mode == "terrain":
      replay = read(folder + "/stride_replay.json")
      if (not replay["passed"] or replay["summary_sha256"] != sha(root / path)
          or replay["traces"] != (22 if folder == "candidate" else 20)):
        raise ValueError(f"Incomplete stride replay for {folder}")
    for i, row in enumerate(report["episodes"]):
      k = key(row)
      if folder == "transport":
        group = "link" if row["scene"] == "flat" or k[0] == "perceptive.onnx" else "link_control"
      else:
        i = order[k]
        group = "standard" if k in scored else "control"
        prefixes[mode, k] = row["csv_sha256"]
        if row["scene_file"] != candidate["episodes"][i]["scene_file"]:
          raise ValueError(f"Unmatched scene for {k}")
      rows.append(entry(group, i, mode, folder, row, report["commands"][k[1]]["cmd"][0],
                        .26 if k[1] == "gap" else 0.))

  paired = read("paired/pairs.json")
  if (not paired["complete"] or paired["protocol_sha256"] != sha(Path(__file__).with_name("paired_stress.py"))
      or paired["controller_flags"] != {k: list(v) for k, v in CONTROLLERS.items()}
      or any(paired[k] != candidate[k] for k in ("ort", "mujoco"))
      or any(paired["binary_sha256"][k] != candidate["binary_sha256"][k]
             for k in ("g1_cpp_sim", "libg1_controller.so"))
      or any(paired["models"][Path(k).stem] != v["sha256"] for k, v in candidate["models"].items())):
    raise ValueError("Unmatched holdout inputs")
  for i, (case, pair) in enumerate(zip(cases(), paired["pairs"], strict=True)):
    model, scene, width, offset, vx, label, params, seed = case
    if (pair["index"], pair["model"], pair["scene"], pair["width"], pair["offset"],
        pair["speed"], pair["label"], pair["params"], pair["seed"]) != (
        i, model, scene, width, offset, vx, label, asdict(params), seed):
      raise ValueError(f"Unmatched case {i}")
    for mode in (CONTROLLERS if scene == "gap" else ("reference", "terrain")):
      row = pair[mode]
      if (key(row) != (model+".onnx", scene, label, seed) or
          row["scene_file"] != f"width{width}_offset{offset}.mjb"):
        raise ValueError(f"Unexpected intervention in case {i}")
      rows.append(entry("holdout", i, mode, "paired", row, vx, width, offset))

  extended = read("drift/summary.json")
  drift_keys = {(mode, key(r)) for mode in ("reference", "terrain") for r in candidate["episodes"]
                if r["scene"] == "flat" and r["profile"] in ("imu", "lag64", "bias", "combined")}
  for item in extended:
    mode = item["controller"]
    row = {**item, **item["windows"]["30"], "scene": "flat"}
    k = key(row)
    if (mode, k) not in drift_keys or item["prefix_sha256"] != prefixes[mode, k]:
      raise ValueError("Unexpected drift test or changed prefix")
    drift_keys.remove((mode, k))
    rows.append(dict(entry("drift", order[k], mode, "drift", row, .75),
                     first_outside_s=item["first_outside_s"], passed_12s=int(item["windows"]["12"]["passed"])))
  if drift_keys:
    raise ValueError("Missing drift tests")
  return sorted(rows, key=lambda r: (r["group"], r["case"], r["controller"]))


def audit_gyro(root, validation):
  folder = root / ("gyro_validation" if validation else "gyro")
  manifest = json.loads((folder / "manifest.json").read_bytes())
  records = folder / "results.csv"
  if (sha(records) != manifest["results_sha256"] or
      sha(root / "candidate/summary.json") != manifest["candidate_sha256"] or
      manifest["controller"] != list(CONTROLLERS["terrain"])):
    raise ValueError("Calibration evidence changed")
  cases = gyro_probe.validation_cases() if validation else gyro_probe.cases()
  methods = (0, 1, 2) if validation else (0, 1)
  expected = {(m, seed, z, int(noise), cal) for m, seed, z, noise in cases for cal in methods}
  with records.open(encoding="utf-8") as f:
    results = list(csv.DictReader(f))
  for r in results:
    model, seed, z = r["model"], int(r["seed"]), float(r["injected_z"])
    cal = int(r["calibrated"])
    k = model, seed, z, int(r["noise"]), cal
    if k not in expected or sha(folder / f"{model}_{seed}_{z}_{cal}.csv") != r["csv_sha256"]:
      raise ValueError(f"Unexpected calibration result {k}")
    expected.remove(k)
  if expected:
    raise ValueError("Missing calibration group")
  for method in methods:
    group = [r for r in results if int(r["calibrated"]) == method]
    print(folder.name, method, f"{sum(int(r['passed']) for r in group)}/{len(group)}")


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--root", type=Path, required=True)
  parser.add_argument("--output", type=Path, required=True)
  args = parser.parse_args()
  rows = audit(args.root)
  for validation in (False, True):
    audit_gyro(args.root, validation)
  with args.output.open("x", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=[*rows[0], "first_outside_s", "passed_12s"], lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
  counts = Counter((r["group"], r["scene"], r["controller"]) for r in rows)
  for k, n in sorted(counts.items()):
    group = [r for r in rows if (r["group"], r["scene"], r["controller"]) == k]
    print(*k, f"{sum(r['passed'] for r in group)}/{n}", "falls", sum(r["fall"] for r in group),
          "clean", sum(r["clean_pass"] for r in group) if k[1] == "gap" else "-")


if __name__ == "__main__":
  main()
