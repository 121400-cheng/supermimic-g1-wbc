"""Frozen, simulated 2 ms timing regression. Append --model NAME=PATH pairs."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace
import itertools
import json
import math
import os
from pathlib import Path
import re
import subprocess
import tempfile

import numpy as np

from cpp_deploy import gap_diagnostics, run_sil
from tools import eval_ascent, stairs
from tools.paired_stress import gaps_from_model

FIXED = run_sil.Profile(sensor_ms=8, actuator_ms=8)
PROFILES = {
  "clean": run_sil.Profile(), "fixed": FIXED, "jitter": replace(FIXED, jitter_ms=4),
  "burst": replace(FIXED, drop_at_ms=1200, drop_ms=16), "noise": replace(FIXED, noise=True),
  "hold": replace(FIXED, scan_period_ms=40), "motor": replace(FIXED, motor_tau_ms=4),
  "bias": replace(FIXED, bias=True),
}
sha = stairs.sha


def matrix():
  cases = []

  def add(scene, course, speed, seconds, seed, names, **geometry):
    for key in names:
      p = PROFILES[key]
      flags = p.flags(seed)
      if scene != "stairs":
        flags += ["--feedback", "--masked-scan"]
      cases.append(dict(case=f"{course}_v{speed}_{key}", scene=scene, course=course,
                        speed_cm_s=speed, duration_s=seconds, profile=key, seed=seed, flags=flags, **geometry))

  for i, (h, x, v) in enumerate(itertools.product((5, 8), (93, 117), (51, 59))):
    seconds = math.ceil(10 * (x + stairs.RISERS * 34 + 90) / v + 5) / 10
    names = PROFILES if (x, v) in ((93, 51), (117, 59)) else ("clean", "fixed", "jitter")
    add("stairs", f"h{h}_x{x}_w34", v, seconds, 83101 + i, names,
        height_cm=h, approach_cm=x, tread_cm=34)
  add("flat", "flat", 75, 6, 83111, PROFILES)
  add("gap", "gap230_offset65", 80, 7, 83113, PROFILES, width_mm=230, offset_mm=65)
  return cases


def freeze(build, out):
  import mujoco
  import onnxruntime as ort
  files = [Path(__file__), Path(eval_ascent.__file__), Path(stairs.__file__), Path(run_sil.__file__),
           Path(gap_diagnostics.__file__), build / "g1_cpp_sim", build / "libg1_controller.so"]
  cases = matrix()
  protocol = dict(schema=1, physics_hz=500, policy_hz=50, pelvis_m=.73, mujoco=mujoco.__version__,
                  ort=ort.__version__, hashes={p.name: sha(p) for p in files}, cases=cases,
                  profiles={k: asdict(v) for k, v in PROFILES.items()})
  path = out / "matrix.json"
  courses = {c["course"]: c for c in cases}
  if path.exists():
    doc = json.loads(path.read_bytes())
    if doc["protocol"] != protocol or doc["scenes"].keys() != courses.keys():
      raise ValueError("Changed protocol, C++ build or scoring code")
    for key, scene in doc["scenes"].items():
      eval_ascent.check(out / f"{key}.mjb", scene["sha256"])
    return doc
  if any(out.iterdir()):
    raise FileExistsError("Use an empty folder for a new matrix")
  from mujoco_deploy_utils import build_deploy_scene
  scenes = {}
  with tempfile.TemporaryDirectory(dir=out) as tmp:
    for key, case in courses.items():
      file = Path(tmp) / f"{key}.mjb"
      gaps = []
      if case["scene"] == "stairs":
        stairs.make_scene(file, case["approach_cm"]/100, case["tread_cm"]/100, case["height_cm"]/100)
      else:
        if case["scene"] == "gap":
          m = build_deploy_scene("gap_28cm", case["width_mm"]/1000, gap_offset=case["offset_mm"]/1000)
          gaps = gaps_from_model(m)
        else:
          m = build_deploy_scene("flat")
        mujoco.mj_saveModel(m, str(file), None)
      scenes[key] = dict(sha256=sha(file), gaps_m=gaps)
    for file in Path(tmp).glob("*.mjb"):
      file.rename(out / file.name)
  doc = dict(protocol=protocol, scenes=scenes)
  eval_ascent.dump(path, doc)
  return doc


def timing(data, profile):
  # Ages are recorded before integration. The post-step t column starts at 2 ms.
  k = np.arange(len(data["policy_seq"]))
  valid = data["stop"] == 0
  packet = data["packet_seq"]
  applied = data["applied_seq"]
  live = valid & (packet > 0)
  if (not len(k) or (np.diff(packet) < 0).any() or (np.diff(applied) < 0).any()
      or (packet > k+1).any() or (packet < 0).any() or not np.array_equal(packet, np.floor(packet))):
    raise ValueError("Invalid command sequence")
  stamp = np.maximum(0, k // 10 * 20000 - profile.sensor_ms * 1000)
  sent = np.maximum(0, packet.astype(int) - 1)
  expected = {
    "policy_seq": k // 10 + 1,
    "sensor_age_us": np.minimum(k * 2000, profile.sensor_ms * 1000),
    "scan_age_us": (k * 2000) % (profile.scan_period_ms * 1000),
    "action_age_us": k * 2000 - stamp,
    "applied_seq": np.where(live, sent // 10 + 1, 0),
    "applied_age_us": np.where(live, k * 2000 - stamp[sent], 0),
    "send_age_us": (k - sent) * 2000,
    "dropped": np.clip(k - profile.drop_at_ms // 2 + 1, 0, profile.drop_ms // 2),
  }
  for key, exp in expected.items():
    if not np.array_equal(data[key][valid], exp[valid]):
      raise ValueError(f"Inconsistent timing for {key}")
  result = {"dropped": int(data["dropped"][-1]), "rejected": int(data["rejected"][-1])}
  for name in ("sensor", "scan", "action", "applied", "send"):
    mask = live if name in ("applied", "send") else valid
    values = data[name + "_age_us"][mask] / 1000
    result[name + "_ms"] = (dict(mean=float(values.mean()), p95=float(np.percentile(values, 95)),
                                max=float(values.max())) if len(values) else None)
  return result


def read_timing(csv, profile):
  keys = ("policy_seq", "packet_seq", "applied_seq", "sensor_age_us", "scan_age_us", "action_age_us",
          "applied_age_us", "send_age_us", "dropped", "rejected", "stop")
  with csv.open() as f:
    names = next(f).strip().split(",")
    rows = np.loadtxt(f, delimiter=",", ndmin=2, usecols=[names.index(k) for k in keys])
  if not np.isfinite(rows).all():
    raise ValueError("Non-finite telemetry")
  return timing(dict(zip(keys, rows.T)), profile)


def aggregate(rows, cases):
  expected = {c["case"] for c in cases}
  actors = {}
  for r in rows:
    group = actors.setdefault(r["actor"], {})
    if r["case"] in group:
      raise ValueError("Duplicate case")
    group[r["case"]] = r
  strata = {}
  for c in cases:
    keys = [c["scene"], f"{c['scene']}_{c['profile']}"]
    if c["scene"] == "stairs":
      keys += [f"stairs_{c['height_cm']}cm", f"stairs_{c['height_cm']}cm_{c['profile']}"]
    for key in keys:
      strata.setdefault(key, []).append(c["case"])
  stats, paired = {}, {}
  for name, by_id in actors.items():
    if by_id.keys() != expected:
      raise ValueError("Incomplete episode set")
    stats[name] = {}
    for key, ids in strata.items():
      cols = ["passed", "fall", "stop"]
      if key.startswith("stairs"):
        cols += ["both_first", "both_summit"]
      elif key.startswith("gap"):
        cols += ["clean_pass", "wall", "pit"]
      lateral = [by_id[i]["max_lateral_m"] for i in ids]
      stats[name][key] = dict(count=len(ids), mean_max_lateral_m=sum(lateral)/len(ids),
                              worst_lateral_m=max(lateral), **{k: sum(by_id[i][k] for i in ids) for k in cols})
      for prefix in ("baseline_", "control_"):
        ref = prefix + name.rsplit("_", 1)[-1]
        if ref in actors and ref != name and not name.startswith("baseline_"):
          pair = paired.setdefault(f"{name}_vs_{ref}", {})
          pair[key] = {k: dict(gained=[i for i in ids if by_id[i][k] and not actors[ref][i][k]],
                               lost=[i for i in ids if actors[ref][i][k] and not by_id[i][k]]) for k in cols}
  return stats, paired


def parse_models(entries):
  models = {}
  for entry in entries:
    name, _, path = entry.partition("=")
    if not re.fullmatch("[a-zA-Z0-9][a-zA-Z0-9_-]*", name) or not path or name in models:
      raise ValueError("Use distinct --model NAME=PATH entries")
    models[name] = Path(path)
  return models


def run(build, out, models, jobs):
  out.mkdir(parents=True, exist_ok=True)
  doc = freeze(build, out)
  matrix_hash = sha(out / "matrix.json")
  cases = doc["protocol"]["cases"]
  dest = out / "summary.json"
  report = dict(complete=False, matrix_sha256=matrix_hash, models={}, episodes=[])
  if dest.exists():
    report = json.loads(dest.read_bytes())
    if (not report["complete"] or report["matrix_sha256"] != matrix_hash or
        report["models"].keys() != {r["actor"] for r in report["episodes"]}):
      raise ValueError("Invalid previous evaluation")
    for name, old in report["models"].items():
      eval_ascent.check(out / old["relative_path"], old["sha256"])
      eval_ascent.check(out / name / "meta.txt", old["meta_sha256"])
    for row in report["episodes"]:
      eval_ascent.check(out / row["csv"], row["csv_sha256"])
    aggregate(report["episodes"], cases)
  for name, model in models.items():
    if name in report["models"]:
      eval_ascent.check(model, report["models"][name]["sha256"])
  for name, model in models.items():
    if name in report["models"]:
      continue
    if (out / name).exists():
      raise FileExistsError(f"Untracked actor {name}")
    before = sha(model)
    metadata = eval_ascent.metadata(model)
    with tempfile.TemporaryDirectory(dir=out) as tmp:
      folder = Path(tmp) / name
      folder.mkdir()
      meta = folder / "meta.txt"
      meta.write_bytes(metadata)
      meta_hash = sha(meta)
      if any(m["meta_sha256"] != meta_hash for m in report["models"].values()):
        raise ValueError("Inconsistent model control metadata")

      def episode(c):
        csv = folder / (c["case"] + ".csv")
        cmd = [build / "g1_cpp_sim", out / (c["course"] + ".mjb"), model, meta,
               str(c["duration_s"]), str(c["speed_cm_s"]/100), "0", "0", "0.73", csv, *c["flags"]]
        result = subprocess.run(cmd, text=True, capture_output=True)
        if result.returncode:
          raise RuntimeError(f"{name}/{c['case']}: {result.stderr}")
        score = eval_ascent.score(csv, c, doc["scenes"][c["course"]]["gaps_m"])
        ages = read_timing(csv, PROFILES[c["profile"]])
        return dict(**c, **score, actor=name, timing=ages, csv=f"{name}/{csv.name}",
                    csv_sha256=sha(csv), cpp=result.stdout.strip())

      with ThreadPoolExecutor(max_workers=jobs) as pool:
        rows = list(pool.map(episode, cases))
      eval_ascent.check(model, before)
      eval_ascent.check(meta, meta_hash)
      eval_ascent.check(out / "matrix.json", matrix_hash)
      report["models"][name] = dict(path=str(model), relative_path=os.path.relpath(model, out),
                                    sha256=before, meta_sha256=meta_hash)
      report["episodes"].extend(rows)
      report["stats"], report["paired"] = aggregate(report["episodes"], cases)
      report["complete"] = True
      folder.rename(out / name)
      eval_ascent.dump(dest, report)
      print(name, {s: report["stats"][name][s] for s in ("stairs", "flat", "gap")}, flush=True)


if __name__ == "__main__":
  os.environ["CUDA_VISIBLE_DEVICES"] = ""
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument("--build-dir", required=True, type=Path)
  p.add_argument("--output-dir", required=True, type=Path)
  p.add_argument("--model", required=True, action="append")
  p.add_argument("--jobs", type=int, choices=range(1, 5), default=3)
  args = p.parse_args()
  run(args.build_dir, args.output_dir, parse_models(args.model), args.jobs)
