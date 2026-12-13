"""Frozen 39-case G1 foothold evaluation. Append named actors or verify the logs read-only."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

from tools import eval_adaptation as prior, eval_ascent, recheck_adaptation as audit, servo_stress, stairs
from tools.eval_ascent import check, dump, metadata, score
from tools.servo_stress import require
from tools.stairs import sha

SOURCE = Path("runs/g1_adaptation/eval")
SOURCE_SHA = "71b17fc0b9474042199c46a4698cf102ba51aad006e8722b13542dc0cd0555d1"
BASES = {"base_s1": "robust_s1", "base_s2": "robust_s2"}
ACTORS = {f"{kind}_s{seed}" for seed in (1, 2) for kind in ("base", "control", "contact")}
MAIN = ("clean", "fixed", "combined")
PINNED = {k: v for k, v in prior.PINNED.items() if k != prior.WAITS.name}
NEW_GAPS = ((190, -145, 77), (207, 75, 83), (230, -35, 77), (252, 135, 83), (285, -85, 77))


def matrix():
  cases = [dict(c, split="regression") for c in prior.matrix() if c["profile"] in MAIN and
           (c["scene"] != "stairs" or (c["approach_cm"], c["speed_cm_s"]) == (89, 61))]

  def add(scene, course, v, seconds, seed, **geometry):
    for profile in MAIN:
      link = prior.align.PROFILES["clean"] if profile == "clean" else prior.align.FIXED
      flags = link.flags(seed)
      if profile == "combined":
        flags = servo_stress.command_flags(dict(flags=flags), "combined")
      if scene == "gap":
        flags += ["--feedback", "--masked-scan"]
      cases.append(dict(case=f"{course}_v{v}_{profile}", scene=scene, course=course, speed_cm_s=v,
                        duration_s=seconds, profile=profile, seed=seed, flags=flags, split="new", **geometry))

  for i, (w, x, v) in enumerate(NEW_GAPS):
    add("gap", f"gap{w}_offset{x}", v, 7, 93701+i, width_mm=w, offset_mm=x)
  for i, h in enumerate((5, 8)):
    duration = math.ceil(10 * (110 + stairs.RISERS * 32 + 90) / 55 + 5) / 10
    add("stairs", f"h{h}_x110_w32", 55, duration, 93706+i, height_cm=h, approach_cm=110, tread_cm=32)
  return cases


def aggregate(rows, cases):
  stats, paired = prior.aggregate(rows, cases)
  for split in ("regression", "new"):
    part = [c for c in cases if c["scene"] == "gap" and c["split"] == split]
    ids = {c["case"] for c in part}
    substats, subpairs = prior.aggregate([r for r in rows if r["case"] in ids], part)
    for dest, source in ((stats, substats), (paired, subpairs)):
      for actor, groups in source.items():
        for name, metrics in groups.items():
          if name.startswith("gap"):
            dest[actor][f"gap_{split}" + name[3:]] = metrics
  return stats, paired


def validate_geometry(case, gaps):
  if case["scene"] != "gap":
    require(not gaps, "Unexpected gaps")
    return
  w, x = case["width_mm"], 1100 + case["offset_mm"]
  expected = (x, x+w, x+w+1400, x+2*w+1440)
  require(len(gaps) == 2 and all(len(g) == 2 for g in gaps) and
          all(abs(1000*a-b) < 1e-6 for a, b in zip((*gaps[0], *gaps[1]), expected)), "Wrong gap geometry")


def source_data(cases):
  check(SOURCE/"matrix.json", audit.MATRIX)
  check(SOURCE/"summary.json", SOURCE_SHA)
  doc = json.loads((SOURCE/"matrix.json").read_bytes())
  summary = json.loads((SOURCE/"summary.json").read_bytes())
  originals = {c["case"]: c for c in doc["protocol"]["cases"]}
  refs = {(r["actor"], r["case"]): r for r in summary["episodes"]}
  for c in cases:
    if c["split"] == "regression":
      require(c == dict(originals[c["case"]], split="regression"), "Changed regression case")
  return doc["scenes"], summary["models"], refs


def freeze(build, out, old_scenes, *, verify=False):
  import mujoco
  import onnxruntime as ort

  if build is not None:
    for name, digest in PINNED.items():
      check(build/name, digest)
  scripts = [Path(__file__), Path("mujoco_deploy_utils.py"), *(Path(m.__file__) for m in
             (prior, audit, prior.align, eval_ascent, stairs, prior.replay_waits, servo_stress,
              prior.align.run_sil, prior.align.gap_diagnostics))]
  cases = matrix()
  protocol = dict(schema=1, physics_hz=500, policy_hz=50, pelvis_m=.73, mujoco=mujoco.__version__,
                  ort=ort.__version__, hashes={**PINNED, **{p.name: sha(p) for p in scripts}},
                  primary=list(MAIN), supplementary=[], cases=cases,
                  prior_matrix_sha256=audit.MATRIX, prior_summary_sha256=SOURCE_SHA, bases=BASES)
  courses = {c["course"]: c for c in cases}
  manifest = out/"matrix.json"
  if verify or manifest.exists():
    doc = json.loads(manifest.read_bytes())
    require(doc["protocol"] == protocol and doc["scenes"].keys() == courses.keys(), "Changed protocol")
    for key, c in courses.items():
      info = doc["scenes"][key]
      check(out/f"{key}.mjb", info["sha256"])
      validate_geometry(c, info["gaps_m"])
      if c["split"] == "regression":
        require(info == old_scenes[key], "Changed regression scene")
    return doc

  from mujoco_deploy_utils import build_deploy_scene
  require(not any(out.iterdir()), "Use an empty output folder")
  scenes = {}
  with tempfile.TemporaryDirectory(dir=out) as tmp:
    for key, c in courses.items():
      path = Path(tmp)/f"{key}.mjb"
      gaps = []
      if c["split"] == "regression":
        shutil.copyfile(SOURCE/path.name, path)
        check(path, old_scenes[key]["sha256"])
        gaps = old_scenes[key]["gaps_m"]
      elif c["scene"] == "stairs":
        stairs.make_scene(path, c["approach_cm"]/100, c["tread_cm"]/100, c["height_cm"]/100)
      else:
        model = build_deploy_scene("gap_28cm", c["width_mm"]/1000, gap_offset=c["offset_mm"]/1000)
        gaps = prior.align.gaps_from_model(model)
        mujoco.mj_saveModel(model, str(path), None)
      validate_geometry(c, gaps)
      scenes[key] = dict(sha256=sha(path), gaps_m=gaps)
    for path in Path(tmp).glob("*.mjb"):
      path.rename(out/path.name)
  doc = dict(protocol=protocol, scenes=scenes)
  dump(manifest, doc)
  return doc


def simulate(build, root, model, meta, c, csv, servo):
  cmd = [build/"g1_cpp_sim", root/(c["course"]+".mjb"), model, meta, str(c["duration_s"]),
         str(c["speed_cm_s"]/100), "0", "0", "0.73", csv, *c["flags"], "--servo-report", servo]
  proc = subprocess.run(cmd, capture_output=True, text=True)
  if proc.returncode:
    raise RuntimeError(f"{model}/{c['case']}: {proc.stderr}")
  return proc.stdout.strip()


def measure(name, c, csv, servo, scenes, refs, cpp, *, verify):
  metrics = score(csv, c, scenes[c["course"]]["gaps_m"])
  ticks = (audit.clocks if verify else prior.timing)(csv, c["profile"], None)
  stats = json.loads(servo.read_bytes())
  servo_stress.check_servo(stats, prior.ACTIVE.get(c["profile"], "baseline"), ticks["ticks"], metrics["stop"])
  row = {**c, **metrics, **ticks, "actor": name, "cpp": cpp, "servo": stats,
         "csv": f"{name}/{csv.name}", "csv_sha256": sha(csv),
         "servo_file": f"{name}/{servo.name}", "servo_sha256": sha(servo)}
  if name in BASES and c["split"] == "regression":
    old = refs[BASES[name], c["case"]]
    for path, key in (("csv", "csv_sha256"), ("servo_file", "servo_sha256")):
      check(SOURCE/old[path], old[key])
      require(row[key] == old[key], f"Regression mismatch: {name}/{c['case']} {key}")
      row["prior_"+key] = old[key]
  return row


def validate_report(root, report, cases, old_models, full):
  models = report["models"]
  require(report["complete"] and report["matrix_sha256"] == sha(root/"matrix.json"), "Incomplete evaluation")
  require(models and set(models) <= ACTORS and (not full or set(models) == ACTORS), "Unexpected set of models")
  audit.check_order(report["episodes"], models, cases)
  require(len({m["meta_sha256"] for m in models.values()}) == 1, "Control metadata differs")
  for name, record in models.items():
    model = root/record["relative_path"]
    if name in BASES:
      require(record["sha256"] == old_models[BASES[name]]["sha256"], "Incorrect starting model")
    check(model, record["sha256"])
    check(root/name/"meta.txt", record["meta_sha256"])
    require(metadata(model) == (root/name/"meta.txt").read_bytes(), "Metadata differs from ONNX")
  count = sum(c["split"] == "regression" for c in cases) * len(models.keys() & BASES.keys())
  require(report["regression_matches"] == count, "Missing regression comparisons")
  require(aggregate(report["episodes"], cases) == (report["stats"], report["paired"]), "Changed totals")


def run(build, out, models, jobs):
  require(models and set(models) <= ACTORS, "Unknown actor")
  cases = matrix()
  old_scenes, old_models, refs = source_data(cases)
  out.mkdir(exist_ok=True, parents=True)
  doc = freeze(build, out, old_scenes)
  dest = out/"summary.json"
  digest = sha(out/"matrix.json")
  report = dict(complete=False, matrix_sha256=digest, models={}, episodes=[])
  if dest.exists():
    report = json.loads(dest.read_bytes())
    validate_report(out, report, cases, old_models, False)
    for r in report["episodes"]:
      check(out/r["csv"], r["csv_sha256"])
      check(out/r["servo_file"], r["servo_sha256"])
  for name, model in models.items():
    if name in report["models"]:
      check(model, report["models"][name]["sha256"])
      continue
    if name in BASES:
      check(model, old_models[BASES[name]]["sha256"])
    require(not (out/name).exists(), f"Untracked output: {name}")
    before = sha(model)
    with tempfile.TemporaryDirectory(dir=out) as tmp:
      folder = Path(tmp)/name
      folder.mkdir()
      meta = folder/"meta.txt"
      meta.write_bytes(metadata(model))
      meta_hash = sha(meta)
      require(all(m["meta_sha256"] == meta_hash for m in report["models"].values()), "Control metadata changed")

      def episode(c):
        csv, servo = folder/(c["case"]+".csv"), folder/(c["case"]+".servo.json")
        cpp = simulate(build, out, model, meta, c, csv, servo)
        return measure(name, c, csv, servo, doc["scenes"], refs, cpp, verify=False)

      with ThreadPoolExecutor(max_workers=jobs) as pool:
        rows = list(pool.map(episode, cases))
      check(model, before)
      check(meta, meta_hash)
      check(out/"matrix.json", digest)
      report["models"][name] = dict(path=str(model), relative_path=os.path.relpath(model, out),
                                    sha256=before, meta_sha256=meta_hash)
      report["episodes"].extend(rows)
      report["regression_matches"] = sum("prior_csv_sha256" in r for r in report["episodes"])
      report["stats"], report["paired"] = aggregate(report["episodes"], cases)
      report["complete"] = True
      folder.rename(out/name)
      dump(dest, report)
      print(name, {k: report["stats"][name][k]["passed"] for k in
                   ("main", "stairs", "flat", "gap", "gap_regression", "gap_new")}, flush=True)


def recheck(root, build, jobs, rerun, full):
  """Read-only recomputation. Native replays, if requested, use a separate temporary directory."""
  cases = matrix()
  old_scenes, old_models, refs = source_data(cases)
  doc = freeze(build if rerun else None, root, old_scenes, verify=True)
  data = (root/"summary.json").read_bytes()
  report = json.loads(data)
  validate_report(root, report, cases, old_models, full)
  indexed = {c["case"]: c for c in cases}

  def one(row):
    c, name = indexed[row["case"]], row["actor"]
    csv, servo = root/name/(c["case"]+".csv"), root/name/(c["case"]+".servo.json")
    verified = measure(name, c, csv, servo, doc["scenes"], refs, row["cpp"], verify=True)
    require(row == verified, f"Changed raw files, score or metadata: {name}/{c['case']}")
    if rerun:
      with tempfile.TemporaryDirectory() as tmp:
        log, report_file = Path(tmp)/"run.csv", Path(tmp)/"run.json"
        model = root/report["models"][name]["relative_path"]
        cpp = simulate(build, root, model, root/name/"meta.txt", c, log, report_file)
        check(log, verified["csv_sha256"])
        check(report_file, verified["servo_sha256"])
        require(cpp == row["cpp"], "Changed C++ result")
    return verified

  with ThreadPoolExecutor(max_workers=jobs) as pool:
    checked = list(pool.map(one, report["episodes"]))
  return dict(actors=list(report["models"]), episodes=len(checked), ticks=sum(r["ticks"] for r in checked),
              regression_matches=report["regression_matches"], native_regenerated=rerun,
              summary_sha256=hashlib.sha256(data).hexdigest())


if __name__ == "__main__":
  os.environ["CUDA_VISIBLE_DEVICES"] = ""
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument("--build-dir", type=Path, default=Path("/tmp/g1_servo_sil"))
  p.add_argument("--output-dir", "--root", type=Path, default=Path("runs/g1_foothold/eval"))
  p.add_argument("--jobs", type=int, choices=(1, 2, 3), default=3)
  mode = p.add_mutually_exclusive_group(required=True)
  mode.add_argument("--verify", action="store_true")
  mode.add_argument("--model", action="append")
  p.add_argument("--full", action="store_true", help="Require all six actors when verifying.")
  p.add_argument("--rerun", action="store_true", help="Also rerun C++ in temporary folders when verifying.")
  args = p.parse_args()
  if args.verify:
    print(json.dumps(recheck(args.output_dir, args.build_dir, args.jobs, args.rerun, args.full)))
  elif args.full or args.rerun:
    p.error("--full and --rerun require --verify")
  else:
    run(args.build_dir, args.output_dir, prior.align.parse_models(args.model), args.jobs)
