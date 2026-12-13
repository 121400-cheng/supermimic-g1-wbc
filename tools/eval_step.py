"""Offline G1 landing-target comparison. Append complete 55-case actors or audit read-only."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import math
import os
from pathlib import Path
import shutil
import tempfile

from tools import eval_stride as stride
from tools.eval_ascent import check, dump, metadata
from tools.servo_stress import require
from tools.stairs import sha

SOURCE = Path("runs/g1_stride/eval")
SOURCE_MATRIX = "8a8b9a81f497a8e9390db079e9ff1a9ea3b25a2a0b1227047d5e0a091c0a6a96"
SOURCE_SUMMARY = "09918cd30861ac45798ba71548ef8d4ed64f04b70b280383a9d2d323c13e9f96"
BASES = {f"base_s{i}": f"default_s{i}" for i in (1, 2)}
# The stride aggregator uses an ordered list of role names. Only its grouping and
# pair ordering depend on these labels; never substitute models or log paths.
SLOTS = {**BASES, **{f"lift_s{i}": f"route_s{i}" for i in (1, 2)},
         **{f"step_s{i}": f"plan_s{i}" for i in (1, 2)}}
ACTORS = set(SLOTS)
GAPS = ((193, -92, 76), (212, 148, 84), (237, -9, 81), (257, 63, 78), (283, -163, 84))


def matrix():
  previous = stride.matrix()
  cases = [c for c in previous if c["split"] == "regression"]
  templates = {(c["scene"], c["profile"]): c for c in cases}
  old_courses = {c["course"] for c in previous}

  def add(scene, key, speed, duration, seed, **geometry):
    require(key not in old_courses, "Holdout course already used")
    for link in ("clean", "combined"):
      spec = templates[scene, link]
      flags = spec["flags"].copy()
      flags[flags.index("--seed")+1] = str(seed)
      cases.append(dict(spec, case=f"{key}_v{speed}_{link}", course=key, speed_cm_s=speed,
                        duration_s=duration, seed=seed, flags=flags, split="holdout", **geometry))

  for i, (w, x, speed) in enumerate(GAPS):
    add("gap", f"gap{w}_offset{x}", speed, 7, 98801+i, width_mm=w, offset_mm=x)
  for i, h in enumerate((5, 8)):
    duration = math.ceil(10 * (114 + stride.old.stairs.RISERS*35 + 90) / 56 + 5) / 10
    add("stairs", f"h{h}_x114_w35", 56, duration, 98806+i, height_cm=h, approach_cm=114, tread_cm=35)
  add("flat", "flat_step", 72, 6, 98808)
  return cases


def aggregate(rows, cases):
  require(all(r["actor"] in ACTORS for r in rows), "Unknown actor")
  stats, paired = stride.aggregate([dict(r, actor=SLOTS[r["actor"]]) for r in rows], cases)
  names = {v: k for k, v in SLOTS.items()}
  return ({names[k]: v for k, v in stats.items()},
          {"_vs_".join(names[n] for n in k.split("_vs_")): v for k, v in paired.items()})


def sources():
  check(SOURCE/"matrix.json", SOURCE_MATRIX)
  check(SOURCE/"summary.json", SOURCE_SUMMARY)
  doc = json.loads((SOURCE/"matrix.json").read_bytes())
  prior = json.loads((SOURCE/"summary.json").read_bytes())
  require(prior["complete"] and prior["matrix_sha256"] == SOURCE_MATRIX and
          doc["protocol"]["cases"] == stride.matrix(), "Invalid reference study")
  models = {actor: prior["models"][origin]["sha256"] for actor, origin in BASES.items()}
  refs = {(r["actor"], r["case"]): r for r in prior["episodes"]
          if r["actor"] in BASES.values() and r["split"] == "regression"}
  require(len(refs) == 78, "Missing reference trajectories")
  return doc, models, refs


def new_scene(path, c):
  import mujoco
  from mujoco_deploy_utils import build_deploy_scene
  if c["scene"] == "stairs":
    stride.old.stairs.make_scene(path, c["approach_cm"]/100, c["tread_cm"]/100, c["height_cm"]/100)
    return []
  is_gap = c["scene"] == "gap"
  model = (build_deploy_scene("gap_28cm", c["width_mm"]/1000, gap_offset=c["offset_mm"]/1000)
           if is_gap else build_deploy_scene("flat"))
  mujoco.mj_saveModel(model, str(path), None)
  return stride.paired_stress.gaps_from_model(model) if is_gap else []


def freeze(root, build, previous, verify):
  import mujoco
  import onnxruntime as ort
  prior = previous["protocol"]
  require((prior["mujoco"], prior["ort"]) == (mujoco.__version__, ort.__version__), "Changed runtime")
  for name, digest in prior["hashes"].items():
    if name in stride.old.PINNED:
      if build is not None:
        check(build/name, digest)
    else:
      folder = "cpp_deploy" if name in ("gap_diagnostics.py", "run_sil.py") else "tools"
      check(Path(name) if name == "mujoco_deploy_utils.py" else Path(folder)/name, digest)
  protocol = dict(prior, cases=matrix(), bases=BASES, prior_matrix_sha256=SOURCE_MATRIX,
                  prior_summary_sha256={"base": SOURCE_SUMMARY},
                  hashes={**prior["hashes"], "eval_step.py": sha(Path(__file__))})
  courses = {c["course"]: c for c in protocol["cases"]}
  path = root/"matrix.json"
  if verify or path.exists():
    doc = json.loads(path.read_bytes())
    require(doc["protocol"] == protocol and doc["scenes"].keys() == courses.keys(), "Changed protocol")
    for key, c in courses.items():
      info = doc["scenes"][key]
      check(root/f"{key}.mjb", info["sha256"])
      stride.old.validate_geometry(c, info["gaps_m"])
      if c["split"] == "regression":
        require(info == previous["scenes"][key], "Changed regression geometry")
    return doc
  require(not any(root.iterdir()), "Use an empty output directory")
  scenes = {}
  with tempfile.TemporaryDirectory(dir=root) as tmp:
    for key, c in courses.items():
      dest = Path(tmp)/f"{key}.mjb"
      if c["split"] == "regression":
        scenes[key] = previous["scenes"][key]
        shutil.copyfile(SOURCE/dest.name, dest)
        check(dest, scenes[key]["sha256"])
      else:
        gaps = new_scene(dest, c)
        stride.old.validate_geometry(c, gaps)
        scenes[key] = dict(sha256=sha(dest), gaps_m=gaps)
    for file in Path(tmp).glob("*.mjb"):
      file.rename(root/file.name)
  doc = dict(protocol=protocol, scenes=scenes)
  dump(path, doc)
  return doc


def measure(name, case, csv, servo, scenes, refs, stdout, verify):
  # Use the original default role for the inherited scorer: its old base_* hook
  # belongs to an unrelated adaptation study. Restore this study's own paths below.
  source = BASES.get(name, name)
  row = stride.command_score(stride.old.measure(source, case, csv, servo, scenes, {}, stdout, verify=verify))
  if name in BASES and case["split"] == "regression":
    ref = refs[source, case["case"]]
    for key, digest in (("csv", "csv_sha256"), ("servo_file", "servo_sha256")):
      check(SOURCE/ref[key], ref[digest])
      require(row[digest] == ref[digest], f"Reference mismatch: {name}/{csv.name} {key}")
    require(all(ref[k] == v for k, v in row.items()), f"Changed reference score: {source}/{csv.name}")
    row.update(prior_csv_sha256=ref["csv_sha256"], prior_servo_sha256=ref["servo_sha256"])
  if verify:
    stride.verify_command(csv, row, scenes[case["course"]]["gaps_m"])
  return dict(row, actor=name, csv=f"{name}/{csv.name}", servo_file=f"{name}/{servo.name}")


def evaluate(build, root, jobs, models=None, *, rerun=False, full=False):
  verify = models is None
  require(1 <= jobs <= 3 and (verify or (models and set(models) <= ACTORS)), "Invalid actor or job count")
  previous, expected, refs = sources()
  if not verify:
    root.mkdir(parents=True, exist_ok=True)
  doc = freeze(root, build if rerun or not verify else None, previous, verify)
  cases = doc["protocol"]["cases"]
  digest, dest = sha(root/"matrix.json"), root/"summary.json"
  report = dict(complete=False, matrix_sha256=digest, models={}, episodes=[])
  if verify or dest.exists():
    saved_sha = sha(dest)
    report = json.loads(dest.read_bytes())
    names = set(report["models"])
    require(report["complete"] and report["matrix_sha256"] == digest and names and names <= ACTORS and
            (not full or names == ACTORS), "Incomplete or changed evaluation")
    stride.old.audit.check_order(report["episodes"], names, cases)
    require(report["regression_matches"] == 39*len(names & BASES.keys()), "Missing regression comparisons")
    require(aggregate(report["episodes"], cases) == (report["stats"], report["paired"]), "Incorrect totals")
    for name, info in report["models"].items():
      model = root/info["relative_path"]
      check(model, info["sha256"])
      check(root/name/"meta.txt", info["meta_sha256"])
      require(info["sha256"] == expected.get(name, info["sha256"]) and
              metadata(model) == (root/name/"meta.txt").read_bytes(), "Changed model or metadata")
    require(len({m["meta_sha256"] for m in report["models"].values()}) == 1, "Control metadata differs")
    saved = {(r["actor"], r["case"]): r for r in report["episodes"]}
    if not verify:
      for (actor, key), r in saved.items():
        check(root/actor/(key+".csv"), r["csv_sha256"])
        check(root/actor/(key+".servo.json"), r["servo_sha256"])

  def trial(name, model, folder, c):
    key = c["case"]
    meta, csv, servo = folder/"meta.txt", folder/(key+".csv"), folder/(key+".servo.json")
    stdout = (saved[name, key]["cpp"] if verify else
              stride.old.simulate(build, root, model, meta, c, csv, servo))
    row = measure(name, c, csv, servo, doc["scenes"], refs, stdout, verify)
    if verify:
      require(row == saved[name, key], f"Changed score or file: {row['csv']}")
      if rerun:
        with tempfile.TemporaryDirectory() as tmp:
          log, active = Path(tmp)/"log.csv", Path(tmp)/"active.json"
          require(stride.old.simulate(build, root, model, meta, c, log, active) == stdout, "Changed C++ result")
          check(log, row["csv_sha256"])
          check(active, row["servo_sha256"])
    return row

  with ThreadPoolExecutor(max_workers=jobs) as pool:
    if verify:
      def replay(item):
        actor, c = item
        return trial(actor, root/report["models"][actor]["relative_path"], root/actor, c)

      checked = list(pool.map(replay, [(a, c) for a in report["models"] for c in cases]))
      check(dest, saved_sha)
      check(root/"matrix.json", digest)
      return dict(actors=list(report["models"]), episodes=len(checked), ticks=sum(r["ticks"] for r in checked),
                  regression_matches=report["regression_matches"], native_regenerated=rerun,
                  summary_sha256=saved_sha, matrix_sha256=digest)
    for name, model in models.items():
      if name in report["models"]:
        check(model, report["models"][name]["sha256"])
        continue
      before = sha(model)
      require(before == expected.get(name, before) and not (root/name).exists(), "Wrong reference or existing output")
      with tempfile.TemporaryDirectory(dir=root) as tmp:
        folder = Path(tmp)/name
        folder.mkdir()
        meta = folder/"meta.txt"
        meta.write_bytes(metadata(model))
        meta_hash = sha(meta)
        require(all(m["meta_sha256"] == meta_hash for m in report["models"].values()), "Changed control metadata")
        rows = list(pool.map(lambda c: trial(name, model, folder, c), cases))
        check(model, before)
        check(meta, meta_hash)
        check(root/"matrix.json", digest)
        report["models"][name] = dict(path=str(model), relative_path=os.path.relpath(model, root),
                                      sha256=before, meta_sha256=meta_hash)
        report["episodes"].extend(rows)
        report["regression_matches"] = sum("prior_csv_sha256" in r for r in report["episodes"])
        report["stats"], report["paired"] = aggregate(report["episodes"], cases)
        report["complete"] = True
        folder.rename(root/name)
        dump(dest, report)
        print(name, {k: report["stats"][name][k]["passed"] for k in
                     ("regression", "holdout", "gap_regression", "gap_holdout")}, flush=True)


def recheck(root, build, jobs, rerun, full):
  return evaluate(build, root, jobs, rerun=rerun, full=full)


if __name__ == "__main__":
  os.environ["CUDA_VISIBLE_DEVICES"] = ""
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument("--build-dir", type=Path, default=Path("/tmp/g1_servo_sil"))
  p.add_argument("--output-dir", "--root", type=Path, default=Path("runs/g1_step/eval"))
  p.add_argument("--jobs", type=int, choices=(1, 2, 3), default=3)
  mode = p.add_mutually_exclusive_group(required=True)
  mode.add_argument("--verify", action="store_true")
  mode.add_argument("--model", action="append")
  p.add_argument("--full", action="store_true", help="Require all six actors.")
  p.add_argument("--rerun", action="store_true", help="Also rerun all native episodes in temporary folders.")
  args = p.parse_args()
  if args.verify:
    print(json.dumps(recheck(args.output_dir, args.build_dir, args.jobs, args.rerun, args.full)))
  elif args.full or args.rerun:
    p.error("--full and --rerun require --verify")
  else:
    evaluate(args.build_dir, args.output_dir, args.jobs, stride.old.prior.align.parse_models(args.model))
