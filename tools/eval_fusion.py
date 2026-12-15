"""Offline paired G1 step/fusion comparison on 16 frozen and 24 new trials per actor."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import math
import os
from pathlib import Path
import shutil
import tempfile

import numpy as np

from tools import eval_step as step, eval_stride as stride, stride_noise
from tools.eval_ascent import check, dump
from tools.servo_stress import require
from tools.stairs import sha

SOURCE = Path("runs/g1_step/eval")
SOURCE_MATRIX = "6437ac1f935ae3c6e70f2054273324c94a4837373f7122a8d284adf7a2e75396"
SOURCE_SUMMARY = "5bfc60829228c3a25672d5fd3414b461d76a66d510793d4670dabb3b9216cdd5"
CONTROL_SHA = "0a54dd6b8ff6d3bdb2c5fa7ffad21873ee34f92c4972096df62f8f2a86f211ef"
NATIVE = ("g1_cpp_sim", "libg1_controller.so")
BASES = {f"{a}_s{i}": f"{a}_s{i}" for a in ("base", "step") for i in (1, 2)}
# Reuse the stride pair ordering without changing model identities or file paths.
SLOTS = {f"{a}_s{i}": f"{b}_s{i}" for a, b in
         (("base", "default"), ("step", "route"), ("fusion", "plan")) for i in (1, 2)}
ACTORS = set(SLOTS)
GAPS = ((196, 126, 79), (218, -73, 77), (241, 54, 82), (266, -137, 80), (281, 17, 83))


def matrix():
  previous = step.matrix()
  cases = [dict(c, split="regression") for c in previous if c["split"] == "holdout"]
  templates = {(c["scene"], c["profile"]): c for c in cases}
  old_courses = {c["course"] for c in previous + stride.matrix()}

  def add(scene, key, speed, duration, seed, **geometry):
    require(key not in old_courses, "Holdout course already used")
    for link in ("clean", "combined"):
      spec = templates[scene, link]
      flags = spec["flags"].copy()
      flags[flags.index("--seed")+1] = str(seed)
      cases.append(dict(spec, case=f"{key}_v{speed}_{link}", course=key, speed_cm_s=speed,
                        duration_s=duration, seed=seed, flags=flags, split="holdout", **geometry))
    cases.append(dict(stride_noise.stressed(cases[-1]), case=f"{key}_v{speed}_noise", stress=True))

  for i, (w, x, speed) in enumerate(GAPS):
    add("gap", f"gap{w}_offset{x}", speed, 7, 100901+i, width_mm=w, offset_mm=x)
  for i, h in enumerate((5, 8)):
    duration = math.ceil(10 * (108 + stride.old.stairs.RISERS*34 + 90) / 57 + 5) / 10
    add("stairs", f"h{h}_x108_w34", 57, duration, 100906+i, height_cm=h, approach_cm=108, tread_cm=34)
  add("flat", "flat_fusion", 74, 6, 100908)
  return cases


def aggregate(rows, cases):
  require(all(r["actor"] in ACTORS for r in rows), "Unknown actor")
  # The servo/timing checker needs the underlying link profile, statistics need disjoint strata.
  groups = [dict(c, profile="noise") if c.get("stress") else c for c in cases]
  stats, paired = stride.aggregate([dict(r, actor=SLOTS[r["actor"]]) for r in rows], groups)
  names = {v: k for k, v in SLOTS.items()}
  return ({names[k]: v for k, v in stats.items()},
          {"_vs_".join(names[n] for n in k.split("_vs_")): v for k, v in paired.items()})


def metadata(path, actor=None):
  import onnxruntime as ort
  from cpp_deploy.verify_replay import CONFIG_KEYS

  require(actor is None or actor in ACTORS, "Unknown actor")
  opts = ort.SessionOptions()
  opts.intra_op_num_threads = opts.inter_op_num_threads = 1
  session = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
  inp, = session.get_inputs()
  out, = session.get_outputs()
  dims = (997, 999) if actor is None else ((997,) if actor in BASES else (999,))
  require(inp.name == "obs" and inp.shape in [[1, d] for d in dims] and out.name == "actions" and
          out.shape == [1, 29] and inp.type == out.type == "tensor(float)", f"Wrong ONNX contract: {path}")
  meta = session.get_modelmeta().custom_metadata_map
  names = [s.strip() for s in meta["joint_names"].split(",")]
  config = np.array([meta[k].split(",") for k in CONFIG_KEYS], dtype="<f4")
  require(len(names) == len(set(names)) == 29 and all(names), "Expected 29 distinct joints")
  require(config.shape == (4, 29) and np.isfinite(config).all(), "Invalid control metadata")
  return "".join(f"{k}={meta[k]}\n" for k in ("joint_names", *CONFIG_KEYS)).encode()


def sources():
  check(SOURCE/"matrix.json", SOURCE_MATRIX)
  check(SOURCE/"summary.json", SOURCE_SUMMARY)
  doc = json.loads((SOURCE/"matrix.json").read_bytes())
  prior = json.loads((SOURCE/"summary.json").read_bytes())
  require(prior["complete"] and prior["matrix_sha256"] == SOURCE_MATRIX and
          doc["protocol"]["cases"] == step.matrix(), "Invalid reference study")
  models = {actor: prior["models"][actor]["sha256"] for actor in BASES}
  refs = {(r["actor"], r["case"]): dict(r, split="regression") for r in prior["episodes"]
          if r["actor"] in BASES and r["split"] == "holdout"}
  require(len(refs) == 64, "Missing reference trajectories")
  return doc, models, refs


def freeze(root, build, previous, verify):
  import mujoco
  import onnxruntime as ort

  prior = previous["protocol"]
  require((prior["mujoco"], prior["ort"]) == (mujoco.__version__, ort.__version__), "Changed runtime")
  path = root/"matrix.json"
  hashes = {}
  for name, digest in prior["hashes"].items():
    if name not in NATIVE:
      folder = "cpp_deploy" if name in ("gap_diagnostics.py", "run_sil.py") else "tools"
      check(Path(name) if name == "mujoco_deploy_utils.py" else Path(folder)/name, digest)
      hashes[name] = digest
  # The new controller adds two inputs. Pin this build on first use, then enforce it on append and replay.
  if build is None:
    recorded = json.loads(path.read_bytes())["protocol"]["hashes"]
    hashes.update({k: recorded[k] for k in NATIVE})
  else:
    hashes.update({k: sha(build/k) for k in NATIVE})
  for file in (Path(__file__), Path(stride_noise.__file__)):
    hashes[file.name] = sha(file)
  protocol = dict(prior, cases=matrix(), bases=BASES, prior_matrix_sha256=SOURCE_MATRIX,
                  prior_summary_sha256={"step": SOURCE_SUMMARY}, hashes=hashes)
  courses = {c["course"]: c for c in protocol["cases"]}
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
        gaps = step.new_scene(dest, c)
        stride.old.validate_geometry(c, gaps)
        scenes[key] = dict(sha256=sha(dest), gaps_m=gaps)
    for file in Path(tmp).glob("*.mjb"):
      file.rename(root/file.name)
  doc = dict(protocol=protocol, scenes=scenes)
  dump(path, doc)
  return doc


def measure(name, case, csv, servo, scenes, refs, stdout, verify):
  # All inherited cases were step holdouts. Skip its earlier regression hook, then compare to step itself.
  row = step.measure(name, dict(case, split="holdout"), csv, servo, scenes, {}, stdout, verify)
  row["split"] = case["split"]
  if name in BASES and case["split"] == "regression":
    ref = refs[name, case["case"]]
    for key, digest in (("csv", "csv_sha256"), ("servo_file", "servo_sha256")):
      check(SOURCE/ref[key], ref[digest])
      require(row[digest] == ref[digest], f"Reference mismatch: {name}/{csv.name} {key}")
    require(row == ref, f"Changed reference score: {name}/{csv.name}")
    row.update(prior_csv_sha256=ref["csv_sha256"], prior_servo_sha256=ref["servo_sha256"])
  return row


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
    require(report["regression_matches"] == 16*len(names & BASES.keys()), "Missing regression comparisons")
    require(aggregate(report["episodes"], cases) == (report["stats"], report["paired"]), "Incorrect totals")
    for name, info in report["models"].items():
      model = root/info["relative_path"]
      check(model, info["sha256"])
      check(root/name/"meta.txt", info["meta_sha256"])
      require(info["sha256"] == expected.get(name, info["sha256"]) and
              metadata(model, name) == (root/name/"meta.txt").read_bytes(), "Changed model or metadata")
    require({m["meta_sha256"] for m in report["models"].values()} == {CONTROL_SHA}, "Control metadata differs")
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
        meta.write_bytes(metadata(model, name))
        meta_hash = sha(meta)
        require(meta_hash == CONTROL_SHA, "Changed control metadata")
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
  p.add_argument("--build-dir", type=Path, default=Path("/tmp/g1_fusion_sil"))
  p.add_argument("--output-dir", "--root", type=Path, default=Path("runs/g1_fusion/eval"))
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
