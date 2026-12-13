"""Offline G1 policy routing study: 39 frozen regressions and 14 separately scored holdouts."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import tempfile

import numpy as np

from tools import eval_foothold as old, foothold_speed_check as speed, paired_stress
from tools.eval_ascent import check, dump, metadata
from tools.servo_stress import require
from tools.stairs import sha

PRIOR = Path("runs/g1_foothold")
SOURCES = {
  "default": (PRIOR/"eval", "control", "b3a0cf6c9099d0798a6999d0c6d9655e41dbb29f3d6b28de55c3fb84a83f8cbb"),
  "specialist": (PRIOR/"isolated/eval", "contact", "fed9a024d5610c6dd9bb7c565121dd89bf3888fe166e6988a8a10d4617974975"),
}
ROLES = (*SOURCES, "route", "plan")
ACTORS = {f"{role}_s{i}" for role in ROLES for i in (1, 2)}
GAPS = ((198, 42, 79), (224, -128, 82), (261, 93, 79), (279, -12, 82))


def matrix():
  cases = [dict(c, split="regression") for c in old.matrix()]
  templates = {(c["scene"], c["profile"]): c for c in cases}

  def add(scene, key, v, duration, seed, **geometry):
    for profile in ("clean", "combined"):
      source = templates[scene, profile]
      flags = source["flags"].copy()
      flags[flags.index("--seed")+1] = str(seed)
      cases.append(dict(source, case=f"{key}_v{v}_{profile}", course=key, speed_cm_s=v,
                        duration_s=duration, seed=seed, flags=flags, split="holdout", **geometry))

  for i, (w, x, v) in enumerate(GAPS):
    add("gap", f"gap{w}_offset{x}", v, 7, 96101+i, width_mm=w, offset_mm=x)
  for i, h in enumerate((5, 8)):
    seconds = math.ceil(10 * (103 + old.stairs.RISERS*31 + 90) / 58 + 5) / 10
    add("stairs", f"h{h}_x103_w31", 58, seconds, 96105+i, height_cm=h, approach_cm=103, tread_cm=31)
  add("flat", "flat_vary", 68, 6, 96107)
  return cases


def references():
  models, refs = {}, {}
  for role, (root, prefix, digest) in SOURCES.items():
    check(root/"matrix.json", speed.MATRIX)
    check(root/"summary.json", digest)
    report = json.loads((root/"summary.json").read_bytes())
    require(report["complete"] and report["matrix_sha256"] == speed.MATRIX, "Invalid prior evaluation")
    for i in (1, 2):
      actor, source = f"{role}_s{i}", f"{prefix}_s{i}"
      models[actor] = report["models"][source]["sha256"]
      for row in report["episodes"]:
        if row["actor"] == source:
          refs[actor, row["case"]] = (root, row)
  return models, refs


def freeze(out, build, *, verify=False):
  import mujoco
  import onnxruntime as ort

  source = SOURCES["default"][0]
  check(source/"matrix.json", speed.MATRIX)
  original = json.loads((source/"matrix.json").read_bytes())
  previous = original["protocol"]
  require(previous["cases"] == old.matrix(), "Changed regression matrix")
  require((previous["mujoco"], previous["ort"]) == (mujoco.__version__, ort.__version__), "Changed runtime")
  for name, digest in previous["hashes"].items():
    if name in old.PINNED:
      if build is not None:
        check(build/name, digest)
    else:
      folder = "cpp_deploy" if name in ("gap_diagnostics.py", "run_sil.py") else "tools"
      check(Path(name) if name == "mujoco_deploy_utils.py" else Path(folder)/name, digest)
  cases = matrix()
  extra = [Path(__file__), Path(speed.__file__), Path(paired_stress.__file__)]
  protocol = dict(schema=1, physics_hz=500, policy_hz=50, pelvis_m=.73, mujoco=mujoco.__version__,
                  ort=ort.__version__, hashes={**previous["hashes"], **{p.name: sha(p) for p in extra}},
                  cases=cases, prior_matrix_sha256=speed.MATRIX, scoring="command_speed",
                  prior_summary_sha256={k: v[2] for k, v in SOURCES.items()})
  courses = {c["course"]: c for c in cases}
  path = out/"matrix.json"
  if verify or path.exists():
    doc = json.loads(path.read_bytes())
    require(doc["protocol"] == protocol and doc["scenes"].keys() == courses.keys(), "Changed protocol")
    for key, c in courses.items():
      scene = doc["scenes"][key]
      check(out/f"{key}.mjb", scene["sha256"])
      old.validate_geometry(c, scene["gaps_m"])
      if c["split"] == "regression":
        require(scene == original["scenes"][key], "Changed regression geometry")
    return doc

  from mujoco_deploy_utils import build_deploy_scene
  require(not any(out.iterdir()), "Expected an empty evaluation directory")
  scenes = {}
  with tempfile.TemporaryDirectory(dir=out) as tmp:
    for key, c in courses.items():
      file = Path(tmp)/f"{key}.mjb"
      gaps = []
      if c["split"] == "regression":
        scene = original["scenes"][key]
        shutil.copyfile(source/file.name, file)
        check(file, scene["sha256"])
        gaps = scene["gaps_m"]
      elif c["scene"] == "stairs":
        old.stairs.make_scene(file, c["approach_cm"]/100, c["tread_cm"]/100, c["height_cm"]/100)
      else:
        if c["scene"] == "gap":
          model = build_deploy_scene("gap_28cm", c["width_mm"]/1000, gap_offset=c["offset_mm"]/1000)
          gaps = paired_stress.gaps_from_model(model)
        else:
          model = build_deploy_scene("flat")
        mujoco.mj_saveModel(model, str(file), None)
      old.validate_geometry(c, gaps)
      scenes[key] = dict(sha256=sha(file), gaps_m=gaps)
    for file in Path(tmp).glob("*.mjb"):
      file.rename(out/file.name)
  doc = dict(protocol=protocol, scenes=scenes)
  dump(path, doc)
  return doc


def command_score(row):
  """Use the actual episode target in both speed and progress thresholds."""
  passed = row["passed"]
  if row["scene"] != "stairs":
    v = row["speed_cm_s"]/100
    passed = (row["completed"] and row["max_lateral_m"] <= .25 and abs(row["mean_vx_after_1s"]-v) <= .15
              and row["end_x_m"] >= .70 * row["duration_s"] * v and row["both_ankles_past_gap_last_s"] is not False)
  wall, pit = row.get("wall", False), row.get("pit", False)
  return dict(row, reference_passed=row["passed"], passed=passed, wall=wall, pit=pit,
              clean_pass=passed and not (wall or pit))


def verify_command(csv, row, gaps):
  if row["scene"] == "stairs":
    return
  with csv.open() as f:
    names = next(f).strip().split(",")
    data = np.loadtxt(f, delimiter=",", ndmin=2).view([(k, "f8") for k in names]).ravel()
  expected = speed.run_sil.summarize(data, row["scene"], speed.run_sil.Profile(), gaps=gaps,
                                     command=(row["duration_s"], row["speed_cm_s"]/100))
  require(all(row[k] == v for k, v in expected.items()), f"Wrong speed-based score: {csv}")


def match(row, refs):
  if row["actor"].split("_")[0] not in SOURCES or row["split"] != "regression":
    return
  root, ref = refs[row["actor"], row["case"]]
  for path, key in (("csv", "csv_sha256"), ("servo_file", "servo_sha256")):
    check(root/ref[path], ref[key])
    require(row[key] == ref[key], f"Changed {key}: {row['csv']}")
    row["prior_"+key] = ref[key]
  require(row["reference_passed"] == ref["passed"], "Changed original scoring")


def aggregate(rows, cases):
  """Reuse the established strata; compare roles only within a seed and an identical case."""
  stats, _ = old.prior.aggregate(rows, cases)
  ids = {"main": [c["case"] for c in cases]}
  for split in ("regression", "holdout"):
    group = [c for c in cases if c["split"] == split]
    selection = {c["case"] for c in group}
    sub, _ = old.prior.aggregate([r for r in rows if r["case"] in selection], group)
    for name in stats:
      for key, value in sub[name].items():
        stats[name][split if key == "main" else f"{key}_{split}"] = value
    ids[split] = [c["case"] for c in group]
    for c in group:
      for key in old.prior.groups(c):
        if key != "main":
          for suffix in ("", "_"+split):
            ids.setdefault(key+suffix, []).append(c["case"])
  index = {(r["actor"], r["case"]): r for r in rows}
  pairs = {}
  for name in stats:
    role, seed = name.split("_")
    for ref in (f"{k}_{seed}" for k in ROLES[:ROLES.index(role)]):
      if ref not in stats:
        continue
      pair = pairs[f"{name}_vs_{ref}"] = {}
      for group, keys in ids.items():
        fields = ("passed", "fall", "stop", "drop")
        if group.startswith("gap"):
          fields += ("clean_pass", "wall", "pit", "no_contact")
        if group.startswith("stairs"):
          fields += ("both_first", "both_summit")
        pair[group] = {k: dict(gained=[i for i in keys if index[name, i][k] and not index[ref, i][k]],
                               lost=[i for i in keys if index[ref, i][k] and not index[name, i][k]]) for k in fields}
  return stats, pairs


def evaluate(build, root, jobs, models=None, *, rerun=False, full=False):
  """With no model arguments, verify the existing records without writing to root."""
  verify = models is None
  if not verify:
    require(models and set(models) <= ACTORS, "Unknown actor")
    root.mkdir(exist_ok=True, parents=True)
  expected, refs = references()
  doc = freeze(root, build if rerun or not verify else None, verify=verify)
  cases = doc["protocol"]["cases"]
  digest, dest = sha(root/"matrix.json"), root/"summary.json"
  report = dict(complete=False, matrix_sha256=digest, models={}, episodes=[])
  if verify or dest.exists():
    data = dest.read_bytes()
    report = json.loads(data)
    names = set(report["models"])
    require(report["complete"] and report["matrix_sha256"] == digest and names and names <= ACTORS and
            (not full or names == ACTORS), "Incomplete or changed evaluation")
    old.audit.check_order(report["episodes"], names, cases)
    require(report["regression_matches"] == 39*len(names & expected.keys()), "Missing trajectory matches")
    require(aggregate(report["episodes"], cases) == (report["stats"], report["paired"]), "Changed totals")
    for r in report["episodes"]:
      key = f"{r['actor']}/{r['case']}"
      require(r["csv"] == key+".csv" and r["servo_file"] == key+".servo.json", "Unexpected log path")
      if not verify:
        check(root/r["csv"], r["csv_sha256"])
        check(root/r["servo_file"], r["servo_sha256"])
    for name, info in report["models"].items():
      model = root/info["relative_path"]
      check(model, info["sha256"])
      check(root/name/"meta.txt", info["meta_sha256"])
      require(info["sha256"] == expected.get(name, info["sha256"]) and
              metadata(model) == (root/name/"meta.txt").read_bytes(), "Wrong policy or metadata")
    require(len({m["meta_sha256"] for m in report["models"].values()}) == 1, "Unequal control metadata")

  def episode(name, model, meta, folder, c, saved=None):
    csv, servo = folder/(c["case"]+".csv"), folder/(c["case"]+".servo.json")
    cpp = saved["cpp"] if verify else old.simulate(build, root, model, meta, c, csv, servo)
    row = command_score(old.measure(name, c, csv, servo, doc["scenes"], {}, cpp, verify=verify))
    match(row, refs)
    if verify:
      require(row == saved, f"Changed score, log or metadata: {row['csv']}")
      verify_command(csv, row, doc["scenes"][c["course"]]["gaps_m"])
      if rerun:
        with tempfile.TemporaryDirectory() as temp:
          log, active = Path(temp)/"log.csv", Path(temp)/"active.json"
          require(old.simulate(build, root, model, meta, c, log, active) == cpp, "Changed C++ result")
          check(log, row["csv_sha256"])
          check(active, row["servo_sha256"])
    return row

  with ThreadPoolExecutor(max_workers=jobs) as pool:
    if verify:
      index = {c["case"]: c for c in cases}

      def one(r):
        name = r["actor"]
        model = root/report["models"][name]["relative_path"]
        return episode(name, model, root/name/"meta.txt", root/name, index[r["case"]], r)

      checked = list(pool.map(one, report["episodes"]))
      summary_digest = hashlib.sha256(data).hexdigest()
      check(dest, summary_digest)
      return dict(actors=list(report["models"]), episodes=len(checked), ticks=sum(r["ticks"] for r in checked),
                  regression_matches=report["regression_matches"], native_regenerated=rerun,
                  summary_sha256=summary_digest, matrix_sha256=digest)

    for name, model in models.items():
      if name in report["models"]:
        check(model, report["models"][name]["sha256"])
        continue
      require(not (root/name).exists(), f"Untracked output: {name}")
      before = sha(model)
      require(before == expected.get(name, before), "Incorrect baseline model")
      with tempfile.TemporaryDirectory(dir=root) as tmp:
        folder = Path(tmp)/name
        folder.mkdir()
        meta = folder/"meta.txt"
        meta.write_bytes(metadata(model))
        meta_hash = sha(meta)
        require(all(m["meta_sha256"] == meta_hash for m in report["models"].values()), "Changed control metadata")
        rows = list(pool.map(lambda c: episode(name, model, meta, folder, c), cases))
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
  p.add_argument("--output-dir", "--root", type=Path, default=Path("runs/g1_stride/eval"))
  p.add_argument("--jobs", type=int, choices=(1, 2, 3), default=3)
  mode = p.add_mutually_exclusive_group(required=True)
  mode.add_argument("--verify", action="store_true")
  mode.add_argument("--model", action="append")
  p.add_argument("--full", action="store_true", help="Require all eight actors.")
  p.add_argument("--rerun", action="store_true", help="Also regenerate native outputs in temporary directories.")
  args = p.parse_args()
  if args.verify:
    print(json.dumps(recheck(args.output_dir, args.build_dir, args.jobs, args.rerun, args.full)))
  elif args.full or args.rerun:
    p.error("--full and --rerun require --verify")
  else:
    evaluate(args.build_dir, args.output_dir, args.jobs, old.prior.align.parse_models(args.model))
