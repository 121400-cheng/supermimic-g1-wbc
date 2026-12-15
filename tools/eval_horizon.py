"""G1 Horizon ablations on the frozen Lead reference trials and new holdout routes."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import math
import os
from pathlib import Path
import shutil
import tempfile

from tools import eval_fusion as fusion, eval_lead as lead, eval_step as step, eval_stride as stride, stride_noise
from tools.eval_ascent import check, dump
from tools.eval_fusion import CONTROL_SHA, NATIVE
from tools.servo_stress import require
from tools.stairs import sha

SOURCE = Path("runs/g1_lead/eval")
SOURCE_MATRIX = "255a78f5b4581a94fc83b6f6f19f432d7807ff51c27922bd73e656b347d298b9"
SOURCE_SUMMARY = "5213300a9a977ffda2436481075e44451614cae3a0f0186960dcaf2fd8105f32"
ROLES = ("base", "lead", "risk", "resid", "mpc", "riskresid", "riskmpc", "dynmpc", "horizon")
ACTORS = {f"{role}_s{i}" for role in ROLES for i in (1, 2)}
BASES = {name: name for name in sorted(ACTORS & lead.ACTORS)}
GAPS = ((200, 112, 79), (217, -47, 84), (243, 96, 77), (259, -155, 82), (275, 29, 80))


def matrix():
  previous = lead.matrix()
  cases = [dict(c, split="regression") for c in previous if c["split"] == "holdout" and not c.get("stress")]
  templates = {(c["scene"], c["profile"]): c for c in cases}
  history = previous + fusion.matrix() + step.matrix() + stride.matrix()

  def add(scene, key, speed, duration, seed, **geometry):
    require(all(c["course"] != key and c["seed"] != seed for c in history), "Holdout course or seed reused")
    for link in ("clean", "combined"):
      spec = templates[scene, link]
      flags = spec["flags"].copy()
      flags[flags.index("--seed")+1] = str(seed)
      cases.append(dict(spec, case=f"{key}_v{speed}_{link}", course=key, speed_cm_s=speed,
                        duration_s=duration, seed=seed, flags=flags, split="holdout", **geometry))
    cases.append(dict(stride_noise.stressed(cases[-1]), case=f"{key}_v{speed}_noise", stress=True))

  for i, (w, x, speed) in enumerate(GAPS):
    add("gap", f"gap{w}_offset{x}", speed, 7, 105401+i, width_mm=w, offset_mm=x)
  for i, h in enumerate((5, 8)):
    duration = math.ceil(10 * (107 + stride.old.stairs.RISERS*32 + 90) / 57 + 5) / 10
    add("stairs", f"h{h}_x107_w32", 57, duration, 105406+i, height_cm=h, approach_cm=107, tread_cm=32)
  add("flat", "flat_horizon", 73, 6, 105408)
  return cases


def aggregate(rows, cases):
  """Retain the Lead strata and compare all nine arms within the same seed."""
  require(all(r["actor"] in ACTORS for r in rows), "Unknown actor")
  groups = [dict(c, profile="noise") if c.get("stress") else c for c in cases]
  stats, _ = stride.old.prior.aggregate(rows, groups)
  ids = {}
  for c in groups:
    for key in stride.old.prior.groups(c):
      split_key = c["split"] if key == "main" else f"{key}_{c['split']}"
      for label in (key, split_key):
        ids.setdefault(label, []).append(c["case"])
  for split in ("regression", "holdout"):
    selection = set(ids[split])
    sub, _ = stride.old.prior.aggregate([r for r in rows if r["case"] in selection],
                                        [c for c in groups if c["split"] == split])
    for name, data in sub.items():
      stats[name].update({split if k == "main" else f"{k}_{split}": v for k, v in data.items()})
  index = {(r["actor"], r["case"]): r for r in rows}
  pairs = {}
  for name in stats:
    role, seed = name.split("_")
    for earlier in ROLES[:ROLES.index(role)]:
      ref = f"{earlier}_{seed}"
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


def metadata(path, actor=None):
  # All experimental arms retain the 999-wide interface and control fields of Fusion.
  require(actor is None or actor in ACTORS, "Unknown actor")
  if actor is not None and not actor.startswith("base_"):
    actor = "fusion_" + actor.rsplit("_", 1)[-1]
  return fusion.metadata(path, actor)


def sources():
  check(SOURCE/"matrix.json", SOURCE_MATRIX)
  check(SOURCE/"summary.json", SOURCE_SUMMARY)
  doc = json.loads((SOURCE/"matrix.json").read_bytes())
  prior = json.loads((SOURCE/"summary.json").read_bytes())
  require(prior["complete"] and prior["matrix_sha256"] == SOURCE_MATRIX and
          doc["protocol"]["cases"] == lead.matrix(), "Invalid reference study")
  models = {actor: prior["models"][actor]["sha256"] for actor in BASES}
  refs = {(r["actor"], r["case"]): dict(r, split="regression") for r in prior["episodes"]
          if r["actor"] in BASES and r["split"] == "holdout" and not r.get("stress")}
  require(len(refs) == 64, "Missing reference trajectories")
  return doc, models, refs


def freeze(root, build, previous, verify):
  import mujoco
  import onnxruntime as ort

  prior = previous["protocol"]
  require((prior["mujoco"], prior["ort"]) == (mujoco.__version__, ort.__version__), "Changed runtime")
  path = root/"matrix.json"
  for name, digest in prior["hashes"].items():
    if name in NATIVE:
      if build is not None:
        check(build/name, digest)
    else:
      folder = "cpp_deploy" if name in ("gap_diagnostics.py", "run_sil.py") else "tools"
      check(Path(name) if name == "mujoco_deploy_utils.py" else Path(folder)/name, digest)
  protocol = dict(prior, cases=matrix(), bases=BASES, prior_matrix_sha256=SOURCE_MATRIX,
                  prior_summary_sha256={"lead": SOURCE_SUMMARY},
                  hashes={**prior["hashes"], "eval_horizon.py": sha(Path(__file__))})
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
  # All inherited cases were Lead holdouts. Compare to those records before adding provenance.
  row = lead.measure(name, dict(case, split="holdout"), csv, servo, scenes, {}, stdout, verify)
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
  require(1 <= jobs <= 4 and (verify or (models and set(models) <= ACTORS)), "Invalid actor or job count")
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
  p.add_argument("--output-dir", "--root", type=Path, default=Path("runs/g1_horizon/eval"))
  p.add_argument("--jobs", type=int, choices=(1, 2, 3, 4), default=4)
  mode = p.add_mutually_exclusive_group(required=True)
  mode.add_argument("--verify", action="store_true")
  mode.add_argument("--model", action="append")
  p.add_argument("--full", action="store_true", help="Require all eighteen actors.")
  p.add_argument("--rerun", action="store_true", help="Also rerun all native episodes in temporary folders.")
  args = p.parse_args()
  if args.verify:
    print(json.dumps(recheck(args.output_dir, args.build_dir, args.jobs, args.rerun, args.full)))
  elif args.full or args.rerun:
    p.error("--full and --rerun require --verify")
  else:
    evaluate(args.build_dir, args.output_dir, args.jobs, stride.old.prior.align.parse_models(args.model))
