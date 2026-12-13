"""Frozen CPU-only C++ ascent and regression matrix. Run with python -m tools.eval_ascent."""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import os
import re
import shutil
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from cpp_deploy import gap_diagnostics, run_sil
from tools import stairs
from tools.paired_stress import gaps_from_model


def matrix():
  """No fitted parameters, model outputs or training data enter this list."""
  rows = []
  for h, x, speed, delay in itertools.product((5, 8), (88, 98, 112, 122), (47, 63), (0, 16)):
    tread = 33
    course = f"h{h}_x{x}_w{tread}"
    duration = math.ceil(10 * (x + stairs.RISERS * tread + 90) / speed + 5) / 10
    rows.append(dict(
      case=f"{course}_v{speed}_d{delay}", course=course, scene="stairs",
      height_cm=h, approach_cm=x, tread_cm=tread, speed_cm_s=speed, lag_ms=delay,
      duration_s=duration, profile=f"d{delay}",
      flags=["--imu-heading", "--sensor-ms", str(delay // 2), "--actuator-ms", str(delay // 2)]))
  profiles = [
    ("clean", 72031, run_sil.Profile()),
    ("delay", 72031, run_sil.Profile(sensor_ms=8, actuator_ms=8, scan_ms=20)),
    *(("missing", seed, run_sil.Profile(sensor_ms=4, actuator_ms=4, scan_ms=40, noise=True, dropout=True))
      for seed in (72031, 72043)),
  ]
  # Millimetres. Gap two is four cm wider. Measure both from the compiled scene.
  for width, offset in ((0, 0), (225, 85), (255, -115), (275, 25)):
    scene = "gap" if width else "flat"
    course = f"gap{width}_offset{offset}" if width else scene
    duration, speed = run_sil.SCENES[scene]
    for name, seed, profile in profiles:
      flags = profile.flags(seed) + ["--feedback", "--masked-scan"]
      if profile.dropout:
        flags.append("--occluded")
      rows.append(dict(
        case=f"{course}_{name}_{seed}", course=course, scene=scene, width_mm=width,
        offset_mm=offset, profile=name, seed=seed, speed_cm_s=round(100 * speed),
        lag_ms=profile.sensor_ms + profile.actuator_ms, duration_s=duration, flags=flags))
  return rows


def dump(path, obj):
  tmp = path.with_suffix(".tmp")
  tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
  tmp.replace(path)


def check(path, digest):
  if stairs.sha(path) != digest:
    raise ValueError(f"Content changed: {path}")


def freeze(build, out, reuse):
  import mujoco
  import onnxruntime as ort

  code = [Path(__file__), Path(stairs.__file__), Path(run_sil.__file__), Path(gap_diagnostics.__file__),
          build / "g1_cpp_sim", build / "libg1_controller.so"]
  protocol = dict(schema=1, pelvis_m=0.73, cases=matrix(), mujoco=mujoco.__version__, ort=ort.__version__,
                  hashes={path.name: stairs.sha(path) for path in code})
  source = out if (out / "matrix.json").is_file() else reuse
  courses = {c["course"]: c for c in protocol["cases"]}
  if source is not None:
    manifest = json.loads((source / "matrix.json").read_text())
    if manifest["protocol"] != protocol or set(manifest["scenes"]) != set(courses):
      raise ValueError("Frozen cases, binary, libraries or scoring code changed")
    if reuse and source == out:
      check(reuse / "matrix.json", stairs.sha(out / "matrix.json"))
    for key, entry in manifest["scenes"].items():
      path = source / f"{key}.mjb"
      check(path, entry["sha256"])
      if source != out:
        shutil.copyfile(path, out / path.name)
        check(out / path.name, entry["sha256"])
    if source != out:
      shutil.copyfile(source / "matrix.json", out / "matrix.json")
    return manifest

  from mujoco_deploy_utils import build_deploy_scene

  scenes = {}
  for key, case in courses.items():
    path = out / f"{key}.mjb"
    gaps = []
    if case["scene"] == "stairs":
      stairs.make_scene(path, case["approach_cm"] / 100, case["tread_cm"] / 100, case["height_cm"] / 100)
    else:
      if case["scene"] == "gap":
        model = build_deploy_scene("gap_28cm", case["width_mm"] / 1000, gap_offset=case["offset_mm"] / 1000)
        gaps = gaps_from_model(model)
      else:
        model = build_deploy_scene("flat")
      mujoco.mj_saveModel(model, str(path), None)
    scenes[key] = dict(sha256=stairs.sha(path), gaps_m=gaps)
  manifest = dict(protocol=protocol, scenes=scenes)
  dump(out / "matrix.json", manifest)
  return manifest


def metadata(path):
  import onnxruntime as ort

  settings = ort.SessionOptions()
  settings.intra_op_num_threads = settings.inter_op_num_threads = 1
  session = ort.InferenceSession(str(path), settings, providers=["CPUExecutionProvider"])
  if run_sil.model_config(session)[0] != 997:
    raise ValueError(f"Expected a 997-input policy: {path}")
  meta = session.get_modelmeta().custom_metadata_map
  return "".join(f"{key}={meta[key]}\n" for key in ("joint_names", *run_sil.CONFIG_KEYS)).encode()


def score(path, case, gaps):
  ticks = round(500 * case["duration_s"])
  if case["scene"] == "stairs":
    row = stairs.diagnose(stairs.read_data(path), case["approach_cm"] / 100, case["tread_cm"] / 100,
                          case["height_cm"] / 100, ticks)
    return dict(both_first=row["both_first"], both_summit=row["both_summit"], passed=row["completed"],
                fall=row["fell"], stop=row["stopped"], max_lateral_m=row["max_lateral_m"],
                end_x_m=row["end_x_m"], diagnosis=row)
  with path.open() as f:
    keys = f.readline().strip().split(",")
    data = np.loadtxt(f, delimiter=",", ndmin=2).view([(key, "f8") for key in keys]).ravel()
  scene = case["scene"]
  # These regression cases never use the intentional watchdog-fault scoring branch.
  result = run_sil.summarize(data, scene, run_sil.Profile(), gaps=gaps)
  if len(data) > ticks or (len(data) < ticks and not (result["fall"] or result["stop"])):
    raise ValueError(f"Unexpected termination: {path}")
  if scene == "gap":
    info = gap_diagnostics.diagnose_gap(data, gaps)
    wall, pit = bool(info["wall_contact_feet"]), bool(info["pit_contact_feet"])
    result.update(wall=wall, pit=pit, no_contact=not (wall or pit),
                  clean_pass=result["passed"] and not (wall or pit),
                  wall_feet=info["wall_contact_feet"], pit_feet=info["pit_contact_feet"])
  return result


def groups(row):
  scene = row["scene"]
  yield scene
  if scene == "stairs":
    height = f"stairs_{row['height_cm']}cm"
    yield height
    yield f"{height}_{row['lag_ms']}ms"
  else:
    yield f"{scene}_{row['profile']}"


def aggregate(rows, cases):
  """Compare each actor to initial by immutable case id, never by completion order."""
  by_actor = {}
  expected = {c["case"] for c in cases}
  for row in rows:
    actor = by_actor.setdefault(row["actor"], {})
    if row["case"] in actor:
      raise ValueError("Duplicate case")
    actor[row["case"]] = row
  if "initial" not in by_actor or any(set(r) != expected for r in by_actor.values()):
    raise ValueError("Incomplete paired matrix")
  strata = {}
  for case in cases:
    for group in groups(case):
      strata.setdefault(group, []).append(case["case"])
  stats, pairs = {}, {}
  for name, actor in by_actor.items():
    stats[name] = {}
    if name != "initial":
      pairs[name] = {}
    for group, ids in strata.items():
      cols = ["passed", "fall", "stop"]
      if group.startswith("stairs"):
        cols.extend(["both_first", "both_summit"])
      if group.startswith("gap"):
        cols.extend(["wall", "pit", "no_contact", "clean_pass"])
      lateral = [actor[i]["max_lateral_m"] for i in ids]
      stats[name][group] = dict(count=len(ids), mean_max_lateral_m=sum(lateral) / len(ids),
                                worst_lateral_m=max(lateral), **{k: sum(actor[i][k] for i in ids) for k in cols})
      if name == "initial":
        continue
      baseline = by_actor["initial"]
      delta = {k: dict(
        false_to_true=[i for i in ids if actor[i][k] and not baseline[i][k]],
        true_to_false=[i for i in ids if not actor[i][k] and baseline[i][k]]) for k in cols}
      delta["mean_max_lateral_delta_m"] = sum(actor[i]["max_lateral_m"] - baseline[i]["max_lateral_m"]
                                              for i in ids) / len(ids)
      pairs[name][group] = delta
  return stats, pairs


def run(args):
  started = time.monotonic()
  out, build = args.output_dir, args.build_dir
  actors = sorted(args.actors, key=lambda name: name != "initial")
  if len(set(actors)) != len(actors) or any(not re.fullmatch("[A-Za-z0-9][A-Za-z0-9_-]*", s) for s in actors):
    raise ValueError("Expected distinct simple actor names")
  out.mkdir(exist_ok=True, parents=True)
  dest = out / "summary.json"
  if not dest.exists() and "initial" not in actors:
    raise ValueError("Evaluate initial first or include it in --actors")
  if not (out / "matrix.json").exists() and any(out.iterdir()):
    raise ValueError("Use a new directory or an existing frozen evaluation")
  manifest = freeze(build, out, args.reuse_scenes)
  digest = stairs.sha(out / "matrix.json")
  cases = manifest["protocol"]["cases"]
  report = dict(matrix_sha256=digest, models={}, episodes=[], complete=False)
  if dest.exists():
    report = json.loads(dest.read_text())
    if not report["complete"] or report["matrix_sha256"] != digest:
      raise ValueError("Cannot append to this report")
    for row in report["episodes"]:
      check(out / row["csv"], row["csv_sha256"])
    if set(report["models"]) != {row["actor"] for row in report["episodes"]}:
      raise ValueError("Actor records do not match")
    aggregate(report["episodes"], cases)
  for actor in actors:
    model = args.models_root / actor / "perceptive.onnx"
    model_hash = stairs.sha(model)
    if actor in report["models"]:
      if report["models"][actor]["sha256"] != model_hash:
        raise ValueError(f"Changed weights under existing actor name: {actor}")
      continue
    actor_start = time.monotonic()
    meta = metadata(model)
    meta_hash = hashlib.sha256(meta).hexdigest()
    if actor != "initial" and report["models"]["initial"]["meta_sha256"] != meta_hash:
      raise ValueError("Control metadata changed from initial")
    folder = out / actor
    folder.mkdir(exist_ok=True)
    txt = folder / "meta.txt"
    txt.write_bytes(meta)

    def episode(case):
      course = case["course"]
      csv = folder / (case["case"] + ".csv")
      cli = [str(x) for x in (build / "g1_cpp_sim", out / f"{course}.mjb", model, txt,
             case["duration_s"], case["speed_cm_s"] / 100, 0, 0, 0.73, csv, *case["flags"])]
      proc = subprocess.run(cli, capture_output=True, text=True)
      if proc.returncode:
        raise RuntimeError(f"{actor}/{case['case']}: {proc.stderr}")
      result = score(csv, case, manifest["scenes"][course]["gaps_m"])
      return dict(**case, **result, actor=actor, csv=str(csv.relative_to(out)), csv_sha256=stairs.sha(csv),
                  cli=cli, cpp=proc.stdout.strip())

    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
      rows = list(pool.map(episode, cases))
    check(model, model_hash)
    check(txt, meta_hash)
    elapsed = time.monotonic() - actor_start
    report["models"][actor] = dict(path=str(model), sha256=model_hash, meta_sha256=meta_hash, seconds=elapsed)
    report["episodes"].extend(rows)
    report["stats"], report["paired_vs_initial"] = aggregate(report["episodes"], cases)
    report["complete"] = True
    dump(dest, report)
    print(actor, f"{len(rows)} cases in {elapsed:.1f}s", report["stats"][actor]["stairs"], flush=True)
  print(f"{len(report['episodes'])} verified episodes. Invocation: {time.monotonic() - started:.1f}s")


if __name__ == "__main__":
  os.environ["CUDA_VISIBLE_DEVICES"] = ""
  parser = argparse.ArgumentParser(description=__doc__)
  for key in ("build-dir", "models-root", "output-dir"):
    parser.add_argument("--" + key, type=Path, required=True)
  parser.add_argument("--actors", nargs="+", required=True)
  parser.add_argument("--jobs", type=int, choices=range(1, 5), default=3)
  parser.add_argument("--reuse-scenes", type=Path, help="Copy the exact verified MJB files and frozen matrix")
  run(parser.parse_args())
