"""Frozen virtual-clock paired regression with isolated sensor interventions.

No SDK, robot, or networking. All injected distributions are stress hypotheses.
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path

import numpy as np

from cpp_deploy.run_sil import CONTROLLERS, Profile, sha, summarize
from tools.paired_stress import gaps_from_model

COURSES = ((.20, -.09), (.23, .10), (.25, -.04), (.27, .08), (.29, -.11))
DRIVES = ("nominal", "speed", "friction", "deadzone", "thermal", "combined")
FIELDS = ("t x y yaw vx_heading survived stop trailing_ankle_x peak_ratio saturated policy_seq "
          "sensor_age_us action_age_us applied_age_us scan_age_us late_us left_wall right_wall "
          "left_pit right_pit fail_drop fail_height fail_tilt cross_blend").split()


def cases(n):
  rng = np.random.default_rng(20261213)
  for i in range(n):
    gap = i % 2 == 1
    model = "perceptive" if gap or i % 4 == 2 else "blind"
    vx = float(rng.choice([.64, .74, .84, .94] if gap else [.50, .65, .80, .95]))
    yield dict(pair=i, model=model, scene="gap" if gap else "flat",
               course=(i//2) % len(COURSES) if gap else -1, vx=vx, seconds=7 if gap else 6,
               seed=int(rng.integers(2000, 2**31)), drive=DRIVES[int(rng.integers(len(DRIVES)))],
               profile=asdict(Profile(sensor_ms=int(rng.choice([0, 4, 8, 12])),
                   actuator_ms=int(rng.choice([4, 8, 12])), jitter_ms=4, motor_tau_ms=int(rng.choice([0, 4])),
                   scan_ms=int(rng.choice([0, 20, 40])) if gap else 0,
                   noise=True, bias=not gap, dropout=gap)))


def flags(case, intervention):
  args = Profile(**case["profile"]).flags(case["seed"]) + list(CONTROLLERS["terrain"])
  args += ["--drive-profile", case["drive"]]
  if case["scene"] == "gap":
    args += ["--occluded"]
    if intervention:
      args += ["--masked-scan"]
  else:
    args += ["--calibrate-gyro-checked"]
    if intervention:
      args += ["--fixture-error-mrad", "2"]
  return args


def score(path, case, gaps):
  with path.open() as f:
    columns = f.readline().strip().split(",")
  data = np.loadtxt(path, skiprows=1, delimiter=",", ndmin=1, usecols=[columns.index(k) for k in FIELDS],
                    dtype=[(k, "f8") for k in FIELDS])
  s = summarize(data, case["scene"], Profile(**case["profile"]),
                command=(case["seconds"], case["vx"]), gaps=gaps)
  contact = any(data[k].any() for k in ["left_wall", "right_wall", "left_pit", "right_pit"])
  return dict(passed=int(s["passed"]), clean=int(s["passed"] and not contact), contact=int(contact),
              fall=int(s["fall"]), stop=int(s["stop"]), ticks=len(data),
              mean_vx=s["mean_vx_after_1s"], lateral=s["max_lateral_m"], end_x=s["end_x_m"],
              assist_fraction=float(np.mean(data["cross_blend"] > 0)), csv_sha256=sha(path))


def aggregate(rows):
  by_case = {}
  for row in rows:
    index = row["pair"], row["treatment"]
    if index in by_case:
      raise ValueError("Duplicate trial")
    by_case[index] = row
  result = {}
  for scene in ("flat", "gap"):
    ids = {r["pair"] for r in rows if r["scene"] == scene}
    group = {"pairs": len(ids)}
    for treatment in (0, 1):
      trials = [by_case[i, treatment] for i in ids]
      if not trials or any(r["scene"] != scene or r["seed"] != by_case[r["pair"],0]["seed"] for r in trials):
        raise ValueError("Expected matched scenarios")
      group["candidate" if treatment else "control"] = {
        k: sum(r[k] for r in trials) for k in ("passed", "clean", "contact", "fall", "stop")}
    diff = [by_case[i,1]["passed"]-by_case[i,0]["passed"] for i in ids]
    group.update(gained=diff.count(1), lost=diff.count(-1))
    result[scene] = group
  return result


def run(build, models, out, n, jobs):
  import mujoco
  from mujoco_deploy_utils import build_deploy_scene
  from cpp_deploy.run_sil import CONFIG_KEYS
  import onnxruntime as ort

  out.mkdir(parents=True, exist_ok=False)
  plan = list(cases(n))
  meta = dict(complete=False, protocol_sha256=sha(Path(__file__)), models={}, scenes={},
              mujoco=mujoco.__version__, ort=ort.__version__,
              binary={f:sha(build/f) for f in ("g1_cpp_sim", "libg1_controller.so")}, plan=plan)
  with tempfile.TemporaryDirectory() as temp, ThreadPoolExecutor(max_workers=jobs) as pool:
    tmp = Path(temp)
    for name in ("blind", "perceptive"):
      model = name+".onnx"
      shutil.copyfile(models/model, tmp/model)
      meta["models"][name] = sha(tmp/model)
      opts = ort.SessionOptions()
      opts.intra_op_num_threads = opts.inter_op_num_threads = 1
      sess = ort.InferenceSession(str(tmp/model), opts, providers=["CPUExecutionProvider"])
      info = sess.get_modelmeta().custom_metadata_map
      (tmp/(name+".txt")).write_text("".join(f"{k}={info[k]}\n" for k in ("joint_names", *CONFIG_KEYS)))
    for idx, (w, off) in enumerate(((0,0), *COURSES), -1):
      m = build_deploy_scene("gap_28cm", w, gap_offset=off) if w else build_deploy_scene("flat")
      scene = tmp / f"{idx}.mjb"
      mujoco.mj_saveModel(m, str(scene), None)
      meta["scenes"][idx] = dict(sha256=sha(scene), gaps=gaps_from_model(m) if w else [])
    (out/"plan.json").write_text(json.dumps(meta, indent=2))

    def simulate(case):
      seen = []
      for arm in (0,1):
        idx, name = case["course"], case["model"]
        log = tmp / f"{case['pair']:04d}_{arm}.csv"
        args = [build/"g1_cpp_sim", tmp/f"{idx}.mjb", tmp/(name+".onnx"), tmp/(name+".txt"),
                str(case["seconds"]), str(case["vx"]), "0", "0", "0.73", log, *flags(case, arm)]
        subprocess.run(args, check=True, stdout=subprocess.PIPE)
        s = score(log, case, meta["scenes"][idx]["gaps"])
        seen.append(dict(**{k:v for k,v in case.items() if k!="profile"}, treatment=arm, **s))
      for arm in (0,1):
        log = tmp / f"{case['pair']:04d}_{arm}.csv"
        if case["pair"] < 4 or (seen[0]["passed"] and not seen[1]["passed"]):
          shutil.copyfile(log, out/log.name)
        log.unlink()
      return seen

    rows = []
    with (out/"pairs.csv").open("x", newline="") as f:
      for i, pair in enumerate(pool.map(simulate, plan)):
        if not rows:
          writer = csv.DictWriter(f, fieldnames=list(pair[0]), lineterminator="\n")
          writer.writeheader()
        writer.writerows(pair)
        rows.extend(pair)
        f.flush()
        if (i+1) % 20 == 0:
          print(i+1, "/", n, "pairs", flush=True)
    meta.update(complete=True, results_sha256=sha(out/"pairs.csv"), stats=aggregate(rows))
    (out/"summary.json").write_text(json.dumps(meta, indent=2, allow_nan=False))
    print(json.dumps(meta["stats"], indent=2))


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description=__doc__)
  for name in ("build-dir", "models-dir", "output-dir"):
    parser.add_argument("--"+name, type=Path, required=True)
  parser.add_argument("--jobs", type=int, default=4)
  parser.add_argument("--pairs", type=int, default=500)
  args = parser.parse_args()
  if args.pairs < 2 or args.pairs % 2:
    parser.error("Use an even number of pairs >= 2")
  run(args.build_dir.resolve(), args.models_dir, args.output_dir, args.pairs, args.jobs)
