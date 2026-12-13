"""Five-riser G1 ascent matrix with independent first-step and summit support checks."""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np


SIDES = ("left", "right")
RISERS = 5
LOAD_N = 20.0
DWELL = 20  # 40 ms at 500 Hz
FIELDS = ("t", "x", "y", "survived", "stop", "vx_heading", "torso_tilt_deg", "trailing_ankle_x") + tuple(
  f"{s}_{field}" for s in SIDES for field in ("ankle_x", "sole_z", "support_x", "support_fz")
)


def sha(path):
  return hashlib.sha256(path.read_bytes()).hexdigest()


def first_dwell(mask, length=DWELL):
  """Return first index of a continuous bout. Brief impulses do not qualify."""
  if len(mask) < length:
    return None
  starts = np.flatnonzero(np.convolve(mask.astype(int), np.ones(length, dtype=int), "valid") == length)
  return int(starts[0]) if len(starts) else None


def diagnose(data, x0, tread, rise, ticks):
  if not (0 < len(data["t"]) <= ticks) or not all(np.isfinite(data[k]).all() for k in FIELDS):
    raise ValueError("Invalid telemetry")
  if not np.allclose(data["t"], np.arange(1, len(data["t"]) + 1) * 0.002, rtol=0, atol=1e-8):
    raise ValueError("Expected continuous 500 Hz telemetry")
  top = x0 + RISERS * tread
  supported = {}
  crossed = {}
  for side in SIDES:
    x = data[f"{side}_support_x"]
    loaded = (data[f"{side}_support_fz"] >= LOAD_N) & (np.abs(data["y"]) < 0.90)
    beyond = []
    for i in range(RISERS + 1):
      edge = x0 + i * tread
      # Use both the upward-load centroid and a height check to reject skimming
      # and bypasses. Later treads may satisfy earlier thresholds.
      high = data[f"{side}_sole_z"] >= min(i + 1, RISERS) * rise - 0.035
      beyond.append(first_dwell(loaded & (x >= edge + 0.01) & high))
    supported[side] = beyond
    crossed[side] = first_dwell(data[f"{side}_ankle_x"] >= x0, 1)

  def time_at(i):
    return float(data["t"][i]) if i is not None else None

  first = min(((v[0], s) for s, v in supported.items() if v[0] is not None), default=(None, None))
  reached = [max((i + 1 for i, k in enumerate(hits) if k is not None), default=0)
             for hits in supported.values()]
  failed = bool((data["survived"] == 0).any())
  stopped = bool(data["stop"].any())
  if len(data["t"]) < ticks and not (failed or stopped):
    raise ValueError("Unexplained early exit")
  max_lateral = float(np.abs(data["y"]).max())
  completed = (min(reached) == RISERS + 1 and not failed and not stopped and
               data["trailing_ankle_x"][-1] >= top and max_lateral < 0.90)
  before = (data["x"] >= x0 - 0.4) & (data["x"] < x0 - 0.1)
  return {
    "first_load_s": time_at(first[0]), "first_side": first[1],
    "first_ankle_cross_s": time_at(min((i for i in crossed.values() if i is not None), default=None)),
    "load_times_s": {s: [time_at(i) for i in hits] for s, hits in supported.items()},
    "levels_loaded": min(RISERS, max(reached)), "both_first": min(reached) >= 1,
    "both_summit": min(reached) == RISERS + 1, "completed": bool(completed),
    "fell": failed, "stopped": stopped, "end_s": float(data["t"][-1]),
    "end_x_m": float(data["x"][-1]), "max_lateral_m": max_lateral,
    "approach_vx": float(data["vx_heading"][before].mean()) if before.any() else None,
    "peak_torso_deg": float(data["torso_tilt_deg"].max()),
  }


def make_scene(path, x0, tread, rise):
  import mujoco
  from mjlab.scene import Scene
  from mjlab.tasks.registry import load_env_cfg
  import supermimic.tasks  # noqa: F401

  cfg = load_env_cfg("SuperMimic-MaxCoord-G1", play=True)
  spec = Scene(cfg.scene, device="cpu").spec
  for i in range(RISERS + 1):
    summit = i == RISERS
    length = 5.0 if summit else tread
    height = min(i + 1, RISERS) * rise
    spec.worldbody.add_geom(
      name="arch_summit" if summit else f"arch_up_{i}", type=mujoco.mjtGeom.mjGEOM_BOX,
      pos=[x0 + i * tread + length / 2, 0.0, height / 2], size=[length / 2, 1.4, height / 2],
      rgba=[0.84, 0.64, 0.24, 1.0] if summit else [0.24 + 0.08 * i, 0.50, 0.78, 1.0],
      contype=1, conaffinity=1, friction=[0.92, 0.005, 0.0001],
    )
  model = spec.compile()
  model.opt.timestep = 0.002
  mujoco.mj_saveModel(model, str(path), None)


def read_data(csv):
  with csv.open() as fp:
    keys = fp.readline().strip().split(",")
    rows = np.loadtxt(fp, delimiter=",", usecols=[keys.index(k) for k in FIELDS], ndmin=2)
  return dict(zip(FIELDS, rows.T))


def run(args):
  import mujoco
  import onnxruntime as ort
  from cpp_deploy.verify_replay import CONFIG_KEYS, model_config

  out = args.output_dir
  out.mkdir(parents=True, exist_ok=False)
  binary = args.build_dir / "g1_cpp_sim"
  models, scenes = {}, {}
  report = {
    "complete": False, "mujoco": mujoco.__version__, "ort": ort.__version__,
    "binary_sha256": sha(binary), "library_sha256": sha(args.build_dir / "libg1_controller.so"),
    "script_sha256": sha(Path(__file__)), "models": {}, "scenes": {}, "episodes": [],
  }
  for actor in args.actors:
    model = args.models_root / ("initial/blind.onnx" if actor == "blind" else f"{actor}/perceptive.onnx")
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = opts.inter_op_num_threads = 1
    session = ort.InferenceSession(str(model), opts, providers=["CPUExecutionProvider"])
    dim, _, _ = model_config(session)
    if dim != (934 if actor == "blind" else 997):
      raise ValueError("Unexpected policy input")
    meta = session.get_modelmeta().custom_metadata_map
    txt = out / f"{actor}.txt"
    txt.write_text("".join(f"{k}={meta[k]}\n" for k in ("joint_names", *CONFIG_KEYS)), encoding="utf-8")
    models[actor] = (model, txt)
    report["models"][actor] = {"path": str(model), "sha256": sha(model), "meta_sha256": sha(txt)}
  reuse = json.loads((args.reuse_scenes / "summary.json").read_text()) if args.reuse_scenes else None
  for height, approach, width in itertools.product(args.heights_cm, args.approaches_cm, args.treads_cm):
    path = out / f"h{height}_x{approach}_w{width}.mjb"
    if reuse is None:
      make_scene(path, approach / 100, width / 100, height / 100)
    else:
      path = args.reuse_scenes / path.name
      if not reuse["complete"] or sha(path) != reuse["scenes"][path.name]:
        raise ValueError("Cannot reuse an unverified scene")
    scenes[(height, approach, width)] = path
    report["scenes"][path.name] = sha(path)

  def episode(job):
    (h, x, w), v, actor, pelvis, lag = job
    mjb = scenes[(h, x, w)]
    model, txt = models[actor]
    csv = out / f"{mjb.stem}_v{v}_{actor}_p{pelvis}_d{lag}.csv"
    # Equal requested travel distance at each speed plus half a second for startup.
    duration = math.ceil(10 * (x + RISERS * w + 90) / v + 5) / 10
    options = ["--imu-heading", "--sensor-ms", str(lag // 2), "--actuator-ms", str(lag // 2)]
    cli = [str(p) for p in (binary, mjb, model, txt, duration, v / 100, 0, 0, pelvis / 100, csv, *options)]
    subprocess.run(cli, check=True, stdout=subprocess.PIPE, text=True)
    result = diagnose(read_data(csv), x / 100, w / 100, h / 100, round(500 * duration))
    result.update(height_cm=h, approach_cm=x, tread_cm=w, speed_cm_s=v, actor=actor,
                  pelvis_cm=pelvis, lag_ms=lag, cli=cli, csv=csv.name, csv_sha256=sha(csv))
    if result["completed"]:
      print("summit", csv.name, flush=True)
    return result

  def save():
    (out / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")

  jobs = itertools.product(scenes, args.speeds_cm_s, args.actors, args.pelvis_cm, args.lag_ms)
  with ThreadPoolExecutor(args.jobs) as pool:
    for row in pool.map(episode, jobs):
      report["episodes"].append(row)
      if len(report["episodes"]) % 10 == 0:
        save()
  report["complete"] = True
  save()
  print(f"{sum(r['completed'] for r in report['episodes'])}/{len(report['episodes'])} completed")


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description=__doc__)
  for k in ("build-dir", "models-root", "output-dir"):
    parser.add_argument(f"--{k}", type=Path, required=True)
  parser.add_argument("--actors", choices=("initial", "control", "robust", "blind"), nargs="+",
                      default=["initial", "control", "robust"])
  parser.add_argument("--jobs", type=int, default=2, choices=(1, 2, 3))
  parser.add_argument("--reuse-scenes", type=Path, help="Check and reuse MJB files from a previous complete run.")
  for key, default in (
    ("heights-cm", [2, 5, 8, 12, 15]), ("approaches-cm", [105]), ("treads-cm", [34]),
    ("speeds-cm-s", [45, 65, 85, 105]), ("pelvis-cm", [73]), ("lag-ms", [0]),
  ):
    parser.add_argument(f"--{key}", type=int, nargs="+", default=default)
  args = parser.parse_args()
  for k in ("heights_cm", "approaches_cm", "treads_cm", "speeds_cm_s", "pelvis_cm", "lag_ms", "actors"):
    values = getattr(args, k)
    if len(values) != len(set(values)):
      parser.error(f"Duplicate {k}")
    if k != "actors" and min(values) < (0 if k == "lag_ms" else 1):
      parser.error(f"Invalid {k}")
  if any(ms % 4 for ms in args.lag_ms):
    parser.error("Total latency must split into two equal multiples of 2 ms")
  run(args)
