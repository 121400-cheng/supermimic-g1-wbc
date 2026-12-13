"""Frozen evaluation set for a baseline and a candidate. No selection on this set."""

from __future__ import annotations

import argparse
import json
import tempfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path

import numpy as np
import onnxruntime as ort

from cpp_deploy.run_sil import CONFIG_KEYS, CONTROLLERS, PROFILES, Profile, model_config, run_episode, sha

# Two different commanded speeds per scene, three new seeds and different approach phases.
SEEDS = (101, 307, 509)
COURSES = ((0.22, -0.13), (0.26, 0.12), (0.28, -0.06))
DISTURBED = Profile(sensor_ms=6, actuator_ms=8, jitter_ms=4, motor_tau_ms=4, noise=True,
                    scan_period_ms=40, scan_ms=24, dropout=True)


def cases():
  for model in ("blind", "perceptive"):
    for vx in (0.55, 0.90):
      yield model, "flat", 0., 0., vx, "lag64", PROFILES["lag64"], SEEDS[0]
      for seed in SEEDS:
        yield model, "flat", 0., 0., vx, "bias", PROFILES["bias"], seed
        profile = DISTURBED if model == "perceptive" else Profile(
          sensor_ms=6, actuator_ms=8, jitter_ms=4, motor_tau_ms=4, noise=True)
        yield model, "flat", 0., 0., vx, "disturbed", profile, seed
  for width, offset in COURSES:
    for vx in (0.68, 0.86):
      for name in ("imu", "lag16"):
        yield "perceptive", "gap", width, offset, vx, name, PROFILES[name], SEEDS[0]
      for seed in SEEDS:
        yield "perceptive", "gap", width, offset, vx, "disturbed", DISTURBED, seed


def gaps_from_model(model):
  # Derive the score's clearance boundary directly from the compiled decks.
  def edge(i, direction):
    deck = model.geom(f"gap_deck_{i}")
    return float(deck.pos[0] + direction * deck.size[0])
  return [(edge(i, 1), edge(i + 1, -1)) for i in (0, 1)]


def stats(pairs):
  if not pairs:
    raise ValueError("No paired trials")
  return {
    "count": len(pairs),
    "gained": sum(not p["reference"]["passed"] and p["terrain"]["passed"] for p in pairs),
    "lost": sum(p["reference"]["passed"] and not p["terrain"]["passed"] for p in pairs),
    **{control: {
      "passes": sum(p[control]["passed"] for p in pairs),
      "falls": sum(p[control]["fall"] for p in pairs),
      "stops": sum(p[control]["stop"] for p in pairs),
      "completed": sum(p[control]["completed"] for p in pairs),
      "wall_contacts": sum(bool(p[control].get("wall_contact_feet")) for p in pairs),
      "mean_max_lateral_m": float(np.mean([p[control]["max_lateral_m"] for p in pairs])),
    } for control in ("reference", "terrain")},
  }


def run(build, models_dir, out, jobs):
  import mujoco
  from mujoco_deploy_utils import build_deploy_scene

  out.mkdir(parents=True, exist_ok=False)
  report = {"complete": False, "protocol_sha256": sha(Path(__file__)), "models": {},
            "mujoco": mujoco.__version__, "ort": ort.__version__,
            "binary_sha256": {f: sha(build / f) for f in ["g1_cpp_sim", "libg1_controller.so"]},
            "controller_flags": {k: list(flags) for k, flags in CONTROLLERS.items()},
            "scenes": {}, "pairs": []}
  names = {}
  for name in ("blind", "perceptive"):
    model = models_dir / (name + ".onnx")
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = opts.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(model), opts, providers=["CPUExecutionProvider"])
    dim, names[name], _ = model_config(sess)
    if dim != (934 if name == "blind" else 997):
      raise ValueError(f"Model dimension mismatch for {name}")
    meta = sess.get_modelmeta().custom_metadata_map
    (out / (name + ".txt")).write_text(
      "".join(f"{k}={meta[k]}\n" for k in ("joint_names", *CONFIG_KEYS)), encoding="utf-8")
    report["models"][name] = sha(model)

  with tempfile.TemporaryDirectory() as tmp, ThreadPoolExecutor(max_workers=jobs) as pool:
    scenes = {}
    for width, offset in ((0., 0.), *COURSES):
      m = build_deploy_scene("gap_28cm", width, gap_offset=offset) if width else build_deploy_scene("flat")
      path = Path(tmp) / f"width{width}_offset{offset}.mjb"
      gaps = gaps_from_model(m) if width else []
      mujoco.mj_saveModel(m, str(path), None)
      scenes[width, offset] = path, gaps
      report["scenes"][path.name] = dict(sha256=sha(path), gaps=gaps)

    def pair(indexed):
      i, (name, scene, width, offset, speed, label, profile, seed) = indexed
      path, gaps = scenes[width, offset]
      entry = dict(index=i, model=name, scene=scene, width=width, offset=offset, speed=speed,
                   label=label, params=asdict(profile), seed=seed)
      # Isolate the effect of the speed/height intervention with the same
      # seeds. On flat ground the blind model has no scan to act on.
      modes = ("reference", "terrain", "odometry") if scene == "gap" else ("reference", "terrain")
      for control in modes:
        entry[control] = run_episode(
          build, out, models_dir / (name + ".onnx"), names[name], scene, path, label, seed, False,
          controller=CONTROLLERS[control], profile=profile, command=(6 if scene == "flat" else 7, speed),
          gaps=gaps, prefix=f"{i:03d}_{control}_")
      return entry

    report["pairs"] = list(pool.map(pair, enumerate(cases())))
  report["stats"] = {scene: stats([p for p in report["pairs"] if p["scene"] == scene])
                     for scene in ("flat", "gap")}
  report["complete"] = True
  (out / "pairs.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
  print(json.dumps(report["stats"], indent=2))


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description=__doc__)
  for flag in ["build-dir", "models-dir", "output-dir"]:
    parser.add_argument("--" + flag, type=Path, required=True)
  parser.add_argument("--jobs", type=int, default=4)
  args = parser.parse_args()
  run(args.build_dir.resolve(), args.models_dir, args.output_dir, args.jobs)
