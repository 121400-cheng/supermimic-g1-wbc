"""Paired virtual-clock SIL trials for uncalibrated actuator stress hypotheses.

Run from the repository root via python -m cpp_deploy.run_drive --help.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import onnxruntime as ort

from .run_sil import CONFIG_KEYS, CONTROLLERS, SCENES, Profile, model_config, run_episode, scene_file, sha

DRIVES = ("nominal", "speed", "deadzone", "friction", "thermal", "combined")


def check_report(data, mode, ticks):
  """Check the sidecar against the actual run, including early terminations."""
  n = 29 * ticks
  if data.get("schema") != 1 or data.get("profile") != mode or data.get("joint_ticks") != n:
    raise ValueError("Drive profile or sample count mismatch")
  for mechanism, counters in {
    "speed": ("speed_active", "speed_clipped"), "thermal": ("thermal_active", "thermal_clipped"),
    "friction": ("friction_active",), "deadzone": ("deadzone_zeroed",),
  }.items():
    bound = n if mode in (mechanism, "combined") else 0
    for key in counters:
      value = data[key]
      if type(value) is not int or not 0 <= value <= bound:
        raise ValueError(f"Invalid drive counter {key}")
      bound = value
  a, b = data["speed_clipped"], data["thermal_clipped"]
  clips = data["dynamic_clipped"]
  if type(clips) is not int or not max(a, b) <= clips <= min(n, a + b):
    raise ValueError("Inconsistent dynamic clipping count")
  for key, low, high in (("peak_output_ratio", 0, 1), ("peak_load_proxy", 0, 1),
                         ("min_speed_scale", 0.45, 1), ("min_thermal_scale", 0.55, 1)):
    if not math.isfinite(data[key]) or not low - 1e-12 <= data[key] <= high + 1e-12:
      raise ValueError(f"Invalid drive bound {key}")
  for key in ("speed", "thermal"):
    if bool(data[f"{key}_active"]) != (data[f"min_{key}_scale"] < 1):
      raise ValueError(f"Inconsistent {key} activation")
  if mode not in ("thermal", "combined") and data["peak_load_proxy"] != 0:
    raise ValueError("Unexpected thermal history")


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--build-dir", type=Path, required=True)
  parser.add_argument("--models", type=Path, nargs="+", required=True)
  parser.add_argument("--output-dir", type=Path, required=True)
  parser.add_argument("--controller", choices=CONTROLLERS, default="terrain")
  parser.add_argument("--motor-tau-ms", type=float, default=0)
  parser.add_argument("--scenes", nargs="+", choices=SCENES, default=list(SCENES))
  parser.add_argument("--profiles", nargs="+", choices=DRIVES[1:], default=DRIVES[1:],
                      help="Stress trials to pair with the always-included nominal baseline")
  args = parser.parse_args()
  if not 0 <= args.motor_tau_ms <= 100:
    parser.error("Expected --motor-tau-ms between 0 and 100")
  if any(len(v) != len(set(v)) for v in ([p.stem for p in args.models], args.scenes, args.profiles)):
    parser.error("Duplicate model stem, scene or profile")
  out, build = args.output_dir, args.build_dir.resolve()
  out.mkdir(parents=True, exist_ok=False)
  base = Profile(motor_tau_ms=args.motor_tau_ms)
  modes = ("nominal", *args.profiles)
  summary = {
    "scope": "uncalibrated actuator stress, simulation only", "complete": False,
    "controller": args.controller, "controller_flags": list(CONTROLLERS[args.controller]),
    "motor_tau_ms": args.motor_tau_ms, "profiles": modes, "scenes": args.scenes,
    "binary_sha256": {f: sha(build / f) for f in ("g1_cpp_sim", "libg1_controller.so")},
    "runner_sha256": sha(Path(__file__)), "models": {}, "scene_sha256": {}, "episodes": [],
  }
  for model in args.models:
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = opts.inter_op_num_threads = 1
    session = ort.InferenceSession(str(model), opts, providers=["CPUExecutionProvider"])
    dim, names, _ = model_config(session)
    meta = session.get_modelmeta().custom_metadata_map
    (out / f"{model.stem}.txt").write_text(
      "".join(f"{k}={meta[k]}\n" for k in ("joint_names", *CONFIG_KEYS)), encoding="utf-8")
    summary["models"][model.name] = {"dim": dim, "sha256": sha(model)}
    for scene in args.scenes:
      mjb = scene_file(scene, base, out)
      summary["scene_sha256"][mjb.name] = sha(mjb)
      for mode in modes:
        path = out / f"{model.stem}_{scene}_{mode}_11.drive.json"
        flags = [*CONTROLLERS[args.controller], "--drive-report", str(path)]
        if mode != "nominal":  # Exercise the unchanged default.
          flags.extend(["--drive-profile", mode])
        trial = run_episode(build, out, model, names, scene, mjb, mode, 11, False,
                            profile=base, controller=flags)
        drive = json.loads(path.read_text(encoding="utf-8"))
        check_report(drive, mode, trial["ticks"])
        trial.update(drive=drive, drive_report=path.name, drive_report_sha256=sha(path))
        summary["episodes"].append(trial)
        summary["complete"] = len(summary["episodes"]) == len(args.models) * len(args.scenes) * len(modes)
        (out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n",
                                          encoding="utf-8")


if __name__ == "__main__":
  main()
