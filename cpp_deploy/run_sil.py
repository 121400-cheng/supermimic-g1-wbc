"""Offline G1 software-in-the-loop checks. Never sends or receives DDS packets.

From the repository root with mjlab/SuperMimic installed:
python -m cpp_deploy.run_sil --build-dir build_cpp --models runs/aligned/*.onnx --output-dir runs/sil
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import subprocess
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import onnxruntime as ort

if __package__:
  from .gap_diagnostics import DEFAULT_GAPS, diagnose_gap
  from .verify_replay import CONFIG_KEYS, model_config, verify
else:
  from gap_diagnostics import DEFAULT_GAPS, diagnose_gap
  from verify_replay import CONFIG_KEYS, model_config, verify


@dataclass(frozen=True)
class Profile:
  # Stress hypotheses only. No measured G1 latencies or physical distributions.
  heading: bool = True
  sensor_ms: int = 0
  actuator_ms: int = 0
  scan_ms: int = 0
  scan_period_ms: int = 20
  noise: bool = False
  bias: bool = False
  dropout: bool = False
  scan_mode: str = "terrain"
  async_clock: bool = False
  freeze: str = ""
  mass_scale: float = 1.0
  friction_scale: float = 1.0
  motor_tau_ms: float = 0
  jitter_ms: int = 0
  drop_at_ms: int = -1
  drop_ms: int = 0
  source_timeout_ms: int = 120
  send_timeout_ms: int = 60

  def flags(self, seed):
    args = ["--seed", str(seed), "--sensor-ms", str(self.sensor_ms), "--actuator-ms", str(self.actuator_ms),
            "--scan-ms", str(self.scan_ms), "--scan-period-ms", str(self.scan_period_ms)]
    if self.heading:
      args.append("--imu-heading")
    if self.noise:
      args.append("--noise")
    if self.bias:
      args.append("--bias")
    if self.dropout:
      args.append("--dropout")
    if self.scan_mode != "terrain":
      args.extend(["--scan-mode", self.scan_mode])
    if self.async_clock:
      args.append("--async")
    if self.freeze:
      flag = {"state": "--freeze-ms", "scan": "--freeze-scan-ms", "command": "--freeze-command-ms"}
      args.extend([flag[self.freeze], "1000"])
    args.extend(["--motor-tau-ms", str(self.motor_tau_ms), "--jitter-ms", str(self.jitter_ms),
                 "--source-timeout-ms", str(self.source_timeout_ms), "--send-timeout-ms", str(self.send_timeout_ms)])
    if self.drop_at_ms >= 0:
      args.extend(["--drop-at-ms", str(self.drop_at_ms), "--drop-ms", str(self.drop_ms)])
    return args


PROFILES = {
  "open": Profile(heading=False),
  "imu": Profile(),
  "lag4": Profile(sensor_ms=2, actuator_ms=2),
  "lag8": Profile(sensor_ms=4, actuator_ms=4),
  "lag16": Profile(sensor_ms=8, actuator_ms=8),
  "lag24": Profile(sensor_ms=12, actuator_ms=12),
  "lag64": Profile(sensor_ms=32, actuator_ms=32),
  "scan": Profile(scan_ms=30, scan_period_ms=40),
  "zero": Profile(scan_mode="zero"),
  "shuffle": Profile(scan_mode="shuffle"),
  "missing": Profile(dropout=True),
  "bias": Profile(bias=True),
  "noisy": Profile(noise=True),
  "combined": Profile(sensor_ms=4, actuator_ms=4, scan_ms=30, scan_period_ms=40, noise=True),
  "heavy": Profile(mass_scale=1.1),
  "slip": Profile(friction_scale=0.6),
  "stale": Profile(freeze="state", actuator_ms=4),
  "stale_scan": Profile(freeze="scan", actuator_ms=4),
  "async": Profile(async_clock=True),
  "async_combined": Profile(sensor_ms=4, actuator_ms=4, scan_ms=30, scan_period_ms=40, noise=True, async_clock=True),
}
REFERENCE_PROFILES = tuple(PROFILES)
PROFILES.update({
  "motor4": Profile(motor_tau_ms=4),
  "jitter": Profile(sensor_ms=4, actuator_ms=8, jitter_ms=6),
  "burst": Profile(sensor_ms=4, actuator_ms=8, drop_at_ms=1200, drop_ms=20),
  "stale_command": Profile(actuator_ms=8, freeze="command"),
  "expired_source": Profile(sensor_ms=32, actuator_ms=32, source_timeout_ms=60),
})
SCENES = {"flat": (6, 0.75), "gap": (7, 0.80)}
CONTROLLERS = {
  "reference": (),
  "odometry": ("--feedback",),
  "terrain": ("--feedback", "--cross-vx", "1.1", "--cross-height", "0.72", "--approach", "0.75"),
}
TRACE = np.dtype([
  ("now_us", "<u8"), ("timestamp_us", "<u8"), ("projected_gravity", "<f4", 3),
  ("imu_ang_vel", "<f4", 3), ("q", "<f4", 29), ("dq", "<f4", 29), ("cmd", "<f4", 4),
  ("scan", "<f4", 63), ("scan_timestamp_us", "<u8"), ("raw_action", "<f4", 29), ("q_des", "<f4", 29),
])


def sha(path):
  return hashlib.sha256(path.read_bytes()).hexdigest()


def summarize(data, scene, profile, *, command=None, gaps=DEFAULT_GAPS):
  """Apply fixed simulation-only targets. Survival and task success are separate."""
  seconds, speed = command or SCENES[scene]
  n = len(data)
  if not n or not all(np.isfinite(data[key]).all() for key in data.dtype.names):
    raise ValueError("Missing or non-finite telemetry")
  if not np.allclose(data["t"], (np.arange(n) + 1) / 500, rtol=0, atol=1e-8):
    raise ValueError("500 Hz tick discontinuity")
  stop = bool(data["stop"].any())
  fall = not bool(data["survived"].all())
  completed = n == seconds * 500 and not fall and not stop
  drift = float(np.max(np.abs(data["y"])))
  v = float(data["vx_heading"][500:].mean()) if n > 500 else None
  cleared = None if scene == "flat" else bool(completed and (data["trailing_ankle_x"][-500:] > gaps[-1][-1]).all())
  if profile.freeze == "command":
    passed = (stop and not fall and data["rx_fault"][-1] and (n - 1) * 2 == 1000 + profile.send_timeout_ms
              and data["send_age_us"][-1] == (profile.send_timeout_ms + 2) * 1000)
  elif profile.source_timeout_ms < profile.sensor_ms + profile.actuator_ms:
    passed = (stop and not fall and data["rx_fault"][-1] and (n - 1) * 2 == profile.source_timeout_ms + 2
              and data["applied_age_us"][-1] == (profile.source_timeout_ms + 2) * 1000)
  elif profile.freeze:
    # Frozen at 1000 ms. Last samples at 998 ms and 980 ms respectively.
    # Strictly over 60/80 ms first happens at t=1060/1062 ms, before physics advances.
    expected = 1060000 if profile.freeze == "state" else 1062000
    age = data["sensor_age_us" if profile.freeze == "state" else "scan_age_us"][-1]
    passed = stop and not fall and (n - 1) * 2000 == expected and age == (62000 if profile.freeze == "state" else 82000)
  else:
    passed = (completed and drift <= 0.25 and abs(v - speed) <= 0.15 and
              data["x"][-1] >= 0.70 * seconds * speed and cleared is not False)
  return {
    "passed": bool(passed), "completed": completed, "fall": fall, "stop": stop,
    "stop_at_ms": 2 * (n - 1) if stop else None, "ticks": n, "sim_s": n / 500,
    "end_x_m": float(data["x"][-1]), "max_lateral_m": drift, "end_yaw_rad": float(data["yaw"][-1]),
    "mean_vx_after_1s": v, "both_ankles_past_gap_last_s": cleared,
    "peak_torque_request_over_limit": float(data["peak_ratio"].max()),
    "saturated_joint_fraction": float(data["saturated"].sum() / (29 * n)),
    "last_policy_seq": int(data["policy_seq"][-1]),
    "max_sensor_age_us": int(data["sensor_age_us"].max()), "max_action_age_us": int(data["action_age_us"].max()),
    "max_scan_age_us": int(data["scan_age_us"].max()),
    "max_applied_age_us": int(data["applied_age_us"].max()),
    "late_by_period_ticks": int((data["late_us"] >= 2000).sum()) if profile.async_clock else None,
    "p99_late_us": float(np.percentile(data["late_us"], 99)) if profile.async_clock else None,
  }


def scene_file(scene, profile, directory):
  import mujoco
  from mujoco_deploy_utils import build_deploy_scene

  # Scale both sides of contacts. Changing only the floor can leave pair friction unchanged.
  path = directory / f"{scene}_mass{profile.mass_scale}_friction{profile.friction_scale}.mjb"
  if not path.exists():
    m = build_deploy_scene("gap_28cm", 0.26) if scene == "gap" else build_deploy_scene("flat", 0.0)
    if profile.mass_scale != 1.0:
      robot = m.body_rootid == m.body("robot/pelvis").id
      if not robot.any():
        raise ValueError("Missing floating-base G1")
      m.body_mass[robot] *= profile.mass_scale
      m.body_inertia[robot] *= profile.mass_scale
      mujoco.mj_setConst(m, mujoco.MjData(m))
    if profile.friction_scale != 1.0:
      m.geom_friction[:, 0] *= profile.friction_scale
      m.pair_friction[:, :2] *= profile.friction_scale
    mujoco.mj_saveModel(m, str(path), None)
  return path


def run_episode(build, out, model, names, scene, mjb, name, seed, record, *,
                controller=(), profile=None, command=None, gaps=DEFAULT_GAPS, prefix=""):
  profile = profile or PROFILES[name]
  stem = f"{prefix}{model.stem}_{scene}_{name}_{seed}"
  csv = out / f"{stem}.csv"
  seconds, vx = command or SCENES[scene]
  args = [build / "g1_cpp_sim", mjb, model, out / f"{model.stem}.txt",
          str(seconds), str(vx), "0", "0", "0.73", csv, *profile.flags(seed),
          *(controller if profile.heading else ())]
  if record:
    temp = out / f"{stem}.bin"
    args.extend(["--trace", temp])
  proc = subprocess.run(args, stdout=subprocess.PIPE, text=True, check=True)
  data = np.genfromtxt(csv, delimiter=",", names=True, ndmin=1)
  result = summarize(data, scene, profile, command=command, gaps=gaps)
  if np.any(np.diff(data["packet_seq"]) < 0):
    raise ValueError("Received a reordered motor command")
  result.update(link_reason=proc.stdout.strip().split("link=")[-1], dropped=int(data["dropped"][-1]),
                rejected=int(data["rejected"][-1]), max_send_age_us=int(data["send_age_us"].max()),
                max_torso_tilt_deg=float(data["torso_tilt_deg"].max()),
                odometry_active_fraction=float(data["odom_valid"].mean()))
  if profile.freeze == "command":
    result["passed"] &= result["link_reason"] == "send_timeout"
  if name == "expired_source":
    result["passed"] &= result["link_reason"] == "source_timeout"
  if scene == "gap":
    diagnostic = diagnose_gap(data, gaps)
    path = out / f"{stem}.contacts.json"
    path.write_text(json.dumps(diagnostic, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    result.update(contacts=path.name, failure_reasons=diagnostic["failure_reasons"],
                  wall_contact_feet=diagnostic["wall_contact_feet"],
                  pit_contact_feet=diagnostic["pit_contact_feet"])
  result.update(model=model.name, scene=scene, profile=name, seed=seed, csv=csv.name,
                scene_file=mjb.name, csv_sha256=sha(csv), cpp=proc.stdout.strip())
  if record and not result["stop"]:
    if temp.stat().st_size != TRACE.itemsize * len(data):
      raise ValueError("Trace length does not match telemetry")
    frames = np.fromfile(temp, dtype=TRACE)
    path = out / f"{stem}.npz"
    np.savez_compressed(path, joint_names=np.asarray(names), **{key: frames[key] for key in TRACE.names})
    result["trace"] = path.name
    result["replay"] = verify(build / "g1_replay", model, path)
    temp.unlink()  # Only the transient file produced for this verified trace.
  print(f"{stem}: {'PASS' if result['passed'] else 'FAIL'} t={result['sim_s']:.3f} "
        f"x={result['end_x_m']:.3f} |y|max={result['max_lateral_m']:.3f} "
        f"fall={result['fall']} stop={result['stop']}", flush=True)
  return result


def main():
  import mujoco

  ap = argparse.ArgumentParser(description=__doc__)
  ap.add_argument("--build-dir", type=Path, required=True)
  ap.add_argument("--models", type=Path, nargs="+", required=True)
  ap.add_argument("--output-dir", type=Path, required=True)
  ap.add_argument("--scenes", nargs="+", choices=SCENES, default=list(SCENES))
  ap.add_argument("--profiles", nargs="+", choices=PROFILES, default=list(REFERENCE_PROFILES))
  ap.add_argument("--controller", choices=CONTROLLERS, default="reference")
  ap.add_argument("--jobs", type=int, default=1, help="Virtual clock workers. Async tests always run alone.")
  ap.add_argument("--seeds", nargs="+", type=int, default=[11, 29, 47])
  ap.add_argument("--record", nargs="*", choices=PROFILES, default=["imu", "combined", "lag16", "zero"],
                  help="Save NPZ and run independent replay. Virtual clock nonfault runs only.")
  ap.add_argument("--require-pass", action="store_true", help="Fail the command if any chosen task fails")
  args = ap.parse_args()
  if args.jobs < 1:
    ap.error("Expected a positive number of jobs")
  if len({m.stem for m in args.models}) != len(args.models):
    ap.error("Select models with distinct filenames")
  if any(len(v) != len(set(v)) for v in [args.seeds, args.scenes, args.profiles]):
    ap.error("Duplicate seed, scene or profile")
  if any(not 0 <= s <= 0xFFFFFFFF for s in args.seeds):
    ap.error("Seeds must fit uint32")
  out, build = args.output_dir, args.build_dir.resolve()
  out.mkdir(exist_ok=False, parents=True)
  report = {
    "scope": "simulation only, uncalibrated", "mujoco": mujoco.__version__, "ort": ort.__version__,
    "complete": False, "seeds": args.seeds,
    "controller": args.controller, "controller_flags": list(CONTROLLERS[args.controller]),
    "runner_sha256": sha(Path(__file__)),
    "binary_sha256": {f: sha(build / f) for f in ["g1_cpp_sim", "g1_replay", "libg1_controller.so"]},
    "models": {}, "scene_sha256": {}, "commands": {s: {"duration_s": SCENES[s][0],
      "cmd": [SCENES[s][1], 0, 0, 0.73]} for s in args.scenes},
    "profiles": {p: asdict(PROFILES[p]) for p in args.profiles}, "episodes": [],
  }
  with tempfile.TemporaryDirectory() as tmp, ThreadPoolExecutor(max_workers=args.jobs) as pool:
    pending, paced = [], []
    for model in args.models:
      opts = ort.SessionOptions()
      opts.intra_op_num_threads = opts.inter_op_num_threads = 1
      session = ort.InferenceSession(str(model), opts, providers=["CPUExecutionProvider"])
      dim, names, _ = model_config(session)
      meta = session.get_modelmeta().custom_metadata_map
      (out / f"{model.stem}.txt").write_text(
        "".join(f"{k}={meta[k]}\n" for k in ("joint_names", *CONFIG_KEYS)), encoding="utf-8")
      report["models"][model.name] = {"sha256": sha(model), "dim": dim}
      for scene in args.scenes:
        for p in args.profiles:
          profile = PROFILES[p]
          if dim == 934 and p in ("scan", "stale_scan", "zero", "shuffle", "missing"):
            continue
          if (profile.freeze or p == "expired_source") and scene != "flat":
            continue
          mjb = scene_file(scene, profile, Path(tmp))
          if mjb.name not in report["scene_sha256"]:
            report["scene_sha256"][mjb.name] = sha(mjb)
          stochastic = profile.noise or profile.bias or profile.dropout or profile.scan_mode == "shuffle" or profile.jitter_ms
          for seed in args.seeds if stochastic else args.seeds[:1]:
            record = p in args.record and not profile.async_clock and not profile.freeze and p != "expired_source"
            job = (build, out, model, names, scene, mjb, p, seed, record)
            (paced if profile.async_clock else pending).append(job)
    def execute(job):
      return run_episode(*job, controller=CONTROLLERS[args.controller])
    for batch in (pool.map(execute, pending), map(execute, paced)):
      for result in batch:
        report["episodes"].append(result)
        (out / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
  if not report["episodes"]:
    ap.error("No compatible profiles for the requested models and scenes")
  report["complete"] = True
  (out / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
  if args.require_pass and not all(r["passed"] for r in report["episodes"]):
    raise SystemExit(2)


if __name__ == "__main__":
  main()
