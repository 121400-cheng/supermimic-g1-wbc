"""Compare C++ controller replay with an independent Python/ORT reference.

Example: python cpp_deploy/verify_replay.py --binary build_cpp/g1_replay

Optional --trace NPZ contains the sensor inputs to a single 500 Hz episode:
timestamp_us[N], projected_gravity[N,3], imu_ang_vel[N,3], q[N,29] (absolute),
dq[N,29], cmd[N,4] and, for a 997-input model, scan[N,63] (row-major 7x9).
Joints follow ONNX metadata order. An optional joint_names[29] checks the order.
now_us[N] defaults to 0, 2000, ... . Sensor timestamps may lag or repeat.
An optional scan_timestamp_us[N] enables the independent scan freshness check
for 997-input traces. All timestamps are integer microseconds on the same clock.
Optional float32 raw_action[N,29] and q_des[N,29] are compared with the C++
outputs at every tick, before actuator delay or simulator clipping.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import struct
import subprocess
import tempfile
from collections import deque
from pathlib import Path

import numpy as np
import onnxruntime as ort


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODELS = [
  ROOT / "results/onnx/policy_unified_flagship_g1.onnx",
  ROOT / "results/onnx/policy_perceptive_g1.onnx",
]
SEED = 2026
ATOL = 1e-5
NO_SCAN_TIMESTAMP = np.iinfo(np.uint64).max
FIELDS = {"projected_gravity": 3, "imu_ang_vel": 3, "q": 29, "dq": 29, "cmd": 4}
CONFIG_KEYS = ("default_joint_pos", "action_scale", "joint_stiffness", "joint_damping")
OUTPUT = np.dtype([("policy_ticks", "<u8"), ("estop", "<u4"), ("raw_action", "<f4", 29), ("q_des", "<f4", 29)])


def model_config(session):
  inp, = session.get_inputs()
  out, = session.get_outputs()
  if (inp.name != "obs" or inp.shape not in ([1, 934], [1, 997]) or
      out.name != "actions" or out.shape != [1, 29] or inp.type != out.type or inp.type != "tensor(float)"):
    raise ValueError("Expected float32 obs[1,934 or 997] -> actions[1,29]")
  meta = session.get_modelmeta().custom_metadata_map
  names = [name.strip() for name in meta["joint_names"].split(",")]
  config = np.array([meta[key].split(",") for key in CONFIG_KEYS], dtype="<f4")
  if len(names) != 29 or len(set(names)) != 29 or not all(names):
    raise ValueError("Expected 29 distinct joint names")
  if config.shape != (4, 29) or not np.isfinite(config).all():
    raise ValueError("Expected 29 finite values per ONNX configuration field")
  return inp.shape[1], names, config


def synthetic_trace(default_q, n=240):
  rng = np.random.default_rng(SEED)
  g = rng.normal(0, 0.02, (n, 3)) + [0, 0, -1]
  scan = rng.uniform(-0.11, 0.14, (n, 63))
  scan[:50] = 0                      # exercise both inactive and active residuals
  return {
    "timestamp_us": np.arange(n) * 2000,
    "scan_timestamp_us": np.arange(n) * 2000,
    "projected_gravity": g / np.linalg.norm(g, axis=1, keepdims=True),
    "imu_ang_vel": rng.normal(0, 0.2, (n, 3)),
    "q": default_q + rng.normal(0, 0.055, (n, 29)),
    "dq": rng.normal(0, 0.6, (n, 29)),
    "cmd": rng.uniform([0.2, -0.1, -0.2, 0.6], [0.8, 0.1, 0.2, 0.75], (n, 4)),
    "scan": scan,
  }


def validate_timestamps(key, ts, clock):
  if (ts.shape != clock.shape or ts.dtype.kind not in "iu" or (ts < 0).any()
      or (ts > clock).any() or (ts[1:] < ts[:-1]).any()):
    raise ValueError(f"{key} must contain {len(clock)} monotone integers between 0 and now_us")


def pack_frames(trace, dim, names):
  fields = FIELDS | ({"scan": 63} if dim == 997 else {})
  missing = (set(fields) | {"timestamp_us"}) - set(trace.keys())
  if missing:
    raise ValueError(f"Trace is missing {sorted(missing)}")
  if "joint_names" in trace and trace["joint_names"].astype(str).tolist() != names:
    raise ValueError("Trace joint_names do not match the ONNX order")
  ts = trace["timestamp_us"]
  if ts.ndim != 1 or not len(ts):
    raise ValueError("timestamp_us must be a nonempty vector")
  clock = np.arange(len(ts), dtype=np.uint64) * 2000
  if "now_us" in trace and not np.array_equal(trace["now_us"], clock):
    raise ValueError("now_us must start at 0 and advance by 2000 us per frame")
  validate_timestamps("timestamp_us", ts, clock)
  dtype = [("timestamp_us", "<u8"), ("now_us", "<u8")] + [(k, "<f4", w) for k, w in fields.items()]
  if dim == 997:
    dtype.append(("scan_timestamp_us", "<u8"))
  frames = np.empty(len(ts), dtype=dtype)
  frames["timestamp_us"], frames["now_us"] = ts, clock
  if dim == 997:
    if "scan_timestamp_us" in trace:
      scan_ts = trace["scan_timestamp_us"]
      validate_timestamps("scan_timestamp_us", scan_ts, clock)
      frames["scan_timestamp_us"] = scan_ts
    else:
      frames["scan_timestamp_us"] = NO_SCAN_TIMESTAMP
  for key, width in fields.items():
    values = np.asarray(trace[key], dtype="<f4")
    if values.shape != (len(ts), width) or not np.isfinite(values).all():
      raise ValueError(f"Expected finite {key}[{len(ts)},{width}]")
    frames[key] = values
  return frames


def recorded_outputs(trace, n):
  recorded = {}
  for key in ("raw_action", "q_des"):
    if key in trace:
      array = trace[key]
      if (array.shape != (n, 29) or array.dtype.kind != "f" or array.itemsize != 4
          or not np.isfinite(array).all()):
        raise ValueError(f"Expected finite float32 {key}[{n},29]")
      recorded[key] = array
  return recorded


def fault_cases(first_frame):
  """Independent episodes. Follow each single fault with good frames past the next policy tick."""
  cases = {}
  perceptive = "scan" in first_frame.dtype.names
  trigger_ticks = {"stale": 31, "future": 7, "backwards": 7, "q": 7, "dq": 7, "cmd": 7}
  if perceptive:
    trigger_ticks.update(scan=7, stale_scan=41)
  for name, tick in trigger_ticks.items():
    episode = np.repeat(first_frame, tick + 12)
    episode["now_us"] = np.arange(len(episode)) * 2000
    episode["timestamp_us"] = episode["now_us"]
    if perceptive:
      episode["scan_timestamp_us"] = episode["now_us"]
    if name == "stale":
      # Repeated frames are allowed through 60 ms. At 62 ms the state expires.
      episode["timestamp_us"][:tick + 1] = 0
    elif name == "stale_scan":
      # Keep proprioception current. A repeated scan expires after 80 ms.
      episode["scan_timestamp_us"][:tick + 1] = 0
    elif name == "future":
      episode["timestamp_us"][tick] += 1
    elif name == "backwards":
      episode["timestamp_us"][tick] -= 2001
    else:
      episode[name][tick, -1] = np.inf if name in ("scan", "dq") else np.nan
    cases[name] = (episode, tick)
  return cases


def reference(session, frames, config):
  """Build time-ordered samples at 50 Hz, then flatten each sensor term separately."""
  default_q, scale = config[:2]
  action = np.zeros(29, dtype=np.float32)
  history = deque(maxlen=10)
  for tick, row in enumerate(frames):
    obs = None
    if tick % 10 == 0:
      sample = (row["projected_gravity"], row["imu_ang_vel"], row["q"] - default_q, row["dq"], action)
      history.extend([sample] * (10 if tick == 0 else 1))
      parts = [np.concatenate(column) for column in zip(*history)]
      parts.append(row["cmd"])
      if "scan" in row.dtype.names:
        parts.append(row["scan"])
      obs = np.concatenate(parts)
      action = session.run(["actions"], {"obs": obs[None, :]})[0][0]
    yield obs, action, default_q + scale * action


def compare(stream, session, frames, config, faults, recorded=None):
  recorded = recorded or {}
  errors = dict(observation=0.0, raw_action=0.0, q_des=0.0)
  errors.update({f"recorded_{name}": 0.0 for name in recorded})
  for tick, (obs, action, target) in enumerate(reference(session, frames, config)):
    row = np.frombuffer(stream.read(OUTPUT.itemsize), dtype=OUTPUT, count=1)[0]
    if row["estop"] or row["policy_ticks"] != tick // 10 + 1:
      raise AssertionError(f"Unexpected controller state at tick {tick}: "
                           f"estop={row['estop']}, policy_ticks={row['policy_ticks']}")
    checks = [("raw_action", row["raw_action"], action), ("q_des", row["q_des"], target)]
    checks.extend((f"recorded_{name}", row[name], values[tick]) for name, values in recorded.items())
    if obs is not None:
      actual = np.frombuffer(stream.read(obs.nbytes), dtype="<f4", count=len(obs))
      checks.insert(0, ("observation", actual, obs))
    for name, actual, expected in checks:
      diff = np.abs(actual - expected)
      idx = int(diff.argmax())
      if not np.isfinite(diff[idx]) or diff[idx] > ATOL:
        raise AssertionError(f"tick {tick} {name}[{idx}] C++={actual[idx]} expected={expected[idx]}")
      errors[name] = max(errors[name], float(diff[idx]))

  dim = session.get_inputs()[0].shape[1]
  for name, (episode, first_fault) in faults.items():
    for tick in range(len(episode)):
      row = np.frombuffer(stream.read(OUTPUT.itemsize), dtype=OUTPUT, count=1)[0]
      if row["estop"] != int(tick >= first_fault):
        raise AssertionError(f"Fault {name} at tick {tick}: expected stop latched from tick {first_fault}")
      if not np.isfinite(row["raw_action"]).all() or not np.isfinite(row["q_des"]).all():
        raise AssertionError(f"Fault {name} at tick {tick}: non-finite output")
      expected_ticks = min(tick, first_fault - 1) // 10 + 1
      if row["policy_ticks"] != expected_ticks:
        raise AssertionError(f"Fault {name} at tick {tick}: expected {expected_ticks} policy calls")
      if tick % 10 == 0 and tick < first_fault:
        stream.read(4 * dim)
  if stream.read(1):
    raise ValueError("Unexpected trailing C++ replay outputs")
  return errors


def verify(binary, model, trace_path=None):
  options = ort.SessionOptions()
  options.intra_op_num_threads = options.inter_op_num_threads = 1
  session = ort.InferenceSession(str(model), sess_options=options, providers=["CPUExecutionProvider"])
  dim, names, config = model_config(session)
  recorded = {}
  if trace_path:
    with np.load(trace_path, allow_pickle=False) as trace:
      frames = pack_frames(trace, dim, names)
      recorded = recorded_outputs(trace, len(frames))
  else:
    frames = pack_frames(synthetic_trace(config[0]), dim, names)
  faults = fault_cases(frames[:1])
  with tempfile.TemporaryDirectory() as tmp:
    src, dst = Path(tmp) / "frames.bin", Path(tmp) / "outputs.bin"
    with src.open("wb") as f:
      f.write(struct.pack("<4sII", b"G1R2", dim, 1 + len(faults)))
      f.write(config.tobytes())
      for episode in [frames] + [case[0] for case in faults.values()]:
        f.write(struct.pack("<I", len(episode)))
        episode.tofile(f)
    proc = subprocess.run([str(binary.resolve()), str(model), str(src), str(dst)],
                          stdout=subprocess.PIPE, text=True, check=True)
    with dst.open("rb") as stream:
      errors = compare(stream, session, frames, config, faults, recorded)
  max_scan_age = None
  if dim == 997 and frames["scan_timestamp_us"][0] != NO_SCAN_TIMESTAMP:
    max_scan_age = int((frames["now_us"] - frames["scan_timestamp_us"]).max())
  return {
    "model": model.name, "model_sha256": hashlib.sha256(model.read_bytes()).hexdigest(),
    "sensor_frames_sha256": hashlib.sha256(frames).hexdigest(),
    "input_dim": dim, "ort_cpp": proc.stdout.strip(), "ort_python": ort.__version__,
    "ticks": len(frames), "policy_ticks": (len(frames) + 9) // 10,
    "max_sensor_age_us": int((frames["now_us"] - frames["timestamp_us"]).max()),
    "max_scan_age_us": max_scan_age,
    "max_abs_diff": errors, "fault_latched_from_tick": {key: case[1] for key, case in faults.items()},
    "passed": True,
  }


def main():
  parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  parser.add_argument("--binary", type=Path, required=True, help="Path to g1_replay")
  parser.add_argument("--models", type=Path, nargs="+", default=DEFAULT_MODELS)
  parser.add_argument("--trace", type=Path, help="Optional 500 Hz sensor NPZ")
  parser.add_argument("--output", type=Path, help="Optional path to save the JSON report")
  args = parser.parse_args()
  report = {
    "trace": args.trace.name if args.trace else "synthetic",
    "seed": None if args.trace else SEED,
    "atol": ATOL,
    "models": [verify(args.binary, model, args.trace) for model in args.models],
  }
  text = json.dumps(report, indent=2, allow_nan=False)
  if args.output:
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(text + "\n", encoding="utf-8")
  print(text)


if __name__ == "__main__":
  main()
