"""Check simulated motor mapping with independently applied generalized forces.

Uses noiseless IMU, lag16, motor4, jitter and burst traces. Independently
reconstructs packet arrivals before replaying the recorded position targets.
Older IMU and lag16 logs without packet IDs retain their fixed-delay replay.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import onnxruntime as ort

from cpp_deploy.verify_replay import model_config, pack_frames


LINK_PROFILES = {"motor4", "jitter", "burst"}
MOTOR_PROFILES = {"imu", "lag16"} | LINK_PROFILES


def packet_schedule(n, profile, seed):
  """Batch reconstruction using absolute arrival ticks and a prefix maximum."""
  delay, jitter, start, duration = (profile.get(k, d) for k, d in (
    ("actuator_ms", 0), ("jitter_ms", 0), ("drop_at_ms", -1), ("drop_ms", 0)))
  if (any(ms < 0 or ms > 600000 or ms % 2 for ms in (delay, jitter, duration)) or
      (start != -1 and (start < 0 or start > 600000 or start % 2)) or
      ((start != -1) != (duration > 0))):
    raise ValueError("Invalid 2 ms transport timing or drop window")
  ticks = np.arange(n, dtype=np.int64)
  lost = (2 * ticks >= start) & (2 * ticks < start + duration)
  sent = ticks[~lost]
  arrivals = ticks + int(delay // 2)
  if jitter:
    # Scalar-seeded RandomState emits the same raw MT19937 words as std::mt19937.
    # Draw once per send tick, including intentionally lost transmissions.
    raw = np.random.RandomState(seed).randint(0, 2**32, size=n, dtype=np.uint32)
    low = int(max(0, delay - jitter) // 2)
    span = int((delay + jitter) // 2) - low + 1
    arrivals = ticks + low + ((raw.astype(np.uint64) * span) >> 32).astype(np.int64)

  # When several packets share an arrival tick, the newer transmission
  # supersedes its predecessor at send time. Count even future collisions.
  _, first = np.unique(arrivals[sent], return_index=True)
  collisions = ~lost
  collisions[sent[first]] = False
  newest = np.zeros(n, dtype=np.int64)
  due = sent[arrivals[sent] < n]
  np.maximum.at(newest, arrivals[due], due + 1)  # IDs start at 1, 0 means idle
  accepted = np.maximum.accumulate(newest)
  late = (newest > 0) & (newest < accepted)
  return accepted, lost.cumsum(), (collisions.astype(np.int64) + late).cumsum()


def verify_transport(log, timestamps, profile, seed):
  """Check every packet and both clocks before allowing lookup of a logged target."""
  fields = {"packet_seq", "policy_seq", "applied_seq", "sensor_age_us", "action_age_us",
            "applied_age_us", "send_age_us", "dropped", "rejected", "stop", "rx_fault"}
  missing = fields - set(log.dtype.names)
  if missing:
    raise ValueError(f"Missing packet telemetry: {sorted(missing)}")
  if log["stop"].any() or log["rx_fault"].any():
    raise ValueError("Motor replay requires a trace without a controller or receiver stop")
  ticks = np.arange(len(log), dtype=np.int64)
  seq = log["packet_seq"]
  if (not np.isfinite(seq).all() or (seq < 0).any() or (seq > ticks + 1).any() or
      (seq != np.floor(seq)).any() or (seq[1:] < seq[:-1]).any()):
    raise ValueError("Invalid, future or decreasing packet_seq")
  seq = seq.astype(np.int64)
  expected, dropped, rejected = packet_schedule(len(log), profile, seed)
  sent = np.maximum(seq - 1, 0)
  now = ticks * 2000
  samples = np.asarray(timestamps, dtype=np.int64)
  # The controller publishes at 500 Hz. The policy uses the observation
  # captured at the start of each ten-tick block, even on retransmission.
  checked = {
    "packet_seq": expected, "dropped": dropped, "rejected": rejected,
    "policy_seq": ticks // 10 + 1,
    "applied_seq": np.where(seq, sent // 10 + 1, 0),
    "send_age_us": now - sent * 2000,
    "sensor_age_us": now - samples,
    "action_age_us": now - samples[(ticks // 10) * 10],
    "applied_age_us": np.where(seq, now - samples[(sent // 10) * 10], 0),
  }
  for name, values in checked.items():
    bad = np.flatnonzero(log[name] != values)
    if bad.size:
      i = bad[0]
      raise ValueError(f"tick {i}: {name}={log[name][i]}, expected {values[i]}")
  if (checked["send_age_us"] > 1000 * profile.get("send_timeout_ms", 60)).any() or (
      checked["applied_age_us"] > 1000 * profile.get("source_timeout_ms", 120)).any():
    raise ValueError("Receiver held an expired command")
  return seq, {
    "dropped_packets": int(dropped[-1]), "rejected_packets": int(rejected[-1]),
    "max_send_age_us": int(checked["send_age_us"].max()),
    "max_applied_age_us": int(checked["applied_age_us"].max()),
  }


def motor_alpha(timestep, tau_ms):
  if not 0 <= tau_ms <= 100:
    raise ValueError("Motor time constant must be in [0, 100] ms")
  return 1.0 if tau_ms == 0 else -math.expm1(-1000.0 * timestep / tau_ms)


def compare(m, mj, episode, profile, directory, config):
  dim, names, (initial, _, kp, kd) = config
  joints = np.array([m.joint("robot/" + name).id for name in names])
  q_idx, dq_idx = m.jnt_qposadr[joints], m.jnt_dofadr[joints]
  # Identify limits by the driven joint, independently of the C++ actuator name lookup.
  force_limits = dict(zip(m.actuator_trnid[:, 0], m.actuator_forcerange, strict=True))
  lo, hi = np.asarray([force_limits[j] for j in joints]).T
  frames_path = directory / episode["trace"]
  with np.load(frames_path, allow_pickle=False) as src:
    frames = pack_frames(src, dim, names)
    targets = src["q_des"].astype(np.float64)
  if hashlib.sha256(frames).hexdigest() != episode["replay"]["sensor_frames_sha256"]:
    raise ValueError(f"Unexpected sensor data for {frames_path}")
  telemetry_path = directory / episode["csv"]
  if hashlib.sha256(telemetry_path.read_bytes()).hexdigest() != episode["csv_sha256"]:
    raise ValueError(f"Unexpected CSV for {frames_path}")
  log = np.genfromtxt(telemetry_path, delimiter=",", names=True, ndmin=1)
  if len(frames) != len(log):
    raise ValueError("Missing telemetry")
  if not np.allclose(log["t"], (np.arange(len(log)) + 1) / 500, atol=1e-8, rtol=0):
    raise ValueError("Unexpected 500 Hz telemetry timestamps")
  if targets.shape != (len(frames), 29) or not np.isfinite(targets).all():
    raise ValueError("Invalid recorded position targets")
  data = mj.MjData(m)
  data.qpos[:7] = [0, 0, 0.76, 1, 0, 0, 0]
  data.qpos[q_idx] = initial
  mj.mj_forward(m, data)
  expected = np.maximum(np.arange(len(frames)) - int(profile["sensor_ms"] // 2), 0) * 2000
  if not np.array_equal(frames["timestamp_us"], expected):
    raise ValueError("Unexpected state acquisition times")
  if episode["profile"] in LINK_PROFILES or "packet_seq" in log.dtype.names:
    packets, link = verify_transport(log, expected, profile, episode["seed"])
  else:
    # Archived fixed-delay telemetry predates the packet sequence log.
    packets = np.maximum(0, np.arange(len(frames)) + 1 - int(profile["actuator_ms"] // 2))
    link = None
  tau_ms = profile.get("motor_tau_ms", 0)
  alpha = motor_alpha(m.opt.timestep, tau_ms)
  applied = np.zeros(29, dtype=np.float64)
  q, dq = np.empty_like(targets), np.empty_like(targets)
  gravity, gyro = np.empty((len(frames), 3)), np.empty((len(frames), 3))
  x, saturated = np.empty(len(frames)), np.empty(len(frames))
  for k in range(len(frames)):
    q[k], dq[k] = data.qpos[q_idx], data.qvel[dq_idx]
    w, i, j, z = data.qpos[3:7]
    gravity[k] = [2 * (w*j - i*z), -2 * (j*z + w*i), 2 * (i*i + j*j) - 1]
    gyro[k] = data.qvel[3:6]
    target = targets[packets[k] - 1] if packets[k] else initial
    demand = kp * (target - q[k]) - kd * dq[k]
    saturated[k] = np.count_nonzero((demand < lo) | (demand > hi))
    limited = np.clip(demand, lo, hi)
    applied = limited if alpha == 1.0 else applied + alpha * (limited - applied)
    data.qfrc_applied[dq_idx] = applied
    mj.mj_step(m, data)
    mj.mj_forward(m, data)
    x[k] = data.qpos[0]

  idx = expected // 2000
  errors = {
    field: float(np.max(np.abs(values[idx].astype(np.float32) - frames[field])))
    for field, values in (("q", q), ("dq", dq), ("projected_gravity", gravity), ("imu_ang_vel", gyro))
  }
  errors["pelvis_x_m"] = float(np.max(np.abs(x - log["x"])))
  mismatch = int(np.count_nonzero(log["saturated"] != saturated))
  return dict(trace=frames_path.name, ticks=len(frames), max_abs=errors,
              profile=episode["profile"], motor_tau_ms=tau_ms, packet_verification=link,
              saturation_count_disagreements=mismatch, saturated_joint_ticks=int(saturated.sum()),
              passed=mismatch == 0 and all(v < 1e-5 for v in errors.values()))


def verify(report_path, models_dir):
  import mujoco as mj
  from mujoco_deploy_utils import build_deploy_scene

  report = json.loads(report_path.read_text(encoding="utf-8"))
  models = {}
  for filename, info in report["models"].items():
    path = models_dir / filename
    if hashlib.sha256(path.read_bytes()).hexdigest() != info["sha256"]:
      raise ValueError("Model hash does not match report")
    models[filename] = model_config(ort.InferenceSession(str(path), providers=["CPUExecutionProvider"]))
  results = []
  for scene in ("flat", "gap"):
    m = build_deploy_scene("flat", 0.0) if scene == "flat" else build_deploy_scene("gap_28cm", 0.26)
    # Leave the stock MuJoCo actuator parameters untouched and bypass the entire actuator path.
    m.opt.disableflags |= mj.mjtDisableBit.mjDSBL_ACTUATION
    for episode in report["episodes"]:
      name = episode["profile"]
      if name not in MOTOR_PROFILES or episode["scene"] != scene or "trace" not in episode:
        continue
      results.append(compare(m, mj, episode, report["profiles"][name], report_path.parent, models[episode["model"]]))
  return {"method": "MuJoCo qfrc_applied, actuation disabled, recorded targets",
          "report_sha256": hashlib.sha256(report_path.read_bytes()).hexdigest(),
          "passed": bool(results) and all(r["passed"] for r in results), "traces": results}


if __name__ == "__main__":
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument("--models-dir", type=Path, required=True)
  p.add_argument("--report", type=Path, required=True)
  p.add_argument("--output", type=Path, required=True)
  args = p.parse_args()
  result = verify(args.report, args.models_dir)
  text = json.dumps(result, indent=2, allow_nan=False)
  with args.output.open("x", encoding="utf-8") as f:
    f.write(text + "\n")
  print(text)
  raise SystemExit(0 if result["passed"] else 1)
