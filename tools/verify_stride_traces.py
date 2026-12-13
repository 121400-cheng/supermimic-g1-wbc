"""Replay the recorded inputs to the command front end, without ONNX or MuJoCo.

g++ -std=c++20 -O3 -ffp-contract=off -Icpp_deploy/include cpp_deploy/tests/stride_replay.cpp -o /tmp/stride_replay
python tools/verify_stride_traces.py --check-only --binary /tmp/stride_replay runs/g1_1213/{candidate,transport}/summary.json
"""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np


def sensor_bytes(trace, ticks, dim):
  """Whitelist the acquired signals. No recorded policy inputs or outputs cross stdin."""
  names = trace["joint_names"].astype(str).tolist()
  if len(names) != 29 or len(set(names)) != 29 or any(not n or not n.isidentifier() for n in names):
    raise ValueError("Expected 29 unique joint names")
  fields = [("timestamp_us", "<u8"), ("projected_gravity", "<f4", 3),
            ("imu_ang_vel", "<f4", 3), ("q", "<f4", 29), ("dq", "<f4", 29)]
  if dim == 997:
    fields.append(("scan", "<f4", 63))
  frames = np.empty(ticks, dtype=fields)
  for key in frames.dtype.names:
    source = trace[key]
    if source.shape != frames[key].shape or source.dtype != frames[key].dtype or not np.isfinite(source).all():
      raise ValueError(f"Invalid trace field {key}")
    frames[key] = source
  times = frames["timestamp_us"]
  if (times[1:] < times[:-1]).any():
    raise ValueError("Non-monotone sensor clock")
  return ("\n".join(names) + "\n").encode() + frames.tobytes()


def replay(binary, summary_path):
  summary = json.loads(summary_path.read_text(encoding="utf-8"))
  ctrl = summary["controller"]
  flags = summary["controller_flags"]
  if ctrl not in ("reference", "odometry", "terrain") or ("--feedback" in flags) != (ctrl != "reference"):
    raise ValueError("Unsupported controller or inconsistent flags")
  results = []
  for episode in summary["episodes"]:
    if not episode.get("trace"):
      continue
    name = episode["trace"]
    if Path(name).name != name or not name.endswith(".npz"):
      raise ValueError(f"Invalid trace filename {name}")
    heading = summary["profiles"][episode["profile"]]["heading"]
    dim = summary["models"][episode["model"]]["dim"]
    demand = summary["commands"][episode["scene"]]["cmd"]
    ticks = episode["ticks"]
    if dim not in (934, 997) or ticks <= 0 or len(demand) != 4 or not isinstance(heading, bool):
      raise ValueError(f"Invalid configuration for {name}")
    # run_sil.py disables all feedback for the open-loop heading profile.
    args = [str(binary), str(ticks), str(dim), str(int(heading)), *map(str, demand),
            *(flags if heading else [])]
    with np.load(summary_path.parent / name, allow_pickle=False) as trace:
      payload = sensor_bytes(trace, ticks, dim)
      output = subprocess.run(args, input=payload, stdout=subprocess.PIPE, check=True).stdout
      actual = np.frombuffer(output, dtype="<f4").reshape(ticks, 4)
      expected = trace["cmd"]  # Read only after the executable has exited.
    if expected.shape != actual.shape or not np.isfinite(expected).all() or not np.isfinite(actual).all():
      raise ValueError(f"Invalid command output for {name}")
    diff = np.abs(actual - expected)
    mismatch = np.flatnonzero((diff != 0).any(axis=1))
    results.append({"trace": name, "ticks": ticks, "sensor_input_sha256": hashlib.sha256(payload).hexdigest(),
                    "max_abs_diff": float(diff.max()), "mismatched_ticks": len(mismatch),
                    "first_mismatch": int(mismatch[0]) if len(mismatch) else None})
  if not results:
    raise ValueError(f"No recorded traces in {summary_path}")
  return {
    "scope": "HeadingHold and StrideFeedback on saved sensor traces only",
    "controller": ctrl, "controller_flags": flags,
    "summary_sha256": hashlib.sha256(summary_path.read_bytes()).hexdigest(),
    "binary_sha256": hashlib.sha256(binary.read_bytes()).hexdigest(),
    "episodes": len(summary["episodes"]), "traces": len(results),
    "ticks": sum(x["ticks"] for x in results),
    "mismatched_ticks": sum(x["mismatched_ticks"] for x in results),
    "max_abs_diff": max(x["max_abs_diff"] for x in results),
    "passed": not any(x["mismatched_ticks"] for x in results), "results": results,
  }


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--binary", required=True, type=Path)
  parser.add_argument("--check-only", action="store_true", help="Do not create stride_replay.json")
  parser.add_argument("summaries", nargs="+", type=Path)
  args = parser.parse_args()
  passed = True
  for summary in args.summaries:
    report = replay(args.binary.resolve(), summary)
    if not args.check_only:
      with summary.with_name("stride_replay.json").open("x", encoding="utf-8") as f:
        f.write(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(summary, {k: report[k] for k in ("traces", "ticks", "mismatched_ticks", "max_abs_diff", "passed")})
    passed &= report["passed"]
  return 0 if passed else 1


if __name__ == "__main__":
  raise SystemExit(main())
