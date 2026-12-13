"""Replay recorded 500 Hz SIL traces through the training actors at 50 Hz on CPU.

Each policy frame uses the preceding recorded action. This measures single-step
agreement on the same sensor history, including trajectories ending in a fall.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path

import numpy as np
import onnx
import torch

from cpp_deploy.verify_replay import pack_frames, recorded_outputs


CHECKPOINTS = {
  "blind": "unified_flagship_g1/actor_loco4d.pt",
  "perceptive": "perceptive_g1/actor_perceptive.pt",
}
ATOL = 1e-4
STRIDE = 10


def _sha(data):
  return hashlib.sha256(data).hexdigest()


def _verified_model(name, checkpoint_root, models_dir, manifest, report):
  entry = manifest["models"][name]
  filename = f"{name}.onnx"
  if entry["file"] != filename or entry["checkpoint"] != CHECKPOINTS[name]:
    raise ValueError(f"Unexpected model or checkpoint path for {name}")
  checkpoint = checkpoint_root / CHECKPOINTS[name]
  checkpoint_sha = _sha(checkpoint.read_bytes())
  data = (models_dir / filename).read_bytes()
  model_sha = _sha(data)
  if not model_sha == entry["sha256"] == report["models"][filename]["sha256"]:
    raise ValueError(f"Model SHA-256 mismatch for {filename}")
  model = onnx.load_model_from_string(data)
  meta = {p.key: p.value for p in model.metadata_props}
  if not checkpoint_sha == entry["checkpoint_sha256"] == meta["source_checkpoint_sha256"]:
    raise ValueError(f"Checkpoint SHA-256 mismatch for {checkpoint}")
  dim = model.graph.input[0].type.tensor_type.shape.dim[1].dim_value
  if not dim == entry["input_dim"] == report["models"][filename]["dim"] == (934 if name == "blind" else 997):
    raise ValueError(f"Input dimension mismatch for {filename}")
  joints = [j.strip() for j in meta["joint_names"].split(",")]
  controls = np.array([meta[key].split(",") for key in ("default_joint_pos", "action_scale")], np.float32)
  if len(joints) != 29 or len(set(joints)) != 29 or controls.shape != (2, 29) or not np.isfinite(controls).all():
    raise ValueError(f"Invalid joint configuration in {filename}")
  return (dim, joints, *controls), {
    "sha256": model_sha, "checkpoint": CHECKPOINTS[name], "checkpoint_sha256": checkpoint_sha,
  }


def _load_actors(root):
  from loco4d_policy import load_perceptive_state
  from perceptive_wbc import PerceptiveResidualLoco4DActor, build_base_flagship_actor

  blind = build_base_flagship_actor((root / CHECKPOINTS["blind"]).parent, "cpu").eval()
  perceptive = PerceptiveResidualLoco4DActor(copy.deepcopy(blind))
  load_perceptive_state(perceptive, torch.load(root / CHECKPOINTS["perceptive"], map_location="cpu", weights_only=True))
  return {"blind.onnx": blind, "perceptive.onnx": perceptive.eval()}


def _history(frames, recorded_action, default_q):
  # Never feed predictions back. Rebuild each episode independently, duplicating
  # its initial observation for the warm start and using zero previous action.
  rows = frames[::STRIDE]
  action = recorded_action[::STRIDE]
  if not np.array_equal(recorded_action, np.repeat(action, STRIDE, axis=0)[:len(frames)]):
    raise ValueError("Recorded action was not held between policy ticks")
  prev = np.zeros_like(action)
  prev[1:] = action[:-1]
  samples = np.concatenate([
    rows["projected_gravity"], rows["imu_ang_vel"], rows["q"] - default_q, rows["dq"], prev,
  ], axis=1)
  indices = np.arange(len(rows))[:, None] + np.arange(-9, 1)
  return samples[np.maximum(indices, 0)]


@torch.inference_mode()
def _predict(actor, history, rows):
  from tensordict import TensorDict

  outputs = []
  for start in range(0, len(rows), 128):
    batch = slice(start, start + 128)
    hist = torch.from_numpy(history[batch])
    cmd = torch.from_numpy(rows["cmd"][batch].copy())
    if "scan" in rows.dtype.names:
      scan = torch.from_numpy(rows["scan"][batch].copy())
      actions = actor.mean_action(hist, cmd, scan)
    else:
      actions = actor(TensorDict({"history": hist, "goal_velocity": cmd}, batch_size=[len(hist)]))
    outputs.append(actions.numpy())
  return np.concatenate(outputs)


def _episode(ep, path, actor, config, model_sha):
  dim, joints, default_q, scale = config
  with np.load(path, allow_pickle=False) as trace:
    frames = pack_frames(trace, dim, joints)
    recorded = recorded_outputs(trace, len(frames))
  replay = ep["replay"]
  if replay["model_sha256"] != model_sha or replay["sensor_frames_sha256"] != _sha(frames):
    raise ValueError(f"Model or sensor SHA-256 mismatch for {path}")
  rows = frames[::STRIDE]
  if not (len(frames) == ep["ticks"] == replay["ticks"] and
          len(rows) == ep["last_policy_seq"] == replay["policy_ticks"]):
    raise ValueError(f"Trace length or policy cadence mismatch for {path}")
  history = _history(frames, recorded["raw_action"], default_q)
  actions = _predict(actor, history, rows)
  if actions.shape != (len(rows), 29) or not np.isfinite(actions).all():
    raise ValueError(f"Invalid actor output for {path}")
  result = {key: ep[key] for key in ("trace", "model", "scene", "profile", "seed", "ticks")}
  result.update(trace_sha256=_sha(path.read_bytes()), policy_frames=len(rows), passed=True)
  for key, predicted in (("raw_action", actions), ("q_des", default_q + actions * scale)):
    errors = np.abs(predicted - recorded[key][::STRIDE])
    frame, joint = np.unravel_index(errors.argmax(), errors.shape)
    error = float(errors[frame, joint])
    result[f"max_abs_{key}"] = error
    result[f"worst_{key}"] = {"tick": int(frame * STRIDE), "joint": joints[joint]}
    result["passed"] &= error <= ATOL
  return result


def _summary(episodes):
  return {
    "episodes_checked": len(episodes),
    "total_500hz_ticks": sum(e["ticks"] for e in episodes),
    "total_policy_frames": sum(e["policy_frames"] for e in episodes),
    "max_abs_raw_action": max((e["max_abs_raw_action"] for e in episodes), default=None),
    "max_abs_q_des": max((e["max_abs_q_des"] for e in episodes), default=None),
    "passed": bool(episodes) and all(e["passed"] for e in episodes),
  }


def verify(checkpoint_root, models_dir, report_path):
  data = report_path.read_bytes()
  report = json.loads(data)
  manifest_bytes = (models_dir / "manifest.json").read_bytes()
  manifest = json.loads(manifest_bytes)
  configs, models = {}, {}
  for name in CHECKPOINTS:
    filename = f"{name}.onnx"
    configs[filename], models[filename] = _verified_model(name, checkpoint_root, models_dir, manifest, report)
  torch.set_num_threads(1)
  actors = _load_actors(checkpoint_root)
  episodes, missing = [], []
  for ep in report["episodes"]:
    if not ep.get("trace"):
      continue
    path = report_path.parent / ep["trace"]
    if path.name != ep["trace"] or path.suffix != ".npz":
      raise ValueError(f"Expected a local NPZ filename, got {ep['trace']}")
    if not path.is_file():
      missing.append(path.name)
      continue
    model = ep["model"]
    episodes.append(_episode(ep, path, actors[model], configs[model], models[model]["sha256"]))
  for model in models:
    models[model].update(_summary([e for e in episodes if e["model"] == model]))
  result = _summary(episodes)
  result["passed"] &= bool(report["complete"]) and not missing and all(m["passed"] for m in models.values())
  result.update(
    method="deterministic_training_actor_with_recorded_previous_action",
    torch=torch.__version__, device="cpu", max_abs_tolerance=ATOL,
    report_sha256=_sha(data), manifest_sha256=_sha(manifest_bytes),
    report_complete=report["complete"], episodes_in_report=len(report["episodes"]),
    episodes_without_trace=sum(not ep.get("trace") for ep in report["episodes"]),
    missing_files=missing, models=models, episodes=episodes,
  )
  return result


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description=__doc__)
  for option in ("checkpoint-root", "models-dir", "report", "output"):
    parser.add_argument(f"--{option}", required=True, type=Path)
  args = parser.parse_args()
  output = args.output.expanduser()
  if output.exists() or output.is_symlink():
    raise FileExistsError(f"Refusing to overwrite {output}")
  result = verify(args.checkpoint_root.expanduser(), args.models_dir.expanduser(), args.report.expanduser())
  with output.open("x", encoding="utf-8") as fp:
    json.dump(result, fp, indent=2, allow_nan=False)
    fp.write("\n")
  print(json.dumps({k: v for k, v in result.items() if k != "episodes"}, indent=2))
  raise SystemExit(0 if result["passed"] else 1)
