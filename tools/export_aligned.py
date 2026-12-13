"""Export and verify the 934/997 policies from trusted PyTorch checkpoints on CPU.

Run from the repository root in the SuperMimic training environment:
python -m tools.export_aligned --checkpoint-root logs/SuperMimic-MaxCoord-G1 --output-dir runs/aligned
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import io
import json
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch

from loco4d_policy import Loco4DDeployOnnx, PerceptiveDeployOnnx, load_perceptive_state
from tools.align_perceptive import REFERENCE, SOURCE, SHA256, _read_archive


WIDTHS = [3, 3, 29, 29, 29]
MAX_ABS_ERROR = 1e-4
TASK = "SuperMimic-MaxCoord-G1"
CONTROL_FIELDS = ("action_scale", "joint_stiffness", "joint_damping", "default_joint_pos")


def _native_controls():
  """Resolve the G1 task's actual action order, initial pose and compiled position actuators."""
  import supermimic.tasks  # noqa: F401
  from mjlab.scene import Scene
  from mjlab.tasks.registry import load_env_cfg
  from mjlab.utils.lab_api.string import resolve_matching_names_values

  cfg = load_env_cfg(TASK, play=True)
  cfg.scene.num_envs = 1
  scene = Scene(cfg.scene, device="cpu")
  action = cfg.actions["joint_pos"]
  if not action.use_default_offset or action.entity_name != "robot":
    raise ValueError("Expected G1 position targets relative to the default robot pose")
  _, names = scene["robot"].find_joints_by_actuator_names(action.actuator_names)
  indices, _, values = resolve_matching_names_values(action.scale, names)
  if sorted(indices) != list(range(29)):
    raise ValueError("Expected one action scale for each of 29 joints")
  # mjlab stores scales and initial joint positions in float32 tensors.
  scales = np.empty(29, dtype=np.float32)
  scales[indices] = values
  model = scene.compile()
  joint_ids = [model.joint("robot/" + name).id for name in names]
  targets = model.actuator_trnid[:, 0].tolist()
  if any(targets.count(j) != 1 for j in joint_ids):
    raise ValueError("Expected exactly one actuator per G1 joint")
  actuator_ids = [targets.index(j) for j in joint_ids]
  return names, {
    "action_scale": scales,
    "default_joint_pos": model.key("init_state").qpos[model.jnt_qposadr[joint_ids]].astype(np.float32),
    "joint_stiffness": model.actuator_gainprm[actuator_ids, 0],
    "joint_damping": -model.actuator_biasprm[actuator_ids, 2],
  }


def _validated_controls(metadata, names, controls):
  if len(names) != 29 or len(set(names)) != 29 or list(names) != metadata["joint_names"].split(","):
    raise ValueError("Task joint order differs from archived metadata")
  updates = {"control_metadata_source": f"mjlab/{TASK}/joint_pos+init_state+actuator_gain_bias"}
  errors = {}
  for key in CONTROL_FIELDS:
    full = np.asarray(controls[key], dtype=np.float64)
    archived = np.array(metadata[key].split(","), dtype=np.float64)
    if full.shape != (29,) or archived.shape != (29,) or not np.isfinite(full).all():
      raise ValueError(f"Invalid control metadata for {key}")
    # Mirror mjlab.rl.exporter_utils.list_to_csv_str's default formatting.
    for joint, value, old in zip(names, full, archived, strict=True):
      if float(f"{value:.3f}") != old:
        raise ValueError(f"{key} mismatch for {joint}, configuration={value}, archive={old}")
    updates[key] = ",".join(repr(float(v)) for v in full)
    delta = np.abs(full - archived)
    errors[key] = {
      "checked_joints": len(names),
      "max_abs_delta": float(delta.max()),
      "max_relative_delta_nonzero": float(np.divide(delta, np.abs(full), out=np.zeros_like(delta), where=full != 0).max()),
    }
  return updates, errors


def _export(wrapper, name, metadata_source, checkpoint_hash, controls=None):
  buf = io.BytesIO()
  torch.onnx.export(
    wrapper, torch.zeros(1, wrapper.input_size), buf, input_names=["obs"],
    output_names=["actions"], opset_version=17, dynamo=False,
  )
  model = onnx.load_model_from_string(buf.getvalue())
  archive = onnx.load_model_from_string(_read_archive(metadata_source))
  metadata = {prop.key: prop.value for prop in archive.metadata_props}
  if controls is not None:
    updates, _ = _validated_controls(metadata, *controls)
    metadata.update(updates)
  metadata.update(
    run_path=f"supermimic_{name}_aligned",
    source_checkpoint_sha256=checkpoint_hash,
    source_metadata_sha256=SHA256[metadata_source],
  )
  onnx.helper.set_model_props(model, metadata)
  onnx.checker.check_model(model)
  return model.SerializeToString()


def _max_error(left, right):
  if left.shape != (1, 29) or right.shape != (1, 29):
    raise ValueError("Expected a 29-dimensional action")
  error = float(np.max(np.abs(left - right)))
  if not np.isfinite(error) or error > MAX_ABS_ERROR:
    raise ValueError(f"Action mismatch, max absolute error {error}")
  return error


@torch.no_grad()
def _verify(blind, perceptive, wrappers, models):
  from tensordict import TensorDict

  opts = ort.SessionOptions()
  opts.intra_op_num_threads = opts.inter_op_num_threads = 1
  sessions = {
    name: ort.InferenceSession(data, opts, providers=["CPUExecutionProvider"])
    for name, data in models.items()
  }
  checks = []
  for case, height in (("flat", 0.0), ("partial_gate", 0.05), ("step", 0.15),
                       ("gap", -0.60), ("outlier_history", 0.0)):
    hist = torch.zeros(1, 10, 93)
    hist[:, :, 2] = -1.0
    if case != "flat":
      hist[:, :, 3:] = torch.linspace(-0.08, 0.08, 900).reshape(1, 10, 90)
    if case == "outlier_history":
      hist[:, -1, 6:8] = torch.tensor([1000.0, -1000.0])
    cmd = torch.tensor([[0.58, 0.0, 0.0, 0.73]])
    scan = torch.zeros(1, 7, 9)
    scan[:, :, 4:6] = height
    scan = scan.flatten(1)
    raw = {
      "blind": blind(TensorDict({"history": hist, "goal_velocity": cmd}, batch_size=[1])),
      "perceptive": perceptive.mean_action(hist, cmd, scan),
    }
    flat = torch.cat([*(t.flatten(1) for t in hist.split(WIDTHS, -1)), cmd], -1)
    inputs = {"blind": flat, "perceptive": torch.cat([flat, scan], -1)}
    row = {"case": case, "scan_height_m": height}
    deployed = {}
    for name, x in inputs.items():
      wrapped = wrappers[name](x).numpy()
      deployed[name], = sessions[name].run(["actions"], {"obs": x.numpy()})
      row[name] = {
        "actor_vs_wrapper_max_abs": _max_error(raw[name].numpy(), wrapped),
        "actor_vs_ort_max_abs": _max_error(raw[name].numpy(), deployed[name]),
        "wrapper_vs_ort_max_abs": _max_error(wrapped, deployed[name]),
      }
    if height == 0.0:
      row["zero_scan_ort_max_abs"] = _max_error(deployed["blind"], deployed["perceptive"])
    checks.append(row)
  return checks


def export_aligned(root: Path, output: Path, *, full_precision: bool = False) -> dict:
  if output.exists() or output.is_symlink():
    raise FileExistsError(f"Refusing to overwrite {output}. Choose a new output directory.")
  checkpoints = {
    "blind": root / "unified_flagship_g1" / "actor_loco4d.pt",
    "perceptive": root / "perceptive_g1" / "actor_perceptive.pt",
  }
  hashes = {name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in checkpoints.items()}

  from perceptive_wbc import PerceptiveResidualLoco4DActor, build_base_flagship_actor

  torch.set_num_threads(1)
  blind = build_base_flagship_actor(checkpoints["blind"].parent, "cpu").eval()
  perceptive = PerceptiveResidualLoco4DActor(copy.deepcopy(blind))
  load_perceptive_state(perceptive, torch.load(checkpoints["perceptive"], map_location="cpu", weights_only=True))
  perceptive.eval()
  wrappers = {
    "blind": Loco4DDeployOnnx(blind, WIDTHS).eval(),
    "perceptive": PerceptiveDeployOnnx(perceptive, WIDTHS).eval(),
  }
  sources = {"blind": REFERENCE, "perceptive": SOURCE}
  controls = _native_controls() if full_precision else None
  models = {
    name: _export(wrapper, name, sources[name], hashes[name], controls)
    for name, wrapper in wrappers.items()
  }
  manifest = {
    "method": "pytorch_checkpoint_export",
    "versions": {"torch": torch.__version__, "onnx": onnx.__version__, "onnxruntime": ort.__version__},
    "device": "cpu",
    "opset": 17,
    "control_metadata": {"source": "archive", "full_precision": full_precision},
    "models": {
      name: {
        "file": f"{name}.onnx",
        "sha256": hashlib.sha256(data).hexdigest(),
        "checkpoint": checkpoints[name].relative_to(root).as_posix(),
        "checkpoint_sha256": hashes[name],
        "metadata_source": sources[name],
        "metadata_source_sha256": SHA256[sources[name]],
        "input_dim": wrappers[name].input_size,
      }
      for name, data in models.items()
    },
    "max_abs_tolerance": MAX_ABS_ERROR,
    "checks": _verify(blind, perceptive, wrappers, models),
  }
  if controls is not None:
    archive = onnx.load_model_from_string(_read_archive(REFERENCE))
    updates, errors = _validated_controls({p.key: p.value for p in archive.metadata_props}, *controls)
    manifest["control_metadata"].update(
      source=updates["control_metadata_source"], task=TASK, archive_decimals=3,
      checked_models=list(models), fields=errors,
    )
  output.mkdir(parents=True, exist_ok=False)
  for name, data in models.items():
    with (output / f"{name}.onnx").open("xb") as fp:
      fp.write(data)
  with (output / "manifest.json").open("x", encoding="utf-8") as fp:
    json.dump(manifest, fp, indent=2)
    fp.write("\n")
  return manifest


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--checkpoint-root", type=Path, required=True)
  parser.add_argument("--output-dir", type=Path, required=True)
  parser.add_argument(
    "--full-precision", action="store_true",
    help="Resolve native G1 controls from mjlab and check every value against both rounded archives.",
  )
  args = parser.parse_args()
  result = export_aligned(
    args.checkpoint_root.expanduser(), args.output_dir.expanduser(), full_precision=args.full_precision
  )
  print(json.dumps(result, indent=2))
