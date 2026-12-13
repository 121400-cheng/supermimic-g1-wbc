"""Validate an offline Tanh repair to the archived perceptive graph.

Run without arguments for a dry run. Use --output <new-file.onnx> to save
a candidate for simulation. This edits the graph, without a PyTorch checkpoint
or a fresh export. The archived graphs always remain read-only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort


ARCHIVE = Path(__file__).resolve().parents[1] / "results" / "onnx"
SOURCE = "policy_perceptive_g1.onnx"
REFERENCE = "policy_unified_flagship_g1.onnx"
SHA256 = {
  SOURCE: "e38b8ae296cf68927bd7f41ba8e76b16b9d66babf180ea3e88ead5aa6366a1e6",
  REFERENCE: "c76b2f70a52445732bf9929a1bef21009559c392136edbb2cef0d1b53dd4cf64",
}


def _read_archive(name: str) -> bytes:
  data = (ARCHIVE / name).read_bytes()
  if hashlib.sha256(data).hexdigest() != SHA256[name]:
    raise ValueError(f"Unrecognized SHA256 for {name}. Only the pinned archives are supported.")
  return data


def _repair(source: bytes) -> bytes:
  model = onnx.load_model_from_string(source)
  nodes = model.graph.node
  index, = [i for i, n in enumerate(nodes) if n.name == "/loco4d_encoder/loco4d_encoder.9/Gemm"]
  encoder = nodes[index]
  latent, = encoder.output
  consumers = [n.op_type for n in nodes if latent in n.input]
  if encoder.op_type != "Gemm" or consumers != ["Add"]:
    raise ValueError("Unexpected latent path. Refusing to patch the graph.")
  encoder.output[0] = latent + "_pre_tanh"
  nodes.insert(index + 1, onnx.helper.make_node(
    "Tanh", [encoder.output[0]], [latent], name="/aligned_loco4d_latent/Tanh"
  ))
  for key, value in {
    "candidate_method": "Offline ONNX graph repair, encoder Tanh before residual. No checkpoint re-export.",
    "candidate_source": SOURCE,
    "candidate_source_sha256": SHA256[SOURCE],
    "zero_scan_reference_sha256": SHA256[REFERENCE],
  }.items():
    model.metadata_props.add(key=key, value=value)
  onnx.checker.check_model(model)
  return model.SerializeToString()


def _verify(source: bytes, reference: bytes, candidate: bytes) -> dict:
  opts = ort.SessionOptions()
  opts.intra_op_num_threads = opts.inter_op_num_threads = 1
  ref, old, new = [
    ort.InferenceSession(data, opts, providers=["CPUExecutionProvider"])
    for data in (reference, source, candidate)
  ]

  def run(session, obs):
    action, = session.run(["actions"], {"obs": obs})
    if action.shape != (1, 29) or not np.isfinite(action).all():
      raise ValueError("Invalid action output")
    return action

  # Stay inside the training clamp. The old blind graph does not clip outliers.
  checks = []
  for vx in (0.0, 0.58, 1.0):
    x = np.zeros((1, 997), dtype=np.float32)
    x[0, 2:30:3] = -1.0
    x[0, 930:934] = [vx, 0.0, 0.0, 0.73]
    baseline = run(ref, x[:, :934])
    before = float(np.max(np.abs(run(old, x) - baseline)))
    aligned = run(new, x)
    after = float(np.max(np.abs(aligned - baseline)))
    if after > 1e-5 or before <= 1e-5:
      raise ValueError(f"Zero-scan validation failed at vx={vx}, before={before}, after={after}")
    x[0, 934] = -0.60
    if np.allclose(run(new, x), aligned):
      raise ValueError("Scan residual is inactive")
    checks.append({"vx": vx, "before_max_abs": before, "candidate_max_abs": after})
  return {"zero_scan_checks": checks, "missing_ray_changes_action": True}


def align(output: Path | None = None) -> dict:
  if output is not None:
    if output.suffix.lower() != ".onnx":
      raise ValueError("--output must be a new .onnx file")
    if output.exists() or output.is_symlink():
      raise FileExistsError(f"Refusing to overwrite {output}")
  source = _read_archive(SOURCE)
  reference = _read_archive(REFERENCE)
  candidate = _repair(source)
  checks = _verify(source, reference, candidate)
  if output is not None:
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("xb") as fp:
      fp.write(candidate)
  return {
    "method": "offline_onnx_tanh_insertion",
    "checkpoint_reexport": False,
    "archive_sha256": SHA256,
    "candidate_sha256": hashlib.sha256(candidate).hexdigest(),
    "output": str(output) if output is not None else None,
    **checks,
  }


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--output", type=Path, help="Write the validated candidate to a new ONNX file.")
  try:
    print(json.dumps(align(parser.parse_args().output), indent=2))
  except (OSError, ValueError) as exc:
    parser.error(str(exc))
