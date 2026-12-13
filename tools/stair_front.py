"""Generate an isolated ONNX command-height experiment for ascending straight stairs."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import helper, numpy_helper


def stair_input(obs):
  """Use only the current scan. Keep the rest of the 997 input values unchanged."""
  scan = obs[:, 934:].reshape(-1, 7, 9)
  reference = scan[:, 2:5, 2].max(axis=1)
  ahead = scan[:, 2:5, 3:].min(axis=1).max(axis=1)
  rising = (reference > -0.15) & (ahead - reference > 0.04)
  updated = obs.copy()
  updated[rising, 933] = np.minimum(obs[rising, 933], 0.64)
  return updated


def with_front(data):
  model = onnx.load_model_from_string(data)
  graph = model.graph
  if (len(graph.input) != 1 or graph.input[0].name != "obs" or
      [v.dim_value for v in graph.input[0].type.tensor_type.shape.dim] != [1, 997] or
      model.opset_import[0].version != 17 or any(p.key == "stair_front" for p in model.metadata_props)):
    raise ValueError("Expected an unmodified opset-17 G1 perceptive model")
  prefix = []

  def constant(name, values, dtype=np.float32):
    key = "asc_" + name
    graph.initializer.append(numpy_helper.from_array(np.asarray(values, dtype=dtype), key))
    return key

  def op(kind, name, *inputs, **attrs):
    key = "asc_" + name
    prefix.append(helper.make_node(kind, inputs, [key], name=key, **attrs))
    return key

  def select(name, offsets):
    ids = constant(name + "_ids", offsets, np.int64)
    return op("Gather", name, "obs", ids, axis=1)

  grid = np.arange(934, 997).reshape(7, 9)
  ref = op("ReduceMax", "ref", select("central", grid[2:5, 2]), axes=[1], keepdims=1)
  across = op("ReduceMin", "across", select("front", grid[2:5, 3:]), axes=[1], keepdims=0)
  ahead = op("ReduceMax", "ahead", across, axes=[1], keepdims=1)
  valid = op("Greater", "valid", ref, constant("floor", -0.15))
  raised = op("Greater", "raised", op("Sub", "rise", ahead, ref), constant("threshold", 0.04))
  gate = op("And", "gate", valid, raised)
  height = select("original", [933])
  lowered = op("Min", "lowered", height, constant("target", 0.64))
  target = op("Where", "command_height", gate, lowered, height)
  adjusted = op("Concat", "obs", select("other", np.arange(933)), target,
                select("scan", np.arange(934, 997)), axis=1)
  for node in graph.node:
    for i, key in enumerate(node.input):
      if key == "obs":
        node.input[i] = adjusted
  original = list(graph.node)
  del graph.node[:]
  graph.node.extend(prefix + original)
  meta = {p.key: p.value for p in model.metadata_props}
  meta.update(stair_front="center_3_rows_rise_4cm_cap_height_64cm", run_path="stairs_simulation_only",
              parent_model_sha256=hashlib.sha256(data).hexdigest())
  helper.set_model_props(model, meta)
  onnx.checker.check_model(model)
  return model.SerializeToString()


def make_candidate(source, destination):
  if destination.exists() or destination.is_symlink():
    raise FileExistsError(destination)
  raw = source.read_bytes()
  derived = with_front(raw)
  opts = ort.SessionOptions()
  opts.intra_op_num_threads = opts.inter_op_num_threads = 1
  base, candidate = [ort.InferenceSession(s, opts, providers=["CPUExecutionProvider"]) for s in (raw, derived)]
  rng = np.random.default_rng(12)
  delta = []
  for height in (0.0, -0.60, 0.03, 0.08, 0.15):
    obs = rng.normal(0, 0.1, (1, 997)).astype(np.float32)
    obs[0, 930:934] = [0.55, 0, 0, 0.73]
    obs[:, 934:] = 0
    obs[:, 934:].reshape(7, 9)[:, 5:] = height
    expected, = base.run(None, {"obs": stair_input(obs)})
    actual, = candidate.run(None, {"obs": obs})
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-5)
    delta.append(float(np.abs(actual - expected).max()))
  destination.parent.mkdir(parents=True, exist_ok=True)
  with destination.open("xb") as fp:
    fp.write(derived)
  print(json.dumps(dict(parent_sha256=hashlib.sha256(raw).hexdigest(),
                        sha256=hashlib.sha256(derived).hexdigest(), max_abs=max(delta))))


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--source", type=Path, required=True)
  parser.add_argument("--destination", type=Path, required=True)
  args = parser.parse_args()
  make_candidate(args.source, args.destination)
