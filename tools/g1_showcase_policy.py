"""Offline CPU inference for the portable G1 package. No device or training code."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import re

ROOT = Path(__file__).resolve().parent
MODELS = ("initial", "control", "robust")
META = ("joint_names", "default_joint_pos", "action_scale", "joint_stiffness", "joint_damping")
ATOL = 1e-5


def sha(path):
  with path.open("rb") as stream:
    digest = hashlib.sha256()
    for chunk in iter(lambda: stream.read(1024 * 1024), b""):
      digest.update(chunk)
  return digest.hexdigest()


def checksums(root):
  result = {}
  for line in (root / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
    digest, _, name = line.partition("  ")
    key = PurePosixPath(name)
    if (not re.fullmatch("[0-9a-f]{64}", digest) or not re.fullmatch("[a-zA-Z0-9_./-]+", name)
        or key.is_absolute() or ".." in key.parts or key.as_posix() != name or name in result
        or not (root / name).resolve().is_relative_to(root.resolve())):
      raise ValueError(f"Invalid checksum entry {name!r}")
    result[name] = digest
  return result


def verify(root=ROOT, selected=None):
  expected = checksums(root)
  required = {"index.json", "policy.py", "README.md", "evaluation/scores.csv", "evaluation/report.json",
              "evaluation/dev.json", "evaluation/holdout.json"}
  for model in MODELS:
    names = ["perceptive.onnx", "meta.txt", "manifest.json", "actor_perceptive.pt"]
    if model != "initial":
      names += ["actor_0016.pt", "actor_0032.pt", "actor_0048.pt", "critic_perceptive.pt",
                "training_scan.json", "updates.jsonl"]
    required.update(f"{model}/{name}" for name in names)
  if set(expected) != required:
    raise ValueError("Incomplete or unexpected file list in SHA256SUMS")
  check = required if selected is None else {"index.json", "policy.py"} | {
    f"{model}/{file}" for model in selected for file in ("perceptive.onnx", "meta.txt")}
  for name in sorted(check):
    if sha(root / name) != expected[name]:
      raise ValueError(f"Checksum mismatch for {name}")
  index = json.loads((root / "index.json").read_bytes())
  if index["schema"] != 1 or set(index["models"]) != set(MODELS):
    raise ValueError("Unknown package format")
  for name in MODELS:
    entry = index["models"][name]
    if (entry["onnx"] != f"{name}/perceptive.onnx" or entry["meta"] != f"{name}/meta.txt" or
        expected[entry["onnx"]] != entry["sha256"]):
      raise ValueError(f"Unexpected model mapping for {name}")
  return index


def sample():
  """Standing history, forward command, two synthetic low scan columns."""
  import numpy as np
  obs = np.zeros((1, 997), dtype=np.float32)
  obs[0, 2:30:3] = -1
  obs[0, 930:934] = [.75, 0, 0, .73]
  obs[0, 934:].reshape(7, 9)[:, 4:6] = -.60
  return obs


def infer(model, meta_file, obs):
  import numpy as np
  import onnxruntime as ort
  if obs.shape != (1, 997) or obs.dtype != np.float32 or not np.isfinite(obs).all():
    raise ValueError("Expected a finite float32 observation of shape [1, 997]")
  opts = ort.SessionOptions()
  opts.inter_op_num_threads = opts.intra_op_num_threads = 1
  session = ort.InferenceSession(str(model), opts, providers=["CPUExecutionProvider"])
  inp, = session.get_inputs()
  out, = session.get_outputs()
  if (inp.name != "obs" or out.name != "actions" or inp.shape != [1, 997] or out.shape != [1, 29]
      or inp.type != "tensor(float)" or out.type != inp.type):
    raise ValueError("Expected float32 obs[1,997] to actions[1,29]")
  meta = session.get_modelmeta().custom_metadata_map
  if meta_file.read_text(encoding="utf-8").splitlines() != [f"{k}={meta[k]}" for k in META]:
    raise ValueError("Control metadata does not match ONNX")
  names = meta["joint_names"].split(",")
  if len(names) != 29 or len(set(names)) != 29 or not all(names):
    raise ValueError("Expected 29 distinct joint names")
  action, = session.run(["actions"], {"obs": obs})
  if action.shape != (1, 29) or not np.isfinite(action).all():
    raise ValueError("Invalid policy action")
  return names, action[0]


def predict(model="all", obs=None, root=ROOT):
  import numpy as np
  if model not in (*MODELS, "all"):
    raise ValueError("Unknown policy")
  selected = MODELS if model == "all" else (model,)
  index = verify(root, selected)
  results = {"sample": obs is None, "actions": {}, "smoke_max_abs_error": {}}
  x = sample() if obs is None else obs
  for key in selected:
    entry = index["models"][key]
    joints, action = infer(root / entry["onnx"], root / entry["meta"], x)
    if joints != index["joint_names"]:
      raise ValueError("Joint order mismatch")
    results["actions"][key] = action.tolist()
    if obs is None:
      reference = np.array(entry["sample_action"], dtype=np.float32)
      if reference.shape != (29,) or not np.allclose(action, reference, atol=ATOL, rtol=0):
        raise ValueError(f"Unexpected smoke action for {key}")
      results["smoke_max_abs_error"][key] = float(np.max(np.abs(action - reference)))
  results["joint_names"] = index["joint_names"]
  return results


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--model", choices=(*MODELS, "all"), default="all")
  action = parser.add_mutually_exclusive_group()
  action.add_argument("--verify", action="store_true", help="Only verify the entire package, standard library only")
  action.add_argument("--input", type=Path, help="Optional .npy with one float32 [1,997] observation")
  args = parser.parse_args()
  if args.verify:
    verify()
    print("SHA-256 OK")
  else:
    obs = None
    if args.input is not None:
      import numpy as np
      if args.input.suffix.lower() != ".npy":
        parser.error("Expected a .npy file")
      obs = np.load(args.input, allow_pickle=False)
    print(json.dumps(predict(args.model, obs), allow_nan=False))
