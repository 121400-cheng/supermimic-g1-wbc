"""Synthetic CPU-only archive round trip. No training workspace required."""
import json
from pathlib import Path
import subprocess
import sys
from zipfile import ZipFile

import pytest

from tools import archive_ascent as ar

torch = pytest.importorskip("torch")
onnx = pytest.importorskip("onnx")
pytest.importorskip("onnxruntime")


def graph():
  helper = onnx.helper
  node = helper.make_node("Slice", ["obs", "start", "end", "axis"], ["actions"])
  constants = [helper.make_tensor(k, onnx.TensorProto.INT64, [1], [v])
               for k, v in (("start", 0), ("end", 29), ("axis", 1))]
  x = helper.make_tensor_value_info("obs", onnx.TensorProto.FLOAT, [1, 997])
  y = helper.make_tensor_value_info("actions", onnx.TensorProto.FLOAT, [1, 29])
  model = helper.make_model(helper.make_graph([node], "test", [x], [y], constants),
                            opset_imports=[helper.make_opsetid("", 17)], ir_version=9)
  metadata = {"joint_names": ",".join(f"j{i}" for i in range(29))}
  for key in ("default_joint_pos", "action_scale", "joint_stiffness", "joint_damping"):
    metadata[key] = ",".join(["1"] * 29)
  helper.set_model_props(model, metadata)
  return model.SerializeToString(), "".join(f"{k}={v}\n" for k, v in metadata.items())


@pytest.fixture
def root(tmp_path):
  test = tmp_path / "test"
  test.mkdir()
  cases = [dict(case=f"case_{i}", course="flat") for i in range(48)]
  ar.dump(test / "matrix.json", {"protocol": {"cases": cases}})
  summary = dict(complete=True, models={}, episodes=[], matrix_sha256=ar.sha(test / "matrix.json"))
  network, metadata = graph()
  for name, (variant, seed) in ar.RUNS.items():
    config = dict(ascent=variant, seed=seed, num_envs=128, rollout_steps=24, ppo_epochs=2,
                  scan_lr=6e-5, physics_hz=500, control_hz=50)
    previous = None
    for start, tag in ((0, name), (64, name + "_long")):
      run = tmp_path / "train" / tag
      run.mkdir(parents=True)
      training = dict(config, iters=start + 64, start_update=start, resume_sha256=previous,
                      init_perceptive="/home/private/model")
      (run / "training_scan.json").write_text(json.dumps(training))
      (run / "updates.jsonl").write_text("".join(json.dumps({"update": i + 1 + start}) + "\n" for i in range(64)))
      opt = {"state": {0: {"step": 1}}, "param_groups": [{"params": [0], "lr": 6e-5}]}
      actor = {"a": torch.tensor([seed])}
      rng = dict.fromkeys(["python", "numpy", "torch_cpu", "torch_cuda"])
      torch.save(dict(format="g1.ppo", version=1, update=start + 64, config=config, rng=rng,
                      actor=actor, critic=actor, actor_opt=opt, critic_opt=opt), run / "trainer.pt")
      previous = ar.sha(run / "trainer.pt")
      torch.save(actor, run / "actor_perceptive.pt")
  for tag in ar.MODELS:
    run = tmp_path / "train" / tag
    model = tmp_path / "models" / tag
    model.mkdir(parents=True)
    (model / "perceptive.onnx").write_bytes(network)
    h = ar.sha(model / "perceptive.onnx")
    entry = dict(sha256=h, input_dim=997, checkpoint_sha256=ar.sha(run / "actor_perceptive.pt"))
    ar.dump(model / "manifest.json", dict(models={"perceptive": entry}, control_metadata={"full_precision": True}))
    folder = test / tag
    folder.mkdir()
    (folder / "meta.txt").write_text(metadata)
    summary["models"][tag] = dict(sha256=h, meta_sha256=ar.sha(folder / "meta.txt"))
    summary["episodes"].extend(dict(c, actor=tag, cli=["/tmp/private"] * 4 + ["x"] * 6, csv="x.csv") for c in cases)
  (test / "summary.json").write_text(json.dumps(summary))
  (test / "x.csv").write_text("omitted")
  (test / "flat.mjb").write_text("omitted")
  return tmp_path


def test_roundtrip(root):
  path = root / "output.zip"
  ar.archive(root, path)
  assert path.with_suffix(".zip.sha256").read_text().split()[0] == ar.sha(path)
  dest = root / "extracted kit"
  with ZipFile(path) as z:
    files = z.namelist()
    assert all(not Path(n).is_absolute() and ".." not in Path(n).parts for n in files)
    assert not any(n.endswith((".csv", ".mjb")) for n in files)
    assert sum(n.endswith("trainer.pt") for n in files) == 4
    assert sum(n.endswith("actor_perceptive.pt") for n in files) == 4
    assert sum(n.endswith("perceptive.onnx") for n in files) == 8
    assert sum(n.endswith("meta.txt") for n in files) == 8
    assert sum(n.endswith("updates.jsonl") for n in files) == 8
    assert all(b"private" not in z.read(n) for n in files if n.endswith(".json"))
    z.extractall(dest)
  cmd = [sys.executable, "-B", dest / "smoke.py", "--verify"]
  subprocess.run(cmd, check=True)
  (dest / "models/control_s1_long/perceptive.onnx").write_bytes(b"damaged")
  assert subprocess.run(cmd, capture_output=True).returncode != 0
  with pytest.raises(FileExistsError):
    ar.archive(root, path)


@pytest.mark.parametrize("issue", ["config", "resume", "updates", "actor", "onnx", "matrix"])
def test_invalid_inputs_do_not_publish(root, issue):
  run = root / "train/control_s1_long"
  if issue in ("config", "resume"):
    config = run / "training_scan.json"
    data = json.loads(config.read_bytes())
    data["seed" if issue == "config" else "resume_sha256"] = 0
    config.write_text(json.dumps(data))
  elif issue == "updates":
    (run / "updates.jsonl").write_text('{"update": 65}\n')
  elif issue == "actor":
    torch.save({"a": torch.tensor([0])}, run / "actor_perceptive.pt")
  elif issue == "onnx":
    (root / "models/control_s1_long/perceptive.onnx").write_bytes(b"changed")
  else:
    (root / "test/matrix.json").write_text("{}")
  output = root / "bad.zip"
  with pytest.raises(ValueError):
    ar.archive(root, output)
  assert not output.exists()
