"""Tiny CPU models and synthetic update logs for the portable timing kit."""
import json
from zipfile import ZipFile

import pytest

torch = pytest.importorskip("torch")
onnx = pytest.importorskip("onnx")
pytest.importorskip("onnxruntime")
from tools import archive_timing as kit


def graph():
  h = onnx.helper
  x = h.make_tensor_value_info("obs", onnx.TensorProto.FLOAT, [1, 997])
  y = h.make_tensor_value_info("actions", onnx.TensorProto.FLOAT, [1, 29])
  value = h.make_tensor("constant", onnx.TensorProto.FLOAT, [1, 29], [0.] * 29)
  node = h.make_node("Constant", [], ["actions"], value=value)
  model = h.make_model(h.make_graph([node], "smoke", [x], [y]),
                       opset_imports=[h.make_opsetid("", 17)], ir_version=9)
  metadata = {"joint_names": ",".join(f"joint{i}" for i in range(29))}
  for key in ("default_joint_pos", "action_scale", "joint_stiffness", "joint_damping"):
    metadata[key] = ",".join(["1"] * 29)
  h.set_model_props(model, metadata)
  return model.SerializeToString(), "".join(f"{k}={v}\n" for k, v in metadata.items())


def timing(mode):
  bins = [[0] * 11 for _ in range(7)]
  bins[0][0] = bins[0][10 if mode == "step" else 4] = 98304
  return dict(cell_ms=2, policy_samples=196608, physics_ticks=1966080,
              sample_counts_by_sensor_and_action=bins, first_step_observation_max_error=1e-7)


@pytest.fixture
def inputs(tmp_path):
  root, source = tmp_path / "experiment", tmp_path / "source"
  graph_bytes, meta = graph()
  models = {"baseline_s1": {}, "baseline_s2": {}}
  for name, (stage, mode, seed) in kit.RUNS.items():
    run, origin = root / "train" / name, source / "train" / f"ascent_{stage}_long"
    run.mkdir(parents=True)
    origin.mkdir(parents=True, exist_ok=True)
    config = dict(seed=seed, ppo_epochs=2, scan_lr=3e-5, transport=mode, timing_recipe=2, ascent="support",
                  integrator="euler", solver_iterations=100, line_search_iterations=50, num_envs=128,
                  rollout_steps=24, physics_hz=500, control_hz=50, heading="imu_500hz")
    ticks = list(range(0, 13, 2))
    config["sensor_delay_ms"] = [0] if mode == "step" else ticks
    config["action_delay_ms"] = [0, 20] if mode == "step" else ticks
    state = dict(format="g1.ppo", version=1, update=64, config=config,
                 rng=dict.fromkeys(("python", "numpy", "torch_cpu", "torch_cuda")))
    for key in ("actor", "critic"):
      file = f"{key}_perceptive.pt"
      (origin / file).write_bytes(b"original")
      config[f"initial_{key}_sha256"] = kit.ar.sha(origin / file)
      state[key] = {"a": torch.tensor([seed])}
      torch.save(state[key], run / file)
      state[key + "_opt"] = dict(param_groups=[{"params": [0], "lr": .01}], state={0: {"step": 512}})
    torch.save(state, run / "trainer.pt")
    scan = dict(config, iters=64, start_update=0, resume_sha256=None, init_perceptive="/home/private")
    (run / "training_scan.json").write_text(json.dumps(scan))
    (run / "updates.jsonl").write_text("".join(json.dumps({"update": i + 1}) + "\n" for i in range(64)))
    kit.ar.dump(run / "timing.json", timing(mode))
    folder = root / "models" / name
    folder.mkdir(parents=True)
    (folder / "perceptive.onnx").write_bytes(graph_bytes)
    info = dict(input_dim=997, checkpoint_sha256=kit.ar.sha(run / "actor_perceptive.pt"),
                sha256=kit.ar.sha(folder / "perceptive.onnx"))
    kit.ar.dump(folder / "manifest.json", dict(models={"perceptive": info}, control_metadata={"full_precision": True}))
    folder = root / "eval" / name
    folder.mkdir(parents=True)
    (folder / "meta.txt").write_text(meta)
    models[name] = dict(sha256=info["sha256"], meta_sha256=kit.ar.sha(folder / "meta.txt"))
  cases = kit.eval_alignment.matrix()
  rows = [dict(c, actor=name, max_lateral_m=.05, passed=True, fall=False, stop=False, both_first=True,
               both_summit=True, clean_pass=True, wall=False, pit=False) for c in cases for name in models]
  stats, pairs = kit.eval_alignment.aggregate(rows, cases)
  matrix = root / "eval/matrix.json"
  kit.ar.dump(matrix, dict(protocol=dict(cases=cases)))
  kit.ar.dump(root / "eval/summary.json", dict(matrix_sha256=kit.ar.sha(matrix), models=models, complete=True,
                                               episodes=rows, stats=stats, paired=pairs))
  return root, source, tmp_path / "kit.zip"


def test_portable_smoke_and_inventory(inputs):
  kit.archive(*inputs)
  path = inputs[-1]
  assert kit.ar.sha(path) == path.with_suffix(".zip.sha256").read_text().split()[0]
  with ZipFile(path) as z:
    assert len(z.namelist()) == 34
    assert sum(p.endswith(".pt") for p in z.namelist()) == 4
    assert not any(p.endswith((".csv", ".mjb")) for p in z.namelist())
    for name in kit.RUNS:
      assert f"test/{name}/meta.txt" in z.namelist()
      assert f"train/{name}/trainer.pt" in z.namelist()
      assert b"private" not in z.read(f"train/{name}/training_scan.json")
  with pytest.raises(FileExistsError):
    kit.archive(*inputs)


@pytest.mark.parametrize("damage", ["counts", "bin", "samples", "cell", "accuracy"])
def test_invalid_timing(damage):
  record = timing("step")
  config = dict(transport="step", iters=64, rollout_steps=24, num_envs=128,
                sensor_delay_ms=[0], action_delay_ms=[0, 20])
  if damage == "counts":
    record["sample_counts_by_sensor_and_action"][0][0] -= 1
  elif damage == "bin":
    record["sample_counts_by_sensor_and_action"][0][0] -= 1
    record["sample_counts_by_sensor_and_action"][0][1] += 1
  else:
    record[{"cell": "cell_ms", "samples": "policy_samples", "accuracy": "first_step_observation_max_error"}[damage]] = 42
  with pytest.raises(ValueError):
    kit.validate_timing(record, config)


def test_wrong_metadata_fails_before_release(inputs):
  (inputs[0] / "eval/control_s1/meta.txt").write_text("changed")
  with pytest.raises(ValueError, match="mismatch"):
    kit.archive(*inputs)
  assert not inputs[-1].exists()
