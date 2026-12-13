"""Four synthetic trainers, small ONNX fixtures and 312 paired episodes, no runs/ access."""
import json
from zipfile import ZipFile

import pytest

torch = pytest.importorskip("torch")
onnx = pytest.importorskip("onnx")
pytest.importorskip("onnxruntime")
from tools import archive_adaptation as kit, eval_adaptation as ev, export_adaptation as export, export_aligned  # noqa: E402
from tools.archive_ascent import dump, sha  # noqa: E402


def servo(mode, seed):
  random = mode == "randomized"
  hist = [3072] * 64 if random else [196608] + [0] * 63
  return dict(schema=1, mode=mode, seed=seed+971003, policy_samples=196608, physics_ticks=1966080,
              joint_ticks=57016320, profiles=["nominal", "play", "friction", "bandwidth", "combined"],
              counts=[49152, 24576, 24576, 24576, 73728] if random else [196608, 0, 0, 0, 0],
              code_counts=hist, grid=dict(play_mrad=[1., 3.], friction_fraction=[.00125, .00375], tau_ms=[2., 6.]),
              maxima=dict(play_rad=.003 if random else 0, friction_nm=.5 if random else 0,
                          filtered_delta_nm=25 if random else 0))


def training(root, source, name):
  stage, mode, seed = export.RUNS[name]
  run, initial = root / "train" / name, source / "train" / f"timed_{stage}"
  run.mkdir(parents=True)
  initial.mkdir(parents=True, exist_ok=True)
  ticks = list(range(0, 13, 2))
  cfg = dict(seed=seed, ppo_epochs=2, scan_lr=3e-5, transport="tick", timing_recipe=2, ascent="support",
             servo=mode, servo_recipe=1, integrator="euler", solver_iterations=100, line_search_iterations=50, num_envs=128,
             rollout_steps=24, physics_hz=500, control_hz=50, heading="imu_500hz", sensor_delay_ms=ticks,
             action_delay_ms=ticks)
  state = dict(format="g1.ppo", version=1, update=64, config=cfg,
               rng=dict.fromkeys(("python", "numpy", "torch_cpu", "torch_cuda")))
  for key, lr in (("actor", 3e-5), ("critic", 5e-4)):
    path = f"{key}_perceptive.pt"
    (initial / path).write_bytes(f"{stage}-{key}".encode())
    cfg[f"initial_{key}_sha256"] = sha(initial / path)
    state[key] = {"a": torch.tensor([seed, int(mode == "randomized")])}
    torch.save(state[key], run / path)
    state[key + "_opt"] = dict(param_groups=[{"params": [0], "lr": lr}], state={0: {"step": 512}})
  torch.save(state, run / "trainer.pt")
  scan = dict(cfg, iters=64, start_update=0, resume_sha256=None, init_perceptive="/home/private")
  (run / "training_scan.json").write_text(json.dumps(scan))
  (run / "updates.jsonl").write_text("".join(json.dumps({"update": i + 1}) + "\n" for i in range(64)))
  bins = [[0] * 11 for _ in range(7)]
  bins[2][3] = 196608
  dump(run / "timing.json", dict(cell_ms=2, policy_samples=196608, physics_ticks=1966080,
                                  sample_counts_by_sensor_and_action=bins, first_step_observation_max_error=1e-7))
  dump(run / "servo.json", servo(mode, seed))
  return run, initial


def fake_export(work, dest, *, full_precision):
  assert full_precision
  assert (work / "unified_flagship_g1/actor_loco4d.pt").read_bytes() == b"base"
  actor_hash = sha(work / "perceptive_g1/actor_perceptive.pt")
  h = onnx.helper
  x = h.make_tensor_value_info("obs", onnx.TensorProto.FLOAT, [1, 997])
  y = h.make_tensor_value_info("actions", onnx.TensorProto.FLOAT, [1, 29])
  value = h.make_tensor("constant", onnx.TensorProto.FLOAT, [1, 29], [0.] * 29)
  node = h.make_node("Constant", [], ["actions"], value=value)
  model = h.make_model(h.make_graph([node], "smoke", [x], [y]),
                       opset_imports=[h.make_opsetid("", 17)], ir_version=9)
  metadata = {"joint_names": ",".join(f"joint{i}" for i in range(29))}
  for k in ("default_joint_pos", "action_scale", "joint_stiffness", "joint_damping"):
    metadata[k] = ",".join(["1"] * 29)
  h.set_model_props(model, dict(metadata, source_checkpoint_sha256=actor_hash))
  dest.mkdir()
  onnx.save_model(model, str(dest / "perceptive.onnx"))
  details = dict(input_dim=997, checkpoint_sha256=actor_hash, sha256=sha(dest / "perceptive.onnx"))
  checks = [dict(case=name, perceptive={"actor_vs_ort_max_abs": 1e-6})
            for name in ("flat", "partial_gate", "step", "gap", "outlier_history")]
  dump(dest / "manifest.json", dict(models={"perceptive": details}, control_metadata={"full_precision": True},
                                    checks=checks))


def evaluated(root, source):
  folder = root / "eval"
  models, rows, cases = {}, [], ev.matrix()
  for name in [*kit.BASES, *kit.RUNS]:
    path = root / "models" / name / "perceptive.onnx"
    if name in kit.BASES:
      path = source / "models" / kit.BASES[name] / "perceptive.onnx"
      path.parent.mkdir(parents=True)
      path.write_bytes(name.encode())
    meta = folder / name / "meta.txt"
    meta.parent.mkdir(parents=True)
    meta.write_bytes(ev.eval_ascent.metadata(root / "models/control_s1/perceptive.onnx"))
    models[name] = dict(path=str(path), sha256=sha(path), meta_sha256=sha(meta))
    for c in cases:
      csv = meta.parent / (c["case"] + ".csv")
      report = csv.with_suffix(".servo.json")
      csv.write_bytes(b"ticks\n1\n")
      width, loss, _ = ev.servo_stress.PROFILES[ev.ACTIVE.get(c["profile"], "baseline")]
      activation = dict(joint_ticks=29, half_width_mrad=width, passive_fraction=loss, smoothing_rad_s=.2,
                        play_offset=int(bool(width)), play_held=0, friction_active=int(bool(loss)), bypass=0,
                        dissipation_j=loss, peak_offset_rad=width * .001, peak_friction_nm=loss)
      dump(report, activation)
      rows.append(dict(c, actor=name, max_lateral_m=.05, passed=True, fall=False, stop=False, both_first=True,
                       both_summit=True, clean_pass=True, wall=False, pit=False, no_contact=True, drop=False,
                       ticks=1, servo=activation, csv=f"{name}/{csv.name}", csv_sha256=sha(csv),
                       servo_file=f"{name}/{report.name}", servo_sha256=sha(report)))
  stats, paired = ev.aggregate(rows, cases)
  matrix = folder / "matrix.json"
  dump(matrix, dict(protocol=dict(cases=cases, primary=list(ev.MAIN), supplementary=["wait"], hashes=ev.PINNED)))
  ev.dump(folder / "summary.json", dict(matrix_sha256=sha(matrix), models=models, complete=True,
                                        episodes=rows, stats=stats, paired=paired))


@pytest.mark.parametrize("damage", ["wrong_seed", "servo", "missing_update", "critic", "actor_opt", "critic_opt"])
def test_export_checks_training_and_initial_pair(tmp_path, damage):
  run, initial = training(tmp_path, tmp_path / "source", "robust_s2")
  assert export.verify(run, initial, "robust_s2") == run / "actor_perceptive.pt"
  if damage in ("wrong_seed", "servo"):
    config = json.loads((run / "training_scan.json").read_bytes())
    config.update({"seed": 6329} if damage == "wrong_seed" else {"servo": "nominal"})
    (run / "training_scan.json").write_text(json.dumps(config))
  elif damage == "missing_update":
    (run / "updates.jsonl").write_bytes(b"")
  elif damage == "critic":
    (initial / "critic_perceptive.pt").write_bytes(b"other")
  else:
    state = torch.load(run / "trainer.pt", weights_only=True)
    state[damage]["state"][0]["step"] = 511
    torch.save(state, run / "trainer.pt")
  with pytest.raises(ValueError):
    export.verify(run, initial, "robust_s2")


@pytest.mark.parametrize("mode", ["nominal", "randomized"])
def test_servo_code_histogram_and_limits(mode):
  cfg = dict(seed=6329, servo=mode, iters=64, rollout_steps=24, num_envs=128)
  report = servo(mode, cfg["seed"])
  kit.validate_servo(report, cfg)
  for patch in [dict(code_counts=[0]*64), dict(joint_ticks=1), dict(seed=1),
                dict(maxima=dict(report["maxima"], play_rad=.004)),
                dict(maxima=dict(report["maxima"], filtered_delta_nm=0 if mode == "randomized" else 1))]:
    with pytest.raises(ValueError):
      kit.validate_servo(dict(report, **patch), cfg)


def test_onnx_embedded_source_must_match_checkpoint_even_if_manifest_was_rewritten(tmp_path):
  actor, base = tmp_path / "perceptive_g1/actor_perceptive.pt", tmp_path / "unified_flagship_g1/actor_loco4d.pt"
  for path in (actor, base):
    path.parent.mkdir()
    path.write_bytes(b"base")
  dest = tmp_path / "policy"
  fake_export(tmp_path, dest, full_precision=True)
  actor.write_bytes(b"another actor")
  manifest = json.loads((dest / "manifest.json").read_bytes())
  manifest["models"]["perceptive"]["checkpoint_sha256"] = sha(actor)
  dump(dest / "manifest.json", manifest)
  with pytest.raises(ValueError, match="export"):
    export.validate_export(dest, actor)


def test_synthetic_export_archive_offline_smoke_and_tampering(tmp_path, monkeypatch):
  root, source, output = tmp_path / "adapt", tmp_path / "align", tmp_path / "kit.zip"
  base = tmp_path / "unified_flagship_g1"
  base.mkdir()
  (base / "actor_loco4d.pt").write_bytes(b"base")
  for name in export.RUNS:
    training(root, source, name)
  monkeypatch.setattr(export_aligned, "export_aligned", fake_export)
  export.run(root, source, tmp_path, list(export.RUNS))
  with pytest.raises(FileExistsError):
    export.run(root, source, tmp_path, ["robust_s1"])
  evaluated(root, source)
  monkeypatch.setattr(kit, "MATRIX", sha(root / "eval/matrix.json"))
  kit.archive(root, source, output)
  assert sha(output) == output.with_suffix(".zip.sha256").read_text().split()[0]
  with ZipFile(output) as z:
    assert len(z.namelist()) == 38
    assert sum(p.endswith(".pt") for p in z.namelist()) == 4
    assert sum(p.endswith(".onnx") for p in z.namelist()) == 4
    assert not any(p.endswith((".csv", ".mjb")) for p in z.namelist())
    assert str(tmp_path).encode() not in z.read("test/summary.json")
    for name in export.RUNS:
      assert f"test/{name}/meta.txt" in z.namelist()
      assert f"train/{name}/servo.json" in z.namelist()
      assert b"private" not in z.read(f"train/{name}/training_scan.json")
  with pytest.raises(FileExistsError):
    kit.archive(root, source, output)
  next((root / "eval/robust_s2").glob("*.servo.json")).write_bytes(b"{}")
  with pytest.raises(ValueError, match="evidence"):
    kit.archive(root, source, tmp_path / "bad.zip")
  assert not (tmp_path / "bad.zip").exists()
