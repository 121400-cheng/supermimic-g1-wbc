"""Tiny CPU fixtures for the paired foothold export, report checks and archive."""
import json
import shutil
from zipfile import ZipFile

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("onnx")
pytest.importorskip("onnxruntime")
from test_archive_adaptation import fake_export, servo  # noqa: E402
from tools import archive_foothold as kit, eval_foothold as ev, export_aligned, export_foothold as ex  # noqa: E402
from tools.archive_ascent import dump, sha  # noqa: E402


def records(mode):
  rows = [dict(update=i+1, gap_samples=20, gap_ticks=200, wall_ticks=7, wall_intervals=2, visible_samples=4,
               hidden_wall_intervals=1, truncated_slots=0,
               first_support=1, second_support=2, applied_reward=0. if mode == "control" else -0.375)
          for i in range(64)]
  totals = {k: sum(r[k] for r in rows) for k in (*ex.COUNTS, "applied_reward")}
  return rows, dict(schema=1, policy_samples=196608, mode=mode, **totals)


def training(root, source, name, *, isolated=False):
  pair, arm, seed = ex.RUNS[name]
  run, initial = root / "train" / name, source / "train" / f"robust_{pair}"
  run.mkdir(parents=True)
  initial.mkdir(parents=True, exist_ok=True)
  ticks = list(range(0, 13, 2))
  fixed = dict(foothold=arm, foothold_recipe=1, seed=seed, ppo_epochs=2, scan_lr=3e-5, ascent="support",
               transport="tick", timing_recipe=2, servo="randomized", servo_recipe=1, integrator="euler",
               solver_iterations=100, line_search_iterations=50, num_envs=128, rollout_steps=24,
               physics_hz=500, control_hz=50, heading="imu_500hz", sensor_delay_ms=ticks, action_delay_ms=ticks,
               course_weights=[.10, .10, .18, .22, .40], gap_width_m=[.18, .26], gap_vx=[.69, .93])
  if isolated:
    fixed.update(foothold_recipe=2, isolate_decks=True)
  state = dict(format="g1.ppo", version=1, update=64, config=fixed,
               rng=dict.fromkeys(("python", "numpy", "torch_cpu", "torch_cuda")))
  for key, lr in (("actor", 3e-5), ("critic", 5e-4)):
    path = f"{key}_perceptive.pt"
    (initial / path).write_bytes(f"{pair}-{key}".encode())
    fixed[f"initial_{key}_sha256"] = sha(initial / path)
    state[key] = {"a": torch.tensor([seed, int(arm == "contact"), int(isolated)])}
    torch.save(state[key], run / path)
    state[key + "_opt"] = dict(param_groups=[{"params": [0], "lr": lr}], state={0: {"step": 512}})
  torch.save(state, run / "trainer.pt")
  scan = dict(fixed, iters=64, start_update=0, resume_sha256=None, init_perceptive="/home/private")
  (run / "training_scan.json").write_text(json.dumps(scan))
  rows, data = records(arm)
  (run / "updates.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
  bins = [[0] * 11 for _ in range(7)]
  bins[2][3] = 196608
  dump(run / "timing.json", dict(cell_ms=2, policy_samples=196608, physics_ticks=1966080,
                                  sample_counts_by_sensor_and_action=bins, first_step_observation_max_error=1e-7))
  dump(run / "servo.json", servo("randomized", seed))
  dump(run / "foothold.json", data)
  return run, initial


@pytest.mark.parametrize("mode", ["contact", "control"])
def test_rollout_counters_and_signed_reward(mode):
  cfg = dict(foothold=mode, iters=64, num_envs=128, rollout_steps=24)
  rows, data = records(mode)
  ex.validate_foothold(data, cfg, rows)
  with pytest.raises(ValueError):
    ex.validate_foothold({k:v for k,v in data.items() if k != "truncated_slots"}, cfg, rows)
  for patch in (dict(policy_samples=1), dict(gap_ticks=0), dict(first_support=85), dict(applied_reward=4.0),
                dict(hidden_wall_intervals=0), dict(truncated_slots=1)):
    with pytest.raises(ValueError):
      ex.validate_foothold(dict(data, **patch), cfg, rows)
  rows[0]["wall_ticks"] = 21
  with pytest.raises(ValueError, match="counters"):
    ex.validate_foothold(data, cfg, rows)
  rows, data = records(mode)
  rows[0]["applied_reward"] = 1.0 if mode == "control" else float("inf")
  with pytest.raises(ValueError):
    ex.validate_foothold(data, cfg, rows)


@pytest.mark.parametrize("damage", ["critic", "optimizer", "foothold", "seed", "servo", "gap_width_m", "initial"])
def test_verify_rejects_mismatched_training(tmp_path, damage):
  run, initial = training(tmp_path, tmp_path / "source", "contact_s2")
  assert ex.verify(run, initial, "contact_s2") == run / "actor_perceptive.pt"
  if damage == "critic":
    torch.save({"a": torch.zeros(2)}, run / "critic_perceptive.pt")
  elif damage == "initial":
    (initial / "actor_perceptive.pt").write_bytes(b"other")
  elif damage == "optimizer":
    state = torch.load(run / "trainer.pt", weights_only=True)
    state["actor_opt"]["state"][0]["step"] = 513
    torch.save(state, run / "trainer.pt")
  else:
    cfg = json.loads((run / "training_scan.json").read_bytes())
    cfg[damage] = {"foothold": "control", "seed": 10301, "servo": "nominal", "gap_width_m": [.18, .25]}[damage]
    (run / "training_scan.json").write_text(json.dumps(cfg))
  with pytest.raises(ValueError):
    ex.verify(run, initial, "contact_s2")


def test_isolation_geometry_is_not_interchangeable(tmp_path):
  run, initial = training(tmp_path, tmp_path / "source", "contact_s1")
  with pytest.raises(ValueError, match="foothold_recipe"):
    ex.verify(run, initial, "contact_s1", isolated=True)
  cfg = json.loads((run/"training_scan.json").read_bytes())
  state = torch.load(run/"trainer.pt", weights_only=True)
  for c in (cfg, state["config"]):
    c.update(foothold_recipe=2, isolate_decks=True)
  torch.save(state,run/"trainer.pt")
  (run / "training_scan.json").write_text(json.dumps(cfg))
  ex.verify(run, initial, "contact_s1", isolated=True)
  with pytest.raises(ValueError, match="foothold_recipe"):
    ex.verify(run, initial, "contact_s1")


@pytest.mark.parametrize("factorial", [False, True])
def test_export_and_portable_package(tmp_path, monkeypatch, factorial):
  root, source, output = tmp_path / "new", tmp_path / "old", tmp_path / "kit.zip"
  base = tmp_path / "unified_flagship_g1"
  base.mkdir()
  (base / "actor_loco4d.pt").write_bytes(b"base")
  for name in ex.RUNS:
    training(root, source, name)
  monkeypatch.setattr(export_aligned, "export_aligned", fake_export)
  ex.run(root, source, tmp_path, list(ex.RUNS))
  with pytest.raises(FileExistsError):
    ex.run(root, source, tmp_path, ["contact_s2"])
  models, raw = {}, root / "eval"
  (source / "models").mkdir()
  (tmp_path / "perceptive_g1").mkdir()
  for name in (*ex.BASES, *ex.RUNS):
    if name in ex.BASES:
      old = ex.BASES[name]
      shutil.copyfile(source / "train" / old / "actor_perceptive.pt", tmp_path / "perceptive_g1/actor_perceptive.pt")
      folder = source / "models" / old
      fake_export(tmp_path, folder, full_precision=True)
    else:
      folder = root / "models" / name
    meta = raw / name / "meta.txt"
    meta.parent.mkdir(parents=True)
    model = folder / "perceptive.onnx"
    meta.write_bytes(ev.metadata(model))
    models[name] = dict(path="/home/private/path", sha256=sha(model), meta_sha256=sha(meta))
  dump(raw / "matrix.json", dict(protocol=dict(cases=ev.matrix())))
  report = dict(complete=True, models=models, matrix_sha256=sha(raw / "matrix.json"), regression_matches=36)
  (raw / "summary.json").write_text(json.dumps(report))
  if factorial:
    revised = root / "isolated"
    for name in ex.RUNS:
      training(revised, source, name, isolated=True)
    ex.run(revised, source, tmp_path, list(ex.RUNS), isolated=True)
    extra = revised / "eval"
    additions = {}
    for name in ex.RUNS:
      model = revised / "models" / name / "perceptive.onnx"
      meta = extra / name / "meta.txt"
      meta.parent.mkdir(parents=True)
      meta.write_bytes(ev.metadata(model))
      additions[name] = dict(path="/home/private/path", sha256=sha(model), meta_sha256=sha(meta))
    shutil.copyfile(raw / "matrix.json", extra / "matrix.json")
    (extra / "summary.json").write_text(json.dumps(dict(report, models=additions, regression_matches=0)))

  def checked(path, build, jobs, rerun, full):
    if factorial and path == extra:
      assert not full and not rerun
      return dict(actors=list(additions), episodes=156, summary_sha256=sha(extra / "summary.json"))
    assert path == raw and full and not rerun
    return dict(actors=list(models), episodes=234, regression_matches=36, summary_sha256=sha(raw / "summary.json"))

  monkeypatch.setattr(ev, "recheck", checked)
  with pytest.raises(ValueError, match="matrix"):
    kit.archive(root, source, output)
  monkeypatch.setattr(kit, "MATRIX", sha(raw / "matrix.json"))
  kit.archive(root, source, output, include_isolated=factorial)
  assert sha(output) == output.with_suffix(".zip.sha256").read_text().split()[0]
  with ZipFile(output) as z:
    assert len(z.namelist()) == (79 if factorial else 42)
    assert sum(k.endswith("foothold.json") for k in z.namelist()) == (8 if factorial else 4)
    assert sum(k.endswith(".onnx") for k in z.namelist()) == (8 if factorial else 4)
    if factorial:
      paired = json.loads(z.read("test/isolated_summary.json"))
      for name, info in paired["models"].items():
        assert info["path"] == f"models/isolated_{name}/perceptive.onnx"
        assert info["sha256"] != models[name]["sha256"]
    assert not any(k.endswith((".csv", ".mjb")) for k in z.namelist())
    assert b"private" not in z.read("test/summary.json")
    assert b"private" not in z.read("train/contact_s1/training_scan.json")
    assert json.loads(z.read("index.json"))["audit"]["episodes"] == 234
  with pytest.raises(FileExistsError):
    kit.archive(root, source, output)
  report["regression_matches"] -= 1
  (raw / "summary.json").write_text(json.dumps(report))
  with pytest.raises(ValueError, match="evaluation"):
    kit.archive(root, source, tmp_path / "bad.zip")
  assert not (tmp_path / "bad.zip").exists()
