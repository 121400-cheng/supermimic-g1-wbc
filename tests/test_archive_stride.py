"""Synthetic stride exports and frozen audit records. No simulator or real training files."""
import json
import shutil
from zipfile import ZipFile

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("onnx")
pytest.importorskip("onnxruntime")
from test_archive_adaptation import fake_export, servo  # noqa: E402
from test_archive_foothold import records  # noqa: E402
from tools import archive_stride as kit, eval_stride  # noqa: E402
from tools.archive_ascent import dump, sha  # noqa: E402
from tools.eval_ascent import metadata  # noqa: E402


def make_training(source, root, pair):
  seed = kit.SEEDS[pair]
  initial = source / "isolated/train" / f"contact_{pair}"
  fallback = source / "train" / f"control_{pair}" / "actor_perceptive.pt"
  initial.mkdir(parents=True)
  fallback.parent.mkdir(parents=True)
  control = {prefix + "weight": torch.tensor([seed]) for prefix in kit.ADAPTER}
  contact = {k: v + 1 for k, v in control.items()}
  control["base.weight"] = contact["base.weight"] = torch.tensor([0.])
  critic = {"value": torch.tensor([1.])}
  torch.save(control, fallback)
  torch.save(contact, initial / "actor_perceptive.pt")
  torch.save(critic, initial / "critic_perceptive.pt")
  actor = {**contact, **{"fallback." + k: v for k, v in control.items() if k.startswith(kit.ADAPTER)}}
  frozen, run = (root / "train" / f"{kind}_{pair}" for kind in ("route", "plan"))
  frozen.mkdir(parents=True)
  run.mkdir(parents=True)
  torch.save(actor, frozen / "actor_perceptive.pt")
  actor["scan_trunk.weight"] = actor["scan_trunk.weight"] + 10
  torch.save(actor, run / "actor_perceptive.pt")
  torch.save(critic, run / "critic_perceptive.pt")
  ticks = list(range(0, 13, 2))
  cfg = dict(seed=seed, num_envs=128, rollout_steps=24, ppo_epochs=2, scan_lr=3e-5,
             transport="tick", timing_recipe=2, servo="randomized", servo_recipe=1, ascent="support",
             sensor_delay_ms=ticks, action_delay_ms=ticks, physics_hz=500, control_hz=50, stride_recipe=1,
             integrator="euler", solver_iterations=100, line_search_iterations=50, heading="imu_500hz",
             course_weights=[.1,.1,.18,.22,.4], gap_width_m=[.18,.26], gap_vx=[.69,.93],
             foothold="contact", foothold_recipe=2, isolate_decks=True, retention=0.,
             initial_actor_sha256=sha(initial / "actor_perceptive.pt"),
             initial_critic_sha256=sha(initial / "critic_perceptive.pt"), fallback_sha256=sha(fallback))
  state = dict(format="g1.ppo", version=1, update=64, config=cfg, actor=actor, critic=critic,
               rng=dict.fromkeys(("python", "numpy", "torch_cpu", "torch_cuda")))
  for key, lr in (("actor", 3e-5), ("critic", 5e-4)):
    state[f"{key}_opt"] = dict(param_groups=[{"params": [0], "lr": lr}], state={0: {"step": 512}})
  torch.save(state, run / "trainer.pt")
  scan = dict(cfg, iters=64, start_update=0, resume_sha256=None, init_perceptive="/home/private")
  (run / "training_scan.json").write_text(json.dumps(scan))
  rows, foothold = records("contact")
  stride = dict(routed_samples=12, off_course_samples=2, route_flips=1, takeoffs=1, clean_landings=1,
                close_support=1, high_swings=0, plan_reward=25.)
  (run / "updates.jsonl").write_text("".join(json.dumps(dict(r, **stride)) + "\n" for r in rows))
  dump(run / "foothold.json", foothold)
  dump(run / "stride.json", dict(schema=1, policy_samples=196608, **{k: 64*v for k, v in stride.items()}))
  bins = [[0]*11 for _ in range(7)]
  bins[2][3] = 196608
  dump(run / "timing.json", dict(cell_ms=2, policy_samples=196608, physics_ticks=1966080,
                                  sample_counts_by_sensor_and_action=bins, first_step_observation_max_error=1e-7))
  dump(run / "servo.json", servo("randomized", seed))
  return run, initial, fallback


def evaluation(root, audit, *, monitor=False):
  raw = root / "eval"
  models, rows = {}, []
  (root / "models").mkdir()
  (root / "unified_flagship_g1").mkdir()
  (root / "unified_flagship_g1/actor_loco4d.pt").write_bytes(b"base")
  (root / "perceptive_g1").mkdir()
  for name in (["plan_s1","plan_s2"] if monitor else kit.MODELS):
    folder = root / "models" / name
    shutil.copyfile(root / "train" / name / "actor_perceptive.pt", root / "perceptive_g1/actor_perceptive.pt")
    fake_export(root, folder, full_precision=True)
    path, meta = folder / "perceptive.onnx", raw / name / "meta.txt"
    meta.parent.mkdir(parents=True)
    meta.write_bytes(metadata(path))
    models[name] = dict(path=f"models/{name}/perceptive.onnx", sha256=sha(path), meta_sha256=sha(meta))
  cases = eval_stride.matrix()
  for name in sorted(models if monitor else kit.ACTORS):
    models.setdefault(name, dict(path=f"external/{name}", sha256="0"*64, meta_sha256=sha(meta)))
    for case in cases:
      activation = dict(joint_ticks=29, play_offset=0, play_held=0, friction_active=0, bypass=0, dissipation_j=0.)
      linked = case["split"] == "regression" and name.startswith(("default_", "specialist_"))
      rows.append(dict(case, actor=name, ticks=1, passed=True, fall=False, stop=False, drop=False,
                       both_first=True, both_summit=True, clean_pass=True, wall=False, pit=False,
                       no_contact=True, servo=activation, max_lateral_m=.1,
                       **({"prior_csv_sha256": "0"*64} if linked else {})))
  stats, paired = eval_stride.aggregate(rows, cases)
  dump(raw / "matrix.json", dict(protocol=dict(cases=cases)))
  matrix = sha(raw / "matrix.json")
  matches = 0 if monitor else 156
  dump(raw / "summary.json", dict(models=models, episodes=rows, stats=stats, paired=paired, complete=True,
                                   matrix_sha256=matrix, regression_matches=matches))
  dump(audit, dict(actors=list(models), episodes=len(rows), ticks=len(rows), native_regenerated=True, regression_matches=matches,
                   summary_sha256=sha(raw / "summary.json"), matrix_sha256=matrix))


def test_matched_ablation(tmp_path, monkeypatch):
  root, source = tmp_path / "stride", tmp_path / "source"
  audit, other, output = tmp_path/"proof.json", tmp_path/"ablation.json", tmp_path/"kit.zip"
  for pair in kit.SEEDS:
    src, _, _ = make_training(source, root, pair)
    run = root/"ablation"/"train"/src.name
    shutil.copytree(src,run)
    state = kit.weights(run/"trainer.pt")
    state["config"]["stride_monitor_only"] = True
    torch.save(state,run/"trainer.pt")
    scan = run/"training_scan.json"
    scan.write_text(json.dumps(dict(json.loads(scan.read_bytes()),stride_monitor_only=True)))
  evaluation(root,audit)
  evaluation(root/"ablation",other,monitor=True)
  monkeypatch.setattr(kit, "MATRIX", sha(root/"eval"/"matrix.json"))
  kit.archive(root,source,audit,output,monitor_audit=other)
  with ZipFile(output) as z:
    index = json.loads(z.read("index.json"))
    assert index["monitor_audit"]["episodes"] == 106
    assert len(index["models"]) == 6
    assert index["models"]["monitor_s1"]["trainer"] == "train/monitor_s1/trainer.pt"
    assert "test/ablation/audit.json" in z.namelist()
  with pytest.raises(ValueError,match="condition"):
    kit.training(run,source/"isolated/train/contact_s2",source/"train/control_s2/actor_perceptive.pt",
                 tmp_path/"bad","s2")


@pytest.mark.parametrize("damage", ["stride", "recipe", "critic", "actor_opt", "critic_opt", "initial"])
def test_report_and_checkpoint_integrity(tmp_path, damage):
  run, initial, fallback = make_training(tmp_path / "source", tmp_path, "s1")
  if damage in ("critic", "actor_opt", "critic_opt"):
    state = kit.weights(run / "trainer.pt")
    if damage == "critic":
      state[damage]["value"] += 1
    else:
      state[damage]["state"][0]["step"] -= 1
    torch.save(state, run / "trainer.pt")
  elif damage == "initial":
    fallback.write_bytes(b"changed")
  elif damage == "stride":
    stats = json.loads((run / "stride.json").read_bytes())
    dump(run / "stride.json", dict(stats, route_flips=0))
  else:
    cfg = json.loads((run / "training_scan.json").read_bytes())
    cfg["retention"] = 4.
    (run / "training_scan.json").write_text(json.dumps(cfg))
  with pytest.raises(ValueError):
    kit.training(run, initial, fallback, tmp_path / "stage", "s1")


@pytest.mark.parametrize("kind,key", [("route","scan_trunk.weight"), ("plan","fallback.scan_trunk.weight"),
                                      ("plan","base.weight")])
def test_frozen_tensors_cannot_change(tmp_path, kind, key):
  _, initial, fallback = make_training(tmp_path / "source", tmp_path, "s2")
  path = tmp_path / "train" / f"{kind}_s2" / "actor_perceptive.pt"
  data = kit.weights(path)
  data[key] += 2
  torch.save(data, path)
  with pytest.raises(ValueError, match="frozen"):
    kit.verify_actor(path, kit.weights(initial / "actor_perceptive.pt"), kit.weights(fallback), kind == "plan")


def test_package_and_replay_proof(tmp_path, monkeypatch):
  root, source = tmp_path / "stride", tmp_path / "source"
  audit, output = tmp_path / "proof.json", tmp_path / "stride.zip"
  for pair in kit.SEEDS:
    make_training(source, root, pair)
  evaluation(root, audit)
  proof = json.loads(audit.read_bytes())
  with pytest.raises(ValueError, match="audit"):
    kit.archive(root, source, audit, output)
  monkeypatch.setattr(kit, "MATRIX", proof["matrix_sha256"])
  for change in (dict(native_regenerated=False), dict(episodes=423), dict(summary_sha256="bad")):
    dump(audit, dict(proof, **change))
    with pytest.raises(ValueError, match="audit"):
      kit.archive(root, source, audit, output)
    assert not output.exists()
  dump(audit, proof)
  kit.archive(root, source, audit, output)
  assert output.with_suffix(".zip.sha256").read_text().split()[0] == sha(output)
  with ZipFile(output) as z:
    assert len(z.namelist()) == 33
    assert sum(k.endswith(".pt") for k in z.namelist()) == 2
    assert sum(k.endswith(".onnx") for k in z.namelist()) == 4
    assert z.read("test/audit.json") == audit.read_bytes()
    assert z.read("test/summary.json") == (root / "eval/summary.json").read_bytes()
    assert b"private" not in z.read("train/plan_s1/training_scan.json")
    index = json.loads(z.read("index.json"))
    for name in kit.MODELS:
      assert ("trainer" in index["models"][name]) == name.startswith("plan")
      assert f"test/{name}/meta.txt" in z.namelist()
  with pytest.raises(FileExistsError):
    kit.archive(root, source, audit, output)
  raw = root / "eval/summary.json"
  data = json.loads(raw.read_bytes())
  data["episodes"][0] = data["episodes"][1]
  dump(raw, data)
  dump(audit, dict(proof, summary_sha256=sha(raw)))
  with pytest.raises(ValueError, match="Duplicate"):
    kit.archive(root, source, audit, tmp_path / "tampered.zip")
