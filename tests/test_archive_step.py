"""Small CPU-only Step archive, including real ONNX sessions and phase checkpoints."""
import json
from pathlib import Path
from zipfile import ZipFile

import pytest

torch = pytest.importorskip("torch")
onnx = pytest.importorskip("onnx")
pytest.importorskip("onnxruntime")
from test_archive_adaptation import fake_export  # noqa: E402
from step_policy import PhaseModel, HORIZON_MS, LOAD_N  # noqa: E402
from tools import archive_step as kit, calibrate_step as calibration, train_step as train  # noqa: E402
from tools.archive_ascent import dump, sha  # noqa: E402
from tools.eval_ascent import metadata  # noqa: E402


def phase(root, pair):
  net = PhaseModel()
  for p in net.parameters():
    p.data.zero_()
  recipe = dict(seed=train.SEEDS[pair], index_sha256="f"*64, batch=train.BATCH,
                horizon_ms=HORIZON_MS, load_n=LOAD_N, version=1)
  history = [dict(epoch=k, train=.1, validation=.2) for k in range(1, train.EPOCHS+1)]
  path = root/"train"/pair/"phase.pt"
  path.parent.mkdir(parents=True)
  opt = dict(state={i: dict(step=train.EPOCHS) for i, _ in enumerate(net.parameters())})
  torch.save(dict(recipe=recipe, epoch=train.EPOCHS, model=net.state_dict(), optimizer=opt, history=history,
                  rng=torch.Generator().get_state()), path)
  return dict(recipe=recipe, epoch=train.EPOCHS, last=history[-1], sha256=sha(path))


def reports(root, review):
  review.mkdir()
  fitted = {pair: phase(root, pair) for pair in ("s1", "s2")}
  fit = dict(models=fitted, data=dict(index_sha256="f"*64, counts=dict(regression=dict(frames=1))))
  dump(review/"fit.json", fit)
  records = [dict(case=c["case"], seed=s, clean_pass=False, passed=True, fall=False, wall_ms=2)
             for s in ("s1", "s2") for c in calibration.cases()]
  table = dict(matrix_sha256=kit.ev.SOURCE_MATRIX, profile="fixed", split="regression")
  for stage, values in (("lift", calibration.LIFTS), ("reach", calibration.REACHES)):
    table[stage] = [dict(gain=g, rows=records, totals=calibration.totals(records)) for g in values]
  dump(review/"calibration.json", table)
  gains = dict(lift_gain=calibration.LIFTS[0], reach_gain=calibration.REACHES[0],
               calibration_sha256=sha(review/"calibration.json"), predictors={p: f["sha256"] for p, f in fitted.items()})
  dump(root/"gains.json", gains)
  return gains


def models(root, source, gains):
  registry = {}
  (root/"unified_flagship_g1").mkdir()
  (root/"perceptive_g1").mkdir()
  (root/"unified_flagship_g1/actor_loco4d.pt").write_bytes(b"base")
  for name in sorted(kit.ev.ACTORS):
    pair = name[-2:]
    folder = source/"models"/f"control_{pair}" if name in kit.ev.BASES else root/"models"/name
    folder.parent.mkdir(parents=True, exist_ok=True)
    (root/"perceptive_g1/actor_perceptive.pt").write_bytes(name.encode())
    fake_export(root, folder, full_precision=True)
    file = folder/"perceptive.onnx"
    if name not in kit.ev.BASES:
      info = dict(name=name, lift_gain=gains["lift_gain"], reach_gain=gains["reach_gain"] if name.startswith("step") else 0.,
                  phase_sha256=gains["predictors"][pair], base_sha256=registry["base_"+pair]["sha256"],
                  policy_sha256=sha(Path("step_policy.py")))
      model = onnx.load_model(str(file))
      props = {p.key: p.value for p in model.metadata_props}
      onnx.helper.set_model_props(model, {**props, **{"step_"+k: str(v) for k, v in info.items()}})
      onnx.save_model(model, str(file))
      dump(folder/"manifest.json", dict(info, checked=4, active=2, onnx_sha256=sha(file), max_action_error=1.e-6))
    meta = root/"eval"/name/"meta.txt"
    meta.parent.mkdir(parents=True)
    meta.write_bytes(metadata(file))
    registry[name] = dict(sha256=sha(file), meta_sha256=sha(meta))
  return registry


def evaluation(root, review, registry):
  cases = kit.ev.matrix()
  rows = []
  servo = dict(joint_ticks=29, play_offset=0, play_held=0, friction_active=0, bypass=0, dissipation_j=0.)
  for name in registry:
    for case in cases:
      rows.append(dict(case, actor=name, ticks=1, passed=True, fall=False, stop=False, drop=False,
                       both_first=True, both_summit=True, clean_pass=True, wall=False, pit=False,
                       no_contact=True, servo=servo, max_lateral_m=.1, csv_sha256="c"*64, servo_sha256="d"*64,
                       prior_csv_sha256="c"*64, prior_servo_sha256="d"*64))
  stats, pairs = kit.ev.aggregate(rows, cases)
  raw = root/"eval"
  dump(raw/"matrix.json", dict(protocol=dict(cases=cases)))
  matrix = sha(raw/"matrix.json")
  dump(raw/"summary.json", dict(complete=True, models=registry, episodes=rows, stats=stats, paired=pairs,
                                matrix_sha256=matrix, regression_matches=78))
  result = sha(raw/"summary.json")
  dump(root/"audit.json", dict(native_regenerated=True, actors=list(registry), episodes=330, ticks=330,
                               regression_matches=78, matrix_sha256=matrix, summary_sha256=result))
  gains = json.loads((root/"gains.json").read_bytes())
  proof = json.loads((root/"audit.json").read_bytes())
  (review/"scores.csv").write_text("case,passed\ntrial,true\n")
  (review/"targets.csv").write_text("event\n1\n")
  dump(review/"summary.json", dict(scores_sha256=sha(review/"scores.csv"), gains=gains, audit=proof))
  dump(review/"replay.json", dict(summary_sha256=result, matrix_sha256=matrix, overall=dict(episodes=64)))
  dump(review/"targets.json", dict(summary_sha256=result, replay_sha256=sha(review/"replay.json"),
                                   events_sha256=sha(review/"targets.csv")))
  dump(review/"noise.json", dict(reference_summary_sha256=result, matrix_sha256=matrix, gains=gains,
                                 replay_matches=48, models={k: v["sha256"] for k, v in registry.items()}))
  links = {k: sha(review/k) for k in (*kit.REVIEW,"scores.csv") if k != "decision.json"}
  dump(review/"decision.json", dict(summary_sha256=result, audit_sha256=sha(root/"audit.json"),
                                    promote=False, sha256=links))
  return matrix


def test_archive_cpu_roundtrip_and_negative_proof(tmp_path, monkeypatch):
  root, review, source, out = tmp_path/"root", tmp_path/"review", tmp_path/"old", tmp_path/"test.zip"
  gains = reports(root, review)
  actors = models(root, source, gains)
  monkeypatch.setattr(kit, "MATRIX", evaluation(root, review, actors))
  kit.archive(root, source, review, out)
  assert out.with_suffix(".zip.sha256").read_text().split()[0] == sha(out)
  with ZipFile(out) as bundle:
    index = json.loads(bundle.read("index.json"))
    assert set(index["models"]) == kit.ev.ACTORS
    assert set(index["phases"]) == {"s1", "s2"}
    assert index["models"]["lift_s2"]["reach_gain"] == 0
    assert index["models"]["step_s2"]["reach_gain"] == gains["reach_gain"]
    assert bundle.read("test/audit.json") == (root/"audit.json").read_bytes()
    assert {"smoke.py", "phase_smoke.py", "step_policy.py", "train/s2/phase.pt"} <= set(bundle.namelist())
    assert {"review/noise.json", "review/targets.json", "review/targets.csv", "review/scores.csv"} <= set(bundle.namelist())
  with pytest.raises(FileExistsError):
    kit.archive(root, source, review, out)
  events = review/"targets.csv"
  unchanged = events.read_bytes()
  events.write_bytes(b"wrong landing")
  with pytest.raises(ValueError, match="target"):
    kit.archive(root, source, review, tmp_path/"corrupt.zip")
  events.write_bytes(unchanged)
  decision = review/"decision.json"
  dump(decision, dict(json.loads(decision.read_bytes()), promote=True))
  with pytest.raises(ValueError, match="decision"):
    kit.archive(root, source, review, tmp_path/"unsafe.zip")
  assert not (tmp_path/"unsafe.zip").exists()
  proof = root/"audit.json"
  dump(proof, dict(json.loads(proof.read_bytes()), native_regenerated=False))
  with pytest.raises(ValueError, match="audit"):
    kit.evaluation(root, tmp_path/"bad")


def test_manifest_and_training_linkages(tmp_path):
  root, review = tmp_path/"root", tmp_path/"review"
  gains = reports(root, review)
  fit = json.loads((review/"fit.json").read_bytes())
  path = root/"train/s1/phase.pt"
  stage = kit.validate_phase(path, "s1", fit)
  with pytest.raises(ValueError, match="checkpoint"):
    kit.validate_phase(path, "s2", fit)
  actors = {"base_s1": dict(sha256="base"), "lift_s1": dict(sha256="lift")}
  info = dict(name="lift_s1", onnx_sha256="lift", phase_sha256=stage["sha256"], base_sha256="base",
              lift_gain=gains["lift_gain"], reach_gain=0., checked=12, active=2, max_action_error=1e-6,
              policy_sha256=sha(Path("step_policy.py")))
  assert kit.validate_manifest("lift_s1", info, actors, stage, gains)["phase"] == "train/s1/phase.pt"
  for key, value in (("phase_sha256", "wrong"), ("reach_gain", .01), ("active", 0), ("max_action_error", .1)):
    with pytest.raises(ValueError, match="manifest"):
      kit.validate_manifest("lift_s1", dict(info, **{key: value}), actors, stage, gains)
  table = json.loads((review/"calibration.json").read_bytes())
  with pytest.raises(ValueError, match="selection"):
    kit.validate_calibration(table, dict(gains, reach_gain=calibration.REACHES[1]))
