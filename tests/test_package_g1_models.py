"""Portable G1 bundle tests with tiny synthetic fixtures, no original runs needed."""
import csv
import json
import shutil
import subprocess
import sys
import zipfile

import numpy as np
import pytest

from tools import g1_showcase_policy as policy
from tools import package_g1_models as pack


def weights(path):
  with zipfile.ZipFile(path, "w") as archive:
    archive.writestr("archive/data.pkl", path.parent.name + "/" + path.name)
  return policy.sha(path)


@pytest.fixture
def sources(tmp_path):
  evaluation = tmp_path / "eval"
  evaluation.mkdir()
  args = {"evaluation": evaluation}
  exports, actors, stats = {}, {}, {}
  csv_path = evaluation / "scores.csv"
  with csv_path.open("w", newline="", encoding="utf-8") as stream:
    writer = csv.writer(stream)
    writer.writerow("model course scene profile seed passed clean fall completed wall stop csv_sha256".split())
    for model in policy.MODELS:
      run = tmp_path / model
      run.mkdir()
      final = run / "actor_perceptive.pt"
      actors[model] = weights(final)
      if model == "initial":
        args["initial_actor"] = final
      else:
        args[model] = run
        for k in (16, 32, 48):
          actors[f"{model}_{k}"] = weights(run / f"actor_{k:04d}.pt")
        weights(run / "critic_perceptive.pt")
        pack.dump(run / "training_scan.json", dict(robust_perception=model == "robust", iters=64,
                  initial_actor_sha256=actors["initial"], init_perceptive="/home/private/actor"))
        (run / "updates.jsonl").write_text("".join(json.dumps({"update": k}) + "\n" for k in range(1, 65)))
      folder = evaluation / model
      folder.mkdir()
      graph = folder / "perceptive.onnx"
      graph.write_bytes(model.encode())
      (evaluation / f"{model}.txt").write_text("metadata")
      exports[model] = dict(input_dim=997, sha256=policy.sha(graph), checkpoint_sha256=actors[model])
      pack.dump(folder / "manifest.json", dict(models={"perceptive": exports[model]},
                control_metadata={"full_precision": True}, checks=[{"perceptive": {"actor_vs_ort_max_abs": 0}}]))
      for scene, n in (("flat", 5), ("gap", 25)):
        stats[f"{model}_{scene}"] = dict(count=n, passed=n, clean=n, fall=0, completed=n, wall=0, stop=0)
      for course in range(6):
        scene = "gap" if course else "flat"
        for profile, seed in (("clean", 51001), ("delay", 51001), ("occlusion", 51001),
                              ("occlusion", 51007), ("occlusion", 51023)):
          trace = evaluation / f"{course}_{model}_{scene}_{profile}_{seed}.csv"
          trace.write_text("record")
          writer.writerow([model, course, scene, profile, seed, 1, 1, 0, 1, 0, 0, policy.sha(trace)])
  pack.dump(evaluation / "report.json", dict(models=exports, scores_sha256=policy.sha(csv_path), stats=stats))
  condition = {"episodes": [{"completed": True, "survived": True}] * 128,
               "summary": {"completed": 128, "survived": 128}}
  for tag, names in (("dev", [*policy.MODELS, "robust_16", "robust_32", "robust_48"]),
                     ("holdout", policy.MODELS)):
    args[tag] = tmp_path / f"{tag}.json"
    pack.dump(args[tag], {"models": {f"/home/private/{k}": {"sha256": actors[k], "clean": condition,
                    "degraded": condition} for k in names}})
  return args


def test_moved_bundle_and_provenance(tmp_path, sources, monkeypatch):
  def infer(model, meta, obs):
    assert model.read_text() in policy.MODELS and meta.is_file()
    return [str(i) for i in range(29)], np.zeros(29, dtype=np.float32)
  monkeypatch.setattr(policy, "infer", infer)
  root = tmp_path / "bundle"
  pack.package(root, **sources)
  moved = tmp_path / "another folder" / "models"
  shutil.copytree(root, moved)
  result = subprocess.run([sys.executable, "-IS", moved / "policy.py", "--verify"], cwd=tmp_path,
                          check=True, capture_output=True, text=True)
  assert "SHA-256 OK" in result.stdout
  assert set(policy.predict(root=moved)["actions"]) == set(policy.MODELS)
  assert tuple(policy.predict("control", root=moved)["actions"]) == ("control",)
  index = policy.verify(moved)
  assert set(index["models"]["robust"]["actors"]) == {"16", "32", "48", "64"}
  for p in moved.rglob("*.json"):
    assert "/home/private" not in p.read_text(encoding="utf-8")
  assert "/home/private" in (sources["control"] / "training_scan.json").read_text()
  (moved / "control/actor_0032.pt").write_bytes(b"changed")
  with pytest.raises(ValueError, match="Checksum mismatch"):
    policy.verify(moved)
  (moved / "initial/perceptive.onnx").write_bytes(b"changed")
  with pytest.raises(ValueError, match="Checksum mismatch"):
    policy.predict("initial", root=moved)


def test_refuse_existing_dir_or_damaged_trace(tmp_path, sources):
  with pytest.raises(FileExistsError):
    pack.package(tmp_path, **sources)
  (sources["evaluation"] / "0_control_flat_clean_51001.csv").write_text("modified")
  target = tmp_path / "bundle"
  with pytest.raises(ValueError, match="Changed reference trajectory"):
    pack.package(target, **sources)
  assert not target.exists()


def test_missing_training_update_rejected(tmp_path, sources):
  dest = tmp_path / "out"
  dest.mkdir()
  (sources["control"] / "updates.jsonl").write_text('{"update": 1}\n')
  with pytest.raises(ValueError, match="64 consecutive"):
    pack.training(sources["control"], dest, "control", policy.sha(sources["initial_actor"]), {})


@pytest.mark.parametrize("bad", ["../outside", "/absolute", "C:/private", "a\\b", "a/../b"])
def test_no_external_checksum_paths(tmp_path, bad):
  (tmp_path / "SHA256SUMS").write_text("0" * 64 + "  " + bad + "\n")
  with pytest.raises(ValueError, match="Invalid checksum entry"):
    policy.checksums(tmp_path)


def test_input_contract(tmp_path):
  pytest.importorskip("onnxruntime")
  sample = policy.sample()
  assert sample.shape == (1, 997) and sample.dtype == np.float32
  assert np.all(sample[0, 934:].reshape(7, 9)[:, 4:6] == np.float32(-.60))
  for invalid in (sample[:, :934], sample.astype("f8"), sample * np.nan):
    with pytest.raises(ValueError, match="finite float32"):
      policy.infer(tmp_path / "missing.onnx", tmp_path / "missing.txt", invalid)
