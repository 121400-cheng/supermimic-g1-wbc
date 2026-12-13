"""Portable ZIP contracts with tiny substitute files."""
import json
from zipfile import ZIP_DEFLATED, ZipFile

import pytest

from tools import package_showcase as pack


@pytest.fixture
def inputs(tmp_path):
  root, tools = tmp_path / "showcase", tmp_path / "tools"
  models, verified = root / "models", root / "verified"
  for folder, files in ((root / "demo", pack.DEMO), (models, pack.MODEL_FILES),
                        (verified, pack.VERIFIED), (tools, pack.SCRIPTS)):
    for name in files:
      path = folder / name
      path.parent.mkdir(parents=True, exist_ok=True)
      path.write_bytes(name.encode())
  entries, exports, clips = {}, {}, {}
  for mode in set(pack.CLIPS.values()):
    file = f"{mode}/perceptive.onnx"
    model, actor = pack.sha(models / file), pack.sha(models / mode / "actor_perceptive.pt")
    entries[mode] = dict(onnx=file, sha256=model, actor_sha256=actor)
    exports[mode] = dict(sha256=model, checkpoint_sha256=actor)
    (models / mode / "manifest.json").write_text(json.dumps({"models": {"perceptive": exports[mode]}}))
  (models / "index.json").write_text(json.dumps(dict(models=entries)))
  (models / "evaluation/report.json").write_text(json.dumps(dict(
      models=exports, scores_sha256=pack.sha(models / "evaluation/scores.csv"))))
  (models / "SHA256SUMS").write_text(pack.sums({k: pack.sha(models / k) for k in pack.MODEL_FILES}))
  for key, mode in pack.CLIPS.items():
    scene = key.split("_")[0]
    clips[key] = dict(scene=scene, policy=mode, policy_sha256=entries[mode]["sha256"],
                      trace_sha256=pack.sha(verified / f"{key}.npz"),
                      mjb_sha256=pack.sha(verified / f"{scene}.mjb"))
  (verified / "index.json").write_text(json.dumps(dict(mujoco="4.0.1", physics_hz=500, clips=clips)))
  return root, tmp_path / "out", tools


def test_build_and_check(inputs):
  _, out, _ = inputs
  pack.run(*inputs)
  pack.run(*inputs, check_only=True)
  with ZipFile(out / "G1-Showcase.zip") as archive:
    assert set(archive.namelist()) == pack.DEMO and len(archive.namelist()) == 8
    assert all(r.compress_type == ZIP_DEFLATED for r in archive.infolist())
  with ZipFile(out / "G1-Training-Kit.zip") as archive:
    assert len(archive.namelist()) == 56
    assert "models/SHA256SUMS" in archive.namelist()
    assert "MuJoCo 4.0.1" in archive.read("README.md").decode()
  with pytest.raises(FileExistsError):
    pack.run(*inputs)
  (out / pack.ZIPS[0]).write_bytes(b"bad")
  with pytest.raises(ValueError, match="Archive checksum"):
    pack.run(*inputs, check_only=True)


@pytest.mark.parametrize("file", ["demo/extra.txt", "verified/extra.npz", "verified/gap.mjb",
                                  "verified/mask_0.npz", "models/control/perceptive.onnx", "models/stray.pt"])
def test_no_extra_or_changed_sources(inputs, file):
  root, out, _ = inputs
  (root / file).write_bytes(b"unexpected")
  with pytest.raises(ValueError):
    pack.run(*inputs)
  assert not out.exists()
