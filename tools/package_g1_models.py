"""Build a relocatable, read-only copy of three matched 997D G1 policies.

Run python -m tools.package_g1_models --help from the project root.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import re
import shutil
import tempfile
import zipfile

from tools import g1_showcase_policy as policy

sha = policy.sha
HERE = Path(__file__).resolve().parent


def dump(path, data):
  path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                  encoding="utf-8", newline="\n")


def copy(src, dst, expected=None):
  if not src.is_file() or not src.stat().st_size:
    raise ValueError(f"Missing or empty source {src.name}")
  shutil.copyfile(src, dst)
  actual = sha(dst)
  if actual != (expected or sha(src)):
    raise ValueError(f"Hash mismatch for {src.name}")
  if dst.suffix == ".pt":
    # Check archive integrity without unpickling the native training weights.
    with zipfile.ZipFile(dst) as archive:
      if archive.testzip() or not any(name.endswith("/data.pkl") for name in archive.namelist()):
        raise ValueError(f"Invalid PyTorch archive {dst.name}")
  return actual


def training(src, dest, name, initial_hash, actors):
  path = src / "training_scan.json"
  config = json.loads(path.read_bytes())
  if (config["robust_perception"] is not (name == "robust") or config["iters"] != 64
      or config["initial_actor_sha256"] != initial_hash):
    raise ValueError(f"Incompatible training setup for {name}")
  config["init_perceptive"] = "../initial"
  dump(dest / "training_scan.json", config)
  copy(src / "updates.jsonl", dest / "updates.jsonl")
  records = [json.loads(s) for s in (dest / "updates.jsonl").read_text(encoding="utf-8").splitlines()]
  if [row["update"] for row in records] != list(range(1, 65)):
    raise ValueError("Expected 64 consecutive training updates")
  json.dumps(records, allow_nan=False)
  stages = {}
  for step in (16, 32, 48):
    file = f"actor_{step:04d}.pt"
    digest = copy(src / file, dest / file)
    stages[str(step)] = actors[digest] = f"{name}/{file}"
  stages["64"] = f"{name}/actor_perceptive.pt"
  copy(src / "critic_perceptive.pt", dest / "critic_perceptive.pt")
  return dict(actors=stages, critic=f"{name}/critic_perceptive.pt", updates=f"{name}/updates.jsonl",
              training_scan=f"{name}/training_scan.json", source_training_scan_sha256=sha(path))


def scores(src, dest):
  copy(src / "report.json", dest / "report.json")
  report = json.loads((dest / "report.json").read_bytes())
  copy(src / "scores.csv", dest / "scores.csv", report["scores_sha256"])
  with (dest / "scores.csv").open(encoding="utf-8", newline="") as handle:
    rows = list(csv.DictReader(handle))
  profiles = [("clean", 51001), ("delay", 51001)] + [("occlusion", s) for s in (51001, 51007, 51023)]
  expected = {(m, i, "gap" if i else "flat", p, s)
              for m in policy.MODELS for i in range(6) for p, s in profiles}
  for r in rows:
    key = r["model"], int(r["course"]), r["scene"], r["profile"], int(r["seed"])
    if key not in expected:
      raise ValueError(f"Unexpected or duplicate trial {key}")
    expected.remove(key)
    model, course, scene, profile, seed = key
    if sha(src / f"{course}_{model}_{scene}_{profile}_{seed}.csv") != r["csv_sha256"]:
      raise ValueError(f"Changed reference trajectory {key}")
  if expected:
    raise ValueError("Incomplete evaluation")
  for model in policy.MODELS:
    for scene in ("gap", "flat"):
      subset = [r for r in rows if (r["model"], r["scene"]) == (model, scene)]
      counts = {k: sum(int(r[k]) for r in subset) for k in ("passed", "clean", "fall", "completed", "wall", "stop")}
      if dict(count=len(subset), **counts) != report["stats"][f"{model}_{scene}"]:
        raise ValueError("Evaluation counts do not match the source report")
  return report


def native_scores(src, dst, actors):
  data = json.loads(src.read_bytes())
  # Original keys are machine-specific paths. Match by content, never by basename.
  entries = list(data["models"].values())
  mapped = {actors[m["sha256"]]: m for m in entries}
  if len(mapped) != len(entries) or len(entries) != (3 if dst.stem == "holdout" else 6):
    raise ValueError("Unexpected native evaluation model set")
  for mode in policy.MODELS:
    if f"{mode}/actor_perceptive.pt" not in mapped:
      raise ValueError(f"Missing final actor for {mode}")
  for group in mapped.values():
    for name in ("clean", "degraded"):
      block = group[name]
      episodes = block["episodes"]
      if len(episodes) != 128 or any(sum(e[k] for e in episodes) != block["summary"][k]
                                     for k in ("survived", "completed")):
        raise ValueError("Inconsistent evaluation episode count")
  data["models"] = mapped
  dump(dst, data)
  return {"path": f"evaluation/{dst.name}", "source_sha256": sha(src)}


def assemble(root, initial_actor, control, robust, evaluation, dev, holdout):
  dest = root / "evaluation"
  dest.mkdir()
  report = scores(evaluation, dest)
  index = {"schema": 1, "models": {}, "evaluation": {"scores": "evaluation/scores.csv",
           "report": "evaluation/report.json"}, "entrypoint": "policy.py", "checksum_file": "SHA256SUMS"}
  actors = {}
  initial_hash = report["models"]["initial"]["checkpoint_sha256"]
  for mode, actor in (("initial", initial_actor), ("control", control / "actor_perceptive.pt"),
                      ("robust", robust / "actor_perceptive.pt")):
    source, folder = evaluation / mode, root / mode
    folder.mkdir()
    copy(source / "manifest.json", folder / "manifest.json")
    manifest = json.loads((folder / "manifest.json").read_bytes())
    export = manifest["models"]["perceptive"]
    if (export != report["models"][mode] or export["input_dim"] != 997
        or not manifest["control_metadata"]["full_precision"] or not manifest["checks"]
        or any(not 0 <= c["perceptive"]["actor_vs_ort_max_abs"] <= 1e-4 for c in manifest["checks"])):
      raise ValueError(f"Incompatible export for {mode}")
    copy(source / "perceptive.onnx", folder / "perceptive.onnx", export["sha256"])
    copy(evaluation / f"{mode}.txt", folder / "meta.txt")
    copy(actor, folder / "actor_perceptive.pt", export["checkpoint_sha256"])
    actors[export["checkpoint_sha256"]] = f"{mode}/actor_perceptive.pt"
    joints, values = policy.infer(folder / "perceptive.onnx", folder / "meta.txt", policy.sample())
    if index.setdefault("joint_names", joints) != joints:
      raise ValueError("Joint orders differ")
    entry = dict(onnx=f"{mode}/perceptive.onnx", meta=f"{mode}/meta.txt", manifest=f"{mode}/manifest.json",
                 sha256=export["sha256"], actor=actors[export["checkpoint_sha256"]],
                 actor_sha256=export["checkpoint_sha256"], sample_action=values.tolist())
    if mode != "initial":
      entry.update(training(actor.parent, folder, mode, initial_hash, actors))
    index["models"][mode] = entry
  if len(actors) != 9:
    raise ValueError("Expected nine distinct actor checkpoints")
  for tag, src in (("dev", dev), ("holdout", holdout)):
    index["evaluation"][tag] = native_scores(src, dest / f"{tag}.json", actors)
  dump(root / "index.json", index)
  copy(HERE / "g1_showcase_policy.py", root / "policy.py")
  copy(HERE / "G1_PACKAGE.md", root / "README.md")
  files = sorted(p for p in root.rglob("*") if p.is_file())
  for p in files:
    if re.search(rb"/(?:home|mnt|tmp|Users)/|[A-Za-z]:[\\/]+Users[\\/]", p.read_bytes()):
      raise ValueError(f"Machine-specific path in {p.name}")
  (root / "SHA256SUMS").write_text("".join(f"{sha(p)}  {p.relative_to(root).as_posix()}\n" for p in files),
                                   encoding="utf-8", newline="\n")
  policy.verify(root)
  policy.predict(root=root)


def package(output_dir, **sources):
  if output_dir.exists() or output_dir.is_symlink():
    raise FileExistsError(f"Refusing to overwrite {output_dir}")
  output_dir.parent.mkdir(exist_ok=True, parents=True)
  with tempfile.TemporaryDirectory(dir=output_dir.parent) as tmp:
    stage = Path(tmp) / "models"
    stage.mkdir()
    assemble(stage, **sources)
    if output_dir.exists() or output_dir.is_symlink():
      raise FileExistsError(output_dir)
    stage.rename(output_dir)
  print(f"Verified package {output_dir}  SHA256SUMS digest {sha(output_dir / 'SHA256SUMS')}")


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--initial-actor", type=Path, required=True)
  parser.add_argument("--control", type=Path, default=Path("runs/perceptive_control_1213"))
  parser.add_argument("--robust", type=Path, default=Path("runs/perceptive_robust_1213"))
  parser.add_argument("--evaluation", type=Path, default=Path("runs/g1_next/learned_final"))
  parser.add_argument("--dev", type=Path, default=Path("runs/perceptive_dev_1213.json"))
  parser.add_argument("--holdout", type=Path, default=Path("runs/perceptive_holdout_1213.json"))
  parser.add_argument("--output-dir", type=Path, default=Path("runs/g1_showcase/models"))
  package(**vars(parser.parse_args()))
