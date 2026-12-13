"""Assemble and verify the two offline G1 archives with the standard library."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import tempfile
from zipfile import ZIP_DEFLATED, ZipFile

TOOLS = Path(__file__).resolve().parent
SOURCE = TOOLS.parent / "runs/g1_showcase"
ZIPS = ("G1-Showcase.zip", "G1-Training-Kit.zip")
DEMO = set("index.html g1.mp4 poster.jpg stride.gif stairs.gif crossing.gif training.gif scan.gif".split())
SCRIPTS = {"showcase_render.py", "showcase_media.py", "showcase.html"}
CLIPS = {"flat_robust": "robust", "stairs_robust": "robust", "mask_0": "initial", "mask_1": "initial",
         "gap_control": "control", "gap_initial": "initial", "gap_robust": "robust"}
VERIFIED = {"index.json"} | {k + ".npz" for k in CLIPS} | {k.split("_")[0] + ".mjb" for k in CLIPS}
MODEL_FILES = {"README.md", "index.json", "policy.py", "evaluation/report.json", "evaluation/scores.csv",
               "evaluation/dev.json", "evaluation/holdout.json"}
for mode in ("initial", "control", "robust"):
  MODEL_FILES.update(f"{mode}/{name}" for name in ("manifest.json", "perceptive.onnx", "meta.txt", "actor_perceptive.pt"))
  if mode != "initial":
    MODEL_FILES.update(f"{mode}/{name}" for name in ("actor_0016.pt", "actor_0032.pt", "actor_0048.pt",
                                                      "critic_perceptive.pt", "training_scan.json", "updates.jsonl"))

README = """# G1 离线展示与训练成果

先完整解压，再用浏览器打开 `demo/index.html`。也可直接播放 `demo/g1.mp4`。
所示为仿真轨迹，无法由此推断实机表现。

## 模型

在解压目录运行 `python models/policy.py --verify` 校验模型包。预装 NumPy 和
ONNX Runtime 后，运行 `python models/policy.py` 比较三组策略的离线样例动作。
详见 `models/README.md`。包中保留部分训练权重和评估数据，缺少训练环境与
优化器等状态，不能复现训练。

## 可选的重新渲染

`verified/index.json` 记录场景、轨迹和策略的哈希。以下命令只回放已录制的姿态。
渲染只支持 Linux EGL 环境，需使用对应版本的 MuJoCo @VERSION@、NumPy 和
Pillow。媒体合成需 NumPy、Pillow、imageio-ffmpeg、微软雅黑和 Consolas 字体。
在已配置 EGL 的 WSL 环境下，从解压目录运行以下命令。

```bash
python tools/showcase_render.py verified frames --jobs 3
python tools/showcase_media.py verified frames new_demo --fonts /mnt/c/Windows/Fonts
```

如字体存放在其他位置，调整 `--fonts` 指向字体目录。使用新的输出目录以保留原始展示。
"""


def digest(stream):
  h = hashlib.sha256()
  for block in iter(lambda: stream.read(1024 * 1024), b""):
    h.update(block)
  return h.hexdigest()


def sha(source):
  if isinstance(source, bytes):
    return hashlib.sha256(source).hexdigest()
  with source.open("rb") as stream:
    return digest(stream)


def sums(hashes):
  return "".join(f"{h}  {key}\n" for key, h in sorted(hashes.items()))


def exact(directory, names):
  paths = list(directory.rglob("*"))
  if directory.is_symlink() or any(p.is_symlink() for p in paths):
    raise ValueError(f"Unexpected link in {directory.name}")
  actual = {p.relative_to(directory).as_posix() for p in paths if not p.is_dir()}
  if actual != names:
    raise ValueError(f"Unexpected or missing {directory.name} files: {sorted(actual ^ names)}")


def validate(root):
  models, verified = root / "models", root / "verified"
  exact(models, MODEL_FILES | {"SHA256SUMS"})
  exact(verified, VERIFIED)
  hashes = {name: sha(models / name) for name in MODEL_FILES}
  if (models / "SHA256SUMS").read_text(encoding="utf-8") != sums(hashes):
    raise ValueError("Model checksum mismatch")
  policies = json.loads((models / "index.json").read_bytes())["models"]
  report = json.loads((models / "evaluation/report.json").read_bytes())
  if report["scores_sha256"] != hashes["evaluation/scores.csv"]:
    raise ValueError("Evaluation checksum mismatch")
  for name in set(CLIPS.values()):
    item = policies[name]
    export = json.loads((models / name / "manifest.json").read_bytes())["models"]["perceptive"]
    if (export != report["models"][name] or item["onnx"] != f"{name}/perceptive.onnx" or
        not hashes[item["onnx"]] == item["sha256"] == export["sha256"] or
        not hashes[f"{name}/actor_perceptive.pt"] == item["actor_sha256"] == export["checkpoint_sha256"]):
      raise ValueError(f"Model reference mismatch for {name}")
  data = json.loads((verified / "index.json").read_bytes())
  if data["physics_hz"] != 500 or data["clips"].keys() != CLIPS.keys():
    raise ValueError("Unexpected clip set or sample rate")
  for name, mode in CLIPS.items():
    clip = data["clips"][name]
    scene = name.split("_")[0]
    if (clip["policy"] != mode or clip["policy_sha256"] != policies[mode]["sha256"] or
        clip["scene"] != scene or clip["mjb_sha256"] != sha(verified / f"{scene}.mjb") or
        clip["trace_sha256"] != sha(verified / f"{name}.npz")):
      raise ValueError(f"Clip reference mismatch for {name}")
  return data["mujoco"]


def contents(root, tools):
  exact(root / "demo", DEMO)
  version = validate(root)
  demo = {name: root / "demo" / name for name in DEMO}
  kit = {"README.md": README.replace("@VERSION@", version).encode("utf-8")}
  for folder, names in (("demo", DEMO), ("models", MODEL_FILES | {"SHA256SUMS"}), ("verified", VERIFIED)):
    kit.update({f"{folder}/{key}": root / folder / key for key in names})
  kit.update({f"tools/{key}": tools / key for key in SCRIPTS})
  if any(not p.is_file() or p.is_symlink() or not p.stat().st_size for p in kit.values() if isinstance(p, Path)):
    raise ValueError("Empty, missing or linked source")
  return dict(zip(ZIPS, (demo, kit)))


def check(folder, archives):
  if (folder / "SHA256SUMS").read_text(encoding="utf-8") != sums({k: sha(folder / k) for k in ZIPS}):
    raise ValueError("Archive checksum mismatch")
  for filename, items in archives.items():
    with ZipFile(folder / filename) as bundle:
      if sorted(bundle.namelist()) != sorted(items):
        raise ValueError(f"Wrong files in {filename}")
      for key, source in items.items():
        with bundle.open(key) as stream:
          if digest(stream) != sha(source):
            raise ValueError(f"Changed ZIP entry {key}")


def run(root, out, tools=TOOLS, check_only=False):
  archives = contents(root, tools)
  if check_only:
    check(out, archives)
    return
  out.mkdir(parents=True, exist_ok=True)
  files = (*ZIPS, "SHA256SUMS")
  if any((out / key).exists() or (out / key).is_symlink() for key in files):
    raise FileExistsError("Select a fresh output directory or use --check")
  with tempfile.TemporaryDirectory(dir=out) as tmp:
    stage = Path(tmp)
    for filename, items in archives.items():
      with ZipFile(stage / filename, "x", ZIP_DEFLATED, compresslevel=3) as bundle:
        for key, source in sorted(items.items()):
          if isinstance(source, bytes):
            bundle.writestr(key, source)
          else:
            bundle.write(source, key)
    (stage / "SHA256SUMS").write_text(sums({k: sha(stage / k) for k in ZIPS}), encoding="utf-8", newline="\n")
    check(stage, archives)
    for key in files:
      (stage / key).rename(out / key)


if __name__ == "__main__":
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument("--root", type=Path, default=SOURCE)
  p.add_argument("--output-dir", type=Path)
  p.add_argument("--check", action="store_true", help="Compare both existing archives to the source files")
  args = p.parse_args()
  output = args.output_dir or args.root
  run(args.root, output, check_only=args.check)
  print("Verified", output)
  print((output / "SHA256SUMS").read_text(encoding="utf-8"))
