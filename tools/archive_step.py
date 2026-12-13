"""Build a portable, CPU-checked G1 Step archive after all 330 native trials have been replayed."""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from tools import archive_ascent as ar, eval_step as ev
from tools.servo_stress import require

MATRIX = "6437ac1f935ae3c6e70f2054273324c94a4837373f7122a8d284adf7a2e75396"
REVIEW = ("fit.json", "calibration.json", "summary.json", "decision.json", "noise.json", "replay.json", "targets.json")
README = """# G1 Step 离线试验包

解压到新目录后运行 python smoke.py --verify，使用 Python 标准库核对文件 SHA-256。
安装 NumPy 和 ONNX Runtime 后，运行 python smoke.py，逐个检查六个模型在 CPU 上的输出。
用 python smoke.py --model step_s1 --input obs.npy 可读取一行有限的 float32 [1,997] 观测。
输入顺序为 930 维历史、4 维指令、63 维地形扫描，输出为 29 维原始动作。
另装 PyTorch 后运行 python phase_smoke.py，检查两个相位网络并重算模拟扫描的动作修正。

base 为上轮默认策略，lift 加入相位抬脚，step 进一步修正预期落点。
下标 s1、s2 用于同组比较。train/s1 和 train/s2 分别保存相位网络、训练参数与优化器状态。
相位预测时距为 100 ms，按每只脚输出当前及未来的两个坐标和承重概率。
继续训练还需要原数据、训练脚本及匹配的运行环境。

test 保存 6 个模型各 55 场的冻结矩阵、评分及 C++ 逐场复跑记录。每个模型有 39 场回归和
16 场新留出。报告中的原始路径供追溯，解压后使用 index.json 中的相对路径。
review 另存校准、留出重放、感知退化、落点事件表和评分表。review/decision.json 记录结论。
若包含 review/index.html，可离线逐帧查看三组双沟脚位。demo 目录提供同场仿真回放。
原始逐拍 CSV、伺服报告、场景与 C++ 构建留在原评估环境。
本包仅供离线验证，所有试验均为仿真。单帧推理不代表完整闭环复现或真实设备安全验证。
"""

PHASE_SMOKE = '''"""Reconstruct each wrapped ONNX action from the base ONNX and the phase checkpoint on CPU."""
import json
import numpy as np
import onnxruntime as ort
import torch
from smoke import ROOT, verify
from step_policy import PhaseModel, corrections, leg_delta


@torch.inference_mode()
def main():
  verify()
  torch.set_num_threads(1)
  options = ort.SessionOptions()
  options.intra_op_num_threads = options.inter_op_num_threads = 1
  models = json.loads((ROOT / "index.json").read_bytes())["models"]
  for label in ("s1", "s2"):
    state = torch.load(ROOT / "train" / label / "phase.pt", map_location="cpu", weights_only=True)
    phase = PhaseModel().eval()
    phase.load_state_dict(state["model"])
    sessions = {arm: ort.InferenceSession(str(ROOT / models[f"{arm}_{label}"]["onnx"]), options,
                                         providers=["CPUExecutionProvider"])
                for arm in ("base", "lift", "step")}
    meta = sessions["base"].get_modelmeta().custom_metadata_map
    for arm in ("lift", "step"):
      item = models[f"{arm}_{label}"]
      manifest = json.loads((ROOT / item["manifest"]).read_bytes())
      embedded = sessions[arm].get_modelmeta().custom_metadata_map
      keys = ("name", "lift_gain", "reach_gain", "base_sha256", "phase_sha256", "policy_sha256")
      if any(embedded.get("step_"+k) != str(manifest[k]) for k in keys):
        raise ValueError(f"Mismatch between ONNX metadata and manifest for {arm}_{label}")
    scale = np.array(meta["action_scale"].split(","), dtype=np.float32)
    if scale.shape != (29,) or not np.isfinite(scale).all() or not (scale > 0).all():
      raise ValueError("Invalid joint scales")
    errors = {"lift": 0., "step": 0.}
    for column in (None, 1, 2, 3, 4):
      obs = torch.zeros(1, 997)
      obs[0, 2:30:3] = -1
      obs[0, 930] = .8
      obs[0, 933] = .73
      if column is not None:
        obs[0, 934:].reshape(7, 9)[:, column:column+2] = -.6
      estimate = phase(obs)
      if estimate.shape != (1, 2, 6) or not torch.isfinite(estimate).all():
        raise ValueError("Invalid phase estimate")
      inputs = {"obs": obs.numpy()}
      base, = sessions["base"].run(["actions"], inputs)
      for arm in errors:
        item = models[f"{arm}_{label}"]
        _, lift, reach = corrections(estimate, obs[:, 934:], obs[:, 930:934], item["lift_gain"], item["reach_gain"])
        expected = base + leg_delta(lift, reach).numpy() / scale
        actual, = sessions[arm].run(["actions"], inputs)
        if not np.isfinite(actual).all() or not np.allclose(expected, actual, atol=1e-4, rtol=0):
          raise ValueError(f"Phase and exported action disagree for {arm}_{label}")
        errors[arm] = max(errors[arm], float(np.max(np.abs(actual - expected))))
    print(label, "max absolute action error", errors)


if __name__ == "__main__":
  main()
'''


def record(src, dst):
  """Preserve original JSON bytes so the linked audit remains verifiable."""
  shutil.copyfile(src, dst)
  value = json.loads(dst.read_bytes())
  json.dumps(value, allow_nan=False)
  return value


def evaluation(root, dest):
  dest.mkdir()
  doc = record(root/"eval/matrix.json", dest/"matrix.json")
  report = record(root/"eval/summary.json", dest/"summary.json")
  proof = record(root/"audit.json", dest/"audit.json")
  actors, rows, cases = report["models"], report["episodes"], doc["protocol"]["cases"]
  require(report["complete"] and proof["native_regenerated"] is True and
          proof["episodes"] == len(rows) == 330 and proof["ticks"] == sum(r["ticks"] for r in rows)
          and proof["regression_matches"] == report["regression_matches"] == 78
          and len(proof["actors"]) == 6 and set(proof["actors"]) == set(actors) == ev.ACTORS
          and proof["summary_sha256"] == ar.sha(dest/"summary.json")
          and proof["matrix_sha256"] == report["matrix_sha256"] == ar.sha(dest/"matrix.json") == MATRIX
          and len({a["meta_sha256"] for a in actors.values()}) == 1 and cases == ev.matrix(),
          "Missing or inconsistent full native audit")
  ev.stride.old.audit.check_order(rows, actors, cases)
  lookup = {c["case"]: c for c in cases}
  for r in rows:
    case = lookup[r["case"]]
    require(all(r[k] == v for k, v in case.items()), "Changed evaluation case")
    if r["actor"] in ev.BASES and case["split"] == "regression":
      require(all(r[k] == r["prior_"+k] for k in ("csv_sha256", "servo_sha256")), "Baseline mismatch")
  require(ev.aggregate(rows, cases) == (report["stats"], report["paired"]), "Incorrect grouped results")
  return actors, proof


def validate_phase(path, pair, fit):
  import torch
  from step_policy import HORIZON_MS, LOAD_N, PhaseModel
  from tools.train_step import BATCH, EPOCHS, SEEDS
  data, summary = fit["data"], fit["models"][pair]
  require(summary["sha256"] == ar.sha(path), f"Phase checkpoint changed for {pair}")
  state = torch.load(path, map_location="cpu", weights_only=True)
  recipe = dict(seed=SEEDS[pair], index_sha256=data["index_sha256"], batch=BATCH,
                horizon_ms=HORIZON_MS, load_n=LOAD_N, version=1)
  epoch, history = state["epoch"], state["history"]
  require(recipe == state["recipe"] == summary["recipe"] and epoch == summary["epoch"] == EPOCHS
          and [r["epoch"] for r in history] == list(range(1, epoch+1)) and history[-1] == summary["last"],
          f"Inconsistent phase recipe or training history for {pair}")
  json.dumps(history, allow_nan=False)
  net = PhaseModel()
  net.load_state_dict(state["model"], strict=True)
  opt = state["optimizer"]["state"]
  steps = math.ceil(data["counts"]["regression"]["frames"]/BATCH)*epoch
  require(all(torch.isfinite(v).all() for v in state["model"].values()) and (net.spread > 0).all()
          and len(opt) == len(list(net.parameters())) and steps > 0 and
          all(float(s["step"]) == steps and all(torch.isfinite(v).all() for v in s.values()
                                              if torch.is_tensor(v)) for s in opt.values()), "Invalid phase state")
  torch.Generator().set_state(state["rng"])
  return dict(path=f"train/{pair}/phase.pt", sha256=summary["sha256"], epoch=epoch, recipe=recipe)


def validate_manifest(name, manifest, actors, phase, gains):
  pair = name[-2:]
  reach = 0. if name.startswith("lift_") else gains["reach_gain"]
  require(manifest["name"] == name and manifest["phase_sha256"] == phase["sha256"] == gains["predictors"][pair]
          and manifest["policy_sha256"] == ar.sha(Path(__file__).resolve().parents[1]/"step_policy.py")
          and 0 < manifest["active"] < manifest["checked"]
          and manifest["base_sha256"] == actors["base_"+pair]["sha256"]
          and manifest["onnx_sha256"] == actors[name]["sha256"]
          and manifest["lift_gain"] == gains["lift_gain"] and manifest["reach_gain"] == reach
          and 0 <= manifest["max_action_error"] <= 1e-4, f"Invalid model manifest for {name}")
  return dict(phase=phase["path"], lift_gain=gains["lift_gain"], reach_gain=reach,
              manifest=f"models/{name}/manifest.json")


def validate_calibration(report, gains):
  from tools.calibrate_step import LIFTS, REACHES, rank, totals
  require(report["matrix_sha256"] == ev.SOURCE_MATRIX and report["profile"] == "fixed" and
          report["split"] == "regression", "Unexpected calibration source")
  for stage, candidates in (("lift", LIFTS), ("reach", REACHES)):
    trials = report[stage]
    require(tuple(t["gain"] for t in trials) == candidates
            and all(totals(t["rows"]) == t["totals"] for t in trials)
            and max(trials, key=rank)["gain"] == gains[stage+"_gain"], "Inconsistent gain selection")


def collect(root, source, review, stage):
  actors, proof = evaluation(root, stage/"test")
  reports = stage/"review"
  reports.mkdir()
  data = {key: record(review/key, reports/key) for key in REVIEW}
  for key in ("scores.csv", "targets.csv"):
    shutil.copyfile(review/key, reports/key)
  if (review/"response.json").exists():
    response = record(review/"response.json", reports/"response.json")
    shutil.copyfile(review/"response.csv", reports/"response.csv")
    require(response["summary_sha256"] == proof["summary_sha256"] and
            response["csv_sha256"] == ar.sha(reports/"response.csv") and
            response["replay_sha256"] == ar.sha(reports/"replay.json"), "Changed paired response")
  if (review/"index.html").exists():
    shutil.copyfile(review/"index.html", reports/"index.html")
    page = (reports/"index.html").read_text(encoding="utf-8")
    require(proof["summary_sha256"] in page and data["noise.json"]["summary_sha256"] in page,
            "Different trajectory inspector source")
  demo = root/"demo"
  if (demo/"manifest.json").exists():
    (stage/"demo").mkdir()
    film = record(demo/"manifest.json",stage/"demo/manifest.json")
    require(film["summary_sha256"] == proof["summary_sha256"],"Different film source")
    for item in ("comparison.mp4","comparison.gif"):
      shutil.copyfile(demo/item,stage/"demo"/item)
      require(ar.sha(stage/"demo"/item) == film["files"][item], "Corrupt demo")
  decision, fit = data["decision.json"], data["fit.json"]
  require(decision["promote"] is False and decision["summary_sha256"] == proof["summary_sha256"]
          and decision["audit_sha256"] == ar.sha(stage/"test/audit.json"), "Invalid decision or audit link")
  linked = {k: ar.sha(reports/k) for k in (*REVIEW, "scores.csv") if k != "decision.json"}
  require(decision["sha256"] == linked and data["summary.json"]["scores_sha256"] == linked["scores.csv"]
          and data["summary.json"]["audit"] == proof, "Changed decision inputs")
  gains = record(root/"gains.json", stage/"gains.json")
  require(gains["calibration_sha256"] == ar.sha(reports/"calibration.json") and
          0 <= gains["lift_gain"] <= .14 and 0 <= gains["reach_gain"] <= .07, "Invalid gain calibration")
  validate_calibration(data["calibration.json"], gains)
  replay, stress, targets = (data[k] for k in ("replay.json", "noise.json", "targets.json"))
  require(replay["summary_sha256"] == proof["summary_sha256"] == stress["reference_summary_sha256"]
          == targets["summary_sha256"] and replay["matrix_sha256"] == stress["matrix_sha256"] == MATRIX
          and replay["overall"]["episodes"] == 64 and stress["replay_matches"] == 48
          and stress["gains"] == gains == data["summary.json"]["gains"]
          and stress["models"] == {k: v["sha256"] for k, v in actors.items()}
          and targets["replay_sha256"] == linked["replay.json"]
          and targets["events_sha256"] == ar.sha(reports/"targets.csv"), "Stale replay, noise or target record")
  models, phases = {}, {}
  for pair in ("s1", "s2"):
    phase = Path("train")/pair/"phase.pt"
    (stage/phase.parent).mkdir(parents=True)
    shutil.copyfile(root/phase, stage/phase)
    phases[pair] = validate_phase(stage/phase, pair, fit)
    for arm in ("base", "lift", "step"):
      name = f"{arm}_{pair}"
      src = (source/"models"/f"control_{pair}" if arm == "base" else root/"models"/name)
      model, meta = Path("models")/name/"perceptive.onnx", Path("test")/name/"meta.txt"
      (stage/model.parent).mkdir(parents=True)
      (stage/meta.parent).mkdir()
      shutil.copyfile(src/model.name, stage/model)
      shutil.copyfile(root/"eval"/name/"meta.txt", stage/meta)
      digest = ar.sha(stage/model)
      require(digest == actors[name]["sha256"] and ar.sha(stage/meta) == actors[name]["meta_sha256"],
              f"Unmatched ONNX or metadata for {name}")
      entry = dict(onnx=model.as_posix(), meta=meta.as_posix(), sha256=digest)
      if arm != "base":
        manifest = record(src/"manifest.json", stage/model.parent/"manifest.json")
        entry.update(validate_manifest(name, manifest, actors, phases[pair], gains))
      models[name] = entry
  ar.dump(stage/"index.json", dict(schema=1, models=models, phases=phases, audit=proof, promote=False))
  shutil.copyfile(Path(__file__).resolve().parents[1]/"step_policy.py", stage/"step_policy.py")
  for name, text in (("README.md", README), ("smoke.py", ar.SMOKE), ("phase_smoke.py", PHASE_SMOKE)):
    (stage/name).write_text(text, encoding="utf-8", newline="\n")


def archive(root, source, review, output):
  sidecar = output.with_name(output.name+".sha256")
  if any(p.exists() or p.is_symlink() for p in (output, sidecar)):
    raise FileExistsError("Select an unused output filename")
  output.parent.mkdir(parents=True, exist_ok=True)
  with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
    stage, path = Path(tmp)/"kit", Path(tmp)/"bundle.zip"
    stage.mkdir()
    collect(root, source, review, stage)
    files = {p.relative_to(stage).as_posix(): ar.sha(p) for p in sorted(stage.rglob("*")) if p.is_file()}
    (stage/"SHA256SUMS").write_text("".join(f"{v}  {k}\n" for k, v in files.items()), encoding="utf-8", newline="\n")
    files["SHA256SUMS"] = ar.sha(stage/"SHA256SUMS")
    for tool in ("smoke.py", "phase_smoke.py"):
      result = subprocess.run([sys.executable, "-B", stage/tool], check=True, text=True, stdout=subprocess.PIPE)
      print(result.stdout if tool == "phase_smoke.py" else result.stdout.splitlines()[0], flush=True)
    with ZipFile(path, "x") as bundle:
      for key in files:
        bundle.writestr(ZipInfo(key), (stage/key).read_bytes(), compress_type=ZIP_DEFLATED, compresslevel=3)
    with ZipFile(path) as bundle:
      require(bundle.namelist() == list(files), "Archive inventory changed")
      for key, expected in files.items():
        with bundle.open(key) as stream:
          require(ar.digest(stream) == expected, f"Corrupt archive entry {key}")
    digest = ar.sha(path)
    path.rename(output)
    with sidecar.open("x", encoding="utf-8", newline="\n") as f:
      f.write(f"{digest}  {output.name}\n")
  print("Verified", output, digest)


if __name__ == "__main__":
  os.environ["CUDA_VISIBLE_DEVICES"] = ""
  import torch
  torch.set_num_threads(1)
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument("--root", type=Path, default=Path("runs/g1_step"))
  p.add_argument("--source", type=Path, default=Path("runs/g1_foothold"))
  p.add_argument("--review", type=Path, default=Path("review/g1-step"))
  p.add_argument("--output", type=Path)
  args = p.parse_args()
  archive(args.root, args.source, args.review, args.output or args.root/"G1-Step.zip")
