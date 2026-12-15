"""Create and smoke-test an offline G1 Relay two-actor experiment kit."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

import numpy as np
import onnx
import torch

from fusion_policy import filter_history
from tools import export_relay as export, run_relay as demo
from tools.archive_fusion import CASE, PROJECT, SOURCES
from tools.step_data import check

README = """# G1 Relay 离线策略回放

两个候选均使用等效仿真模型和历史仿真记录，尚无真机验证，不能直接上机。
回放程序只计算关节动作，不连接硬件。它检验已导出策略的输入、输出和回退，
不检验闭环通过率、硬件安全、目标板时延或异步调度。

## 使用

完整解压后进入该目录，执行 `python run_relay.py`。需 Python 3.10 或更新版本、
NumPy 和 ONNX Runtime CPU 版。可事先执行 `python -m pip install numpy onnxruntime`。
推理可断网执行，无须项目仓库、PyTorch、MuJoCo 或训练权重。
程序先核验 SHA256SUMS 和模型元数据，再为每个种子输出一行结果。全部通过时末行以 PASS 开头。

## 模型与数据

models/relay_s1 和 models/relay_s2 分别包含实际条件旁路版 perceptive.onnx、原始 manifest.json
和回放样本 example.npz。未打包无条件对照图。两个模型启用接触切换、风险控制和力矩约束。
参考动作来自历史 Step 默认策略的 gap215_offset105_v80_combined 轨迹上重新计算的各策略输出。
每个样本使用 4 帧预热和随后的 60 帧，对应原始序列的第 73 至 136 帧，扫描无额外延迟。

输入 obs 是 [1,999] 的 float32。每行 packet 的前 930 项为分组的十帧历史，随后是四项指令、
7×9 原始扫描和相对骨盆的近远两条沟沿，单位 m。输出 actions 是 [1,29] 的 float32。
关节顺序和缩放比例在 ONNX 元数据中。fusion_policy.py 和 edge_history.hpp 为两套前端参考。
每个新回合清空沟沿历史，在 50 Hz 采样时每拍更新一次。

## 输出验证

- max_edge_error_m 为预热重建沟沿和原始完整历史的最大绝对差，容差 1e-6 m。
- ordered 是有序沟沿帧数，active 和 changed_vs_horizon 分别按动作相对 Base 和 Horizon
  的最大绝对变化超过 1e-4 计数。peak_target_change_rad 为相对 Base 的最大关节目标变化。
- max_action_error 对照 PyTorch Relay，max_fallback_error 对照 Base。绝对容差均为 1e-4。
  缺失、倒序或相等的沟沿会触发条件旁路。有序但与扫描不符的远端沟沿由策略内部回退。
  每个种子注入四种异常共 240 次。程序要求四种回退在本机逐值相同，检查自然回退，
  再确认恢复有序输入后输出保持一致。
"""


@torch.inference_mode()
def example(root, review, data, folder, seed):
    path = data / ("default_" + seed) / (CASE + ".npz")
    check(path, SOURCES[seed])
    with np.load(path, allow_pickle=False) as d:
        obs, now = d["obs"], d["tick"] * 2000
    first = 72
    start = first + demo.WARMUP
    stop = start + demo.FRAMES
    edges = filter_history(obs[:, 934:], obs[:, 930], now, now)[start:stop]
    packet = np.column_stack((obs[start:stop], edges))
    actor = "relay_"+seed
    branch = folder/"perceptive.onnx"
    direct = root/"models"/actor/"direct.onnx"
    controller, provenance = export.head("relay", seed, review)
    manifest = json.loads((folder/"manifest.json").read_bytes())
    if any(provenance[k] != manifest[k] for k in demo.PROVENANCE):
        raise ValueError("Stale Relay model or calibration")
    check(branch, manifest["sha256"])
    check(direct, manifest["direct_sha256"])
    if onnx.load(branch).graph.node[-1].op_type != "If":
        raise ValueError("Missing conditional dispatch")
    old = export.source_docs()[0]
    horizon_file = export.model_path(root, old, "horizon_"+seed)
    check(horizon_file, provenance["reference_sha256"])
    base_file = export.previous.model_path("base_"+seed)
    check(base_file, provenance["base_sha256"])
    base = export.predict(export.session(base_file), obs[start:stop])
    horizon = export.predict(export.session(horizon_file), packet)
    reference = controller(torch.from_numpy(packet), torch.from_numpy(base)).numpy()
    actual = export.predict(export.session(branch), packet)
    if not np.array_equal(actual, export.predict(export.session(direct), packet)):
        raise ValueError("Conditional dispatch changed an action")
    demo.error("Relay controller", actual, reference)
    np.savez_compressed(folder/"example.npz", warmup=obs[first:start], packet=packet, now_us=now[first:stop],
                        base=base, horizon=horizon, relay=reference)


def collect(root, review, data, stage):
    for actor in demo.ACTORS:
        folder = stage / "models" / actor
        folder.mkdir(parents=True)
        for file in ("manifest.json", "perceptive.onnx"):
            shutil.copyfile(root / "models" / actor / file, folder / file)
        example(root, review, data, folder, actor[-2:])
    for file in (PROJECT / "tools/run_relay.py", PROJECT / "cpp_deploy/include/edge_history.hpp",
                 PROJECT / "fusion_policy.py"):
        shutil.copyfile(file, stage / file.name)
    (stage / "README.md").write_text(README, encoding="utf-8", newline="\n")
    sums = "".join(f"{demo.sha(stage / name)}  {name}\n" for name in sorted(demo.PAYLOAD))
    (stage / "SHA256SUMS").write_text(sums, encoding="utf-8", newline="\n")


def archive(root, review, data, output):
    sidecar = output.with_name(output.name + ".sha256")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as work:
        stage, temp = Path(work) / "stage", Path(work) / "staged.zip"
        collect(root, review, data, stage)
        names = sorted(demo.PAYLOAD | {"SHA256SUMS"})
        with ZipFile(temp, "x") as bundle:
            for name in names:
                info = ZipInfo(name)
                info.create_system = 3
                info.external_attr = 0o100644 << 16
                bundle.writestr(info, (stage / name).read_bytes(), ZIP_DEFLATED, compresslevel=6)
        with tempfile.TemporaryDirectory() as clean, ZipFile(temp) as bundle:
            if bundle.namelist() != names:
                raise ValueError("Archive inventory changed")
            bundle.extractall(clean)
            subprocess.run([sys.executable, "-I", "-B", "run_relay.py"], cwd=clean, check=True)
        digest = demo.sha(temp)
        check_line = f"{digest}  {output.name}\n".encode()
        if output.exists() or sidecar.exists():
            if (not output.is_file() or not sidecar.is_file() or demo.sha(output) != digest
                    or sidecar.read_bytes() != check_line):
                raise FileExistsError("Existing bundle differs, select another --output")
        else:
            temp.rename(output)
            sidecar.write_bytes(check_line)
    print(f"Verified {output}  {digest}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=export.ROOT)
    parser.add_argument("--review", type=Path, default=export.REVIEW)
    parser.add_argument("--data", type=Path, default=Path("runs/g1_step/data"))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    archive(args.root, args.review, args.data, args.output or args.root / "G1-Relay.zip")
