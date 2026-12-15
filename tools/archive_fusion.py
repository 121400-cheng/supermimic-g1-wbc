"""Package two Fusion policies and test their extracted offline example in an isolated Python process."""

from __future__ import annotations

import argparse
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import numpy as np

from fusion_policy import filter_history
from tools import run_fusion as demo

PROJECT = Path(__file__).resolve().parents[1]
CASE = "gap215_offset105_v80_combined"
SOURCES = {
    "s1": "12f5f09dc869e9802e1caa8849ec0ba08b82ec36e1242caaae6c6a1238dc1ad2",
    "s2": "fa97661e70b00d15e074936c4b162654968af591d89e0123fc44f4f3375513b6",
}

README = """# G1 Fusion 离线推理示例

本包用于仿真试验和回放。未在实体机器人上验证，不能直接上机。
程序只读取包内文件，不连接硬件，也不发送控制指令。

## 运行

解压后在本目录运行 `python run_fusion.py`。需要 Python 3.10 或更高版本，
以及 NumPy 和 ONNX Runtime 的 CPU 版。环境已有这两个库时可完全离线运行。
如需联网准备环境，可先执行 `python -m pip install numpy onnxruntime`。
程序先读取 SHA256SUMS 核对文件，再分别运行两个模型。成功时末行以 PASS 开头。
模型含相位网络，随附的 phase.pt 仅供追溯，运行时无需 PyTorch 或 MuJoCo。

## 如何看结果

每个模型使用旧仿真回归轨迹 gap215_offset105_v80_combined 中对应种子的
default 策略记录。取第 101 到 136 帧，前 4 帧预热边界历史，再核验 32 帧。
这些短片段用于核对推理接口，不能推断闭环通过率或真机成功率。

- active 统计相对基准动作发生修正的帧数。peak_target_change_rad 是最大关节目标改变量。
- natural_fallback 统计扫描无法给出有效沟沿时自然回退的帧数。
- changed_vs_step 统计相对单帧估计改变动作的帧数。两个动作计数都使用 1e-4 阈值。
- max_action_error 是融合、单帧和强制回退三组动作与保存参考值的最大绝对误差，
  上限为 1e-4。单帧与回退的参考值分别由原 Step 和基准 ONNX 计算。
- max_edge_error_m 为两侧沟沿相对参考值的最大误差，允许 1e-6 m。

## 模型接口

models/fusion_s1 和 models/fusion_s2 各含一个独立策略。输入 obs 为 float32 [1,999]。
前 930 项是 10 帧按观测项分组的历史，接着是 4 项指令和 7×9 原始高度图。
末两项是相对骨盆的近沿和远沿位置，单位 m。传入 (-9,-9) 强制回退。
输出 actions 为 float32 [1,29] 的策略动作。关节次序、默认位置和动作缩放见 ONNX 元数据。

example.npz 保存观测、微秒时钟、边界和三组参考动作。记录中的扫描无额外延时。
fusion_policy.py 负责 Python 边界估计，edge_history.hpp 给出对应 C++ 实现。
边界历史按 50 Hz 决策时刻更新，每回合清空。输入协议为 step-edge-v1。
"""


def example(models, data, folder, seed):
    archive = data / ("default_" + seed) / (CASE + ".npz")
    if demo.sha(archive) != SOURCES[seed]:
        raise ValueError(f"Changed regression sample: {archive}")
    with np.load(archive, allow_pickle=False) as d:
        obs, now = d["obs"], d["tick"] * 2000
    start = 100
    warm, end = start + demo.WARMUP, start + demo.WARMUP + demo.N
    # Reference edges use the full recording, independently of the truncated warmup.
    edges = filter_history(obs[:, 934:], obs[:, 930], now, now)[warm:end]
    model = demo.session(folder / "perceptive.onnx", 999)
    meta = model.get_modelmeta().custom_metadata_map
    outputs = {}
    for role, key in (("base", "step_base_sha256"), ("step", "fusion_source_sha256")):
        source = models / f"{role}_{seed}" / "perceptive.onnx"
        if demo.sha(source) != meta[key]:
            raise ValueError(f"Wrong reference actor: {source}")
        outputs[role] = demo.predict(demo.session(source, 997), obs[warm:end])
    outputs["fusion"] = demo.predict(model, np.column_stack((obs[warm:end], edges)))
    np.savez_compressed(folder / "example.npz", obs=obs[start:end], now_us=now[start:end],
                        edges=edges, **outputs)


def collect(root, data, stage):
    for actor in demo.ACTORS:
        dest = stage / "models" / actor
        dest.mkdir(parents=True)
        for filename in ("perceptive.onnx", "manifest.json", "phase.pt"):
            shutil.copyfile(root / "models" / actor / filename, dest / filename)
        example(root / "models", data, dest, actor[-2:])
    for file in (PROJECT / "fusion_policy.py", PROJECT / "cpp_deploy/include/edge_history.hpp",
                 PROJECT / "tools/run_fusion.py"):
        shutil.copyfile(file, stage / file.name)
    (stage / "README.md").write_text(README, encoding="utf-8", newline="\n")
    sums = "".join(f"{demo.sha(stage / path)}  {path}\n" for path in sorted(demo.PAYLOAD))
    (stage / "SHA256SUMS").write_text(sums, encoding="utf-8", newline="\n")


def archive(root, data, output):
    sidecar = output.with_name(output.name + ".sha256")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        stage, saved = Path(tmp) / "stage", Path(tmp) / "kit.zip"
        collect(root, data, stage)
        inventory = sorted(demo.PAYLOAD | {"SHA256SUMS"})
        with ZipFile(saved, "x") as z:
            for name in inventory:
                info = ZipInfo(name)  # Stable timestamps, permissions and file order.
                info.create_system = 3
                info.external_attr = 0o100644 << 16
                z.writestr(info, (stage / name).read_bytes(), ZIP_DEFLATED, compresslevel=6)
        with tempfile.TemporaryDirectory() as clean, ZipFile(saved) as z:
            if z.namelist() != inventory:
                raise ValueError("Unexpected archive inventory")
            z.extractall(clean)
            subprocess.run([sys.executable, "-I", "-B", "run_fusion.py"], cwd=clean, check=True)
        digest = demo.sha(saved)
        checksum = f"{digest}  {output.name}\n".encode()
        if output.exists() or sidecar.exists():
            if (not output.is_file() or not sidecar.is_file() or demo.sha(output) != digest
                    or sidecar.read_bytes() != checksum):
                raise FileExistsError("Existing archive differs, choose another --output path")
        else:
            saved.rename(output)
            sidecar.write_bytes(checksum)
    print(f"Verified {output}  {digest}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("runs/g1_fusion"))
    parser.add_argument("--data", type=Path, default=Path("runs/g1_step/data"))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    archive(args.root, args.data, args.output or args.root / "G1-Fusion.zip")
