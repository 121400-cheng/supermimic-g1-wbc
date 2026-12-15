"""Build G1 Lead's two-actor experiment kit and run its extracted offline example."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import numpy as np
import torch

from fusion_policy import filter_history
from tools import run_lead as demo
from tools.archive_fusion import CASE, PROJECT, SOURCES
from tools.export_lead import DATA, REVIEW, ROOT, head, predict, session, source
from tools.step_data import check

README = """# G1 Lead 离线推理实验

lead_s1 和 lead_s2 是两个实验候选策略，仅供仿真回放和接口验证。未在实体机器人上验证，不能直接上机。
程序不连接硬件，不发送控制指令。样例核对同一批输入下的动作，无法据此判断闭环通过率。

## 运行

将 ZIP 解压到空目录，在目录内执行 `python run_lead.py`。
使用 Python 3.10 或更高版本、NumPy 和 ONNX Runtime CPU 版。
如需准备环境，可联网执行 `python -m pip install numpy onnxruntime`。
安装后可完全离线运行。脚本会先核对 SHA256SUMS 与模型元数据，再分别运行两个模型。
两组检查成功后末行以 PASS 开头。

## 算法与文件

两个完整的 perceptive.onnx 都嵌入了首次承重预测器和伺服补偿分支。
每只未承重脚预测未来 160 ms 内首次承重的时间分布，以及承重时脚踝相对当前骨盆的前向位置。
仿真标签以支撑力首次达到 20 N 为准。每个模型目录中的 touchdown.pt 是训练权重，
离线示例无需读取权重内容，也无需安装 PyTorch。manifest.json 记录导出来源和摘要。

输入 obs 为 float32 [1,999]，前 930 项为按观测项分组的十帧历史，接着是四项指令、
7×9 原始高度图和两项相对骨盆的沟沿位置，单位 m。输出 actions 为 float32 [1,29]。
关节次序及缩放见 ONNX 元数据。fusion_policy.py 是 Python 边界估计器，edge_history.hpp 为对应的 C++ 实现。

## 示例和误差

每个 example.npz 取自对应种子旧仿真回归记录 gap215_offset105_v80_combined 的第 73 至 136 帧。
50 Hz 下前四帧用于预热，随后检查 60 帧。扫描无额外延时。只保存三组参考动作，不附带基准或 Fusion 模型。

- active 和 changed_vs_fusion 分别统计相对 Base 和 Fusion 原始动作变化超过 1e-4 的帧数。
  peak_target_change_rad 是相对 Base 的最大关节目标改变量。
- natural_fallback 是扫描无法给出边界的帧数。forced_fallback 在相同输入上依次替换为
  缺失、顺序颠倒和不合理偏移的边界，共 180 次，每次都要匹配 Base 动作。
- max_action_error 核对 Lead ONNX 和独立保存的 PyTorch 控制分支参考动作。
  max_fallback_error 是强制回退相对 Base 的最大动作误差。两项上限均为 1e-4。
  max_edge_error_m 核对完整历史与预热后重建的边界，允许 1e-6 m。
"""


@torch.inference_mode()
def example(root, review, data, folder, seed):
    trace = data / f"default_{seed}" / (CASE + ".npz")
    check(trace, SOURCES[seed])
    with np.load(trace, allow_pickle=False) as d:
        obs, now = d["obs"], d["tick"] * 2000
    begin = 72
    warm = begin + demo.WARMUP
    end = warm + demo.FRAMES
    edges = filter_history(obs[:, 934:], obs[:, 930], now, now)[warm:end]
    x = obs[warm:end]
    packet = np.column_stack((x, edges))
    paths = source(seed)
    base = predict(session(paths["base"]), x)
    fusion = predict(session(paths["fusion"]), packet)
    controller, provenance = head(root, review, "lead", seed)
    info = json.loads((folder / "manifest.json").read_bytes())
    if any(info[k] != provenance[k] for k in demo.PROVENANCE):
        raise ValueError("Model does not correspond to the current training or controller")
    # Generate the golden actions with the original PyTorch branch, independently of Lead ONNX.
    result = controller.diagnose(torch.from_numpy(packet), torch.from_numpy(base))
    if not ((result["reach"] - result["request"]).abs() > 1e-6).any():
        raise ValueError("Example does not exercise servo compensation")
    np.savez_compressed(folder / "example.npz", obs=obs[begin:end], now_us=now[begin:end],
                        edges=edges, base=base, fusion=fusion, lead=result["action"].numpy())


def collect(root, review, data, stage):
    for actor in demo.ACTORS:
        seed = actor[-2:]
        folder = stage / "models" / actor
        folder.mkdir(parents=True)
        for file in ("perceptive.onnx", "manifest.json"):
            shutil.copyfile(root / "models" / actor / file, folder / file)
        shutil.copyfile(root / "train" / seed / "touchdown.pt", folder / "touchdown.pt")
        example(root, review, data, folder, seed)
    for file in (PROJECT / "fusion_policy.py", PROJECT / "cpp_deploy/include/edge_history.hpp",
                 PROJECT / "tools/run_lead.py"):
        shutil.copyfile(file, stage / file.name)
    (stage / "README.md").write_text(README, encoding="utf-8", newline="\n")
    sums = "".join(f"{demo.sha(stage / name)}  {name}\n" for name in sorted(demo.PAYLOAD))
    (stage / "SHA256SUMS").write_text(sums, encoding="utf-8", newline="\n")


def archive(root, review, data, output):
    sidecar = output.with_name(output.name + ".sha256")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        stage, saved = Path(tmp) / "stage", Path(tmp) / "candidate.zip"
        collect(root, review, data, stage)
        files = sorted(demo.PAYLOAD | {"SHA256SUMS"})
        with ZipFile(saved, "x") as bundle:
            for name in files:
                info = ZipInfo(name)
                info.create_system = 3
                info.external_attr = 0o100644 << 16
                bundle.writestr(info, (stage / name).read_bytes(), ZIP_DEFLATED, compresslevel=6)
        with tempfile.TemporaryDirectory() as clean, ZipFile(saved) as bundle:
            if bundle.namelist() != files:
                raise ValueError("Unexpected archive inventory")
            bundle.extractall(clean)
            subprocess.run([sys.executable, "-I", "-B", "run_lead.py"], cwd=clean, check=True)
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
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--review", type=Path, default=REVIEW)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    archive(args.root, args.review, args.data, args.output or args.root / "G1-Lead.zip")
