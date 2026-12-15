"""Create and smoke-test an offline G1 Horizon two-actor experiment kit."""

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
import torch

from fusion_policy import filter_history
from tools import export_horizon as export, run_horizon as demo
from tools.archive_fusion import CASE, PROJECT, SOURCES
from tools.step_data import check

README = """# G1 Horizon 离线推理实验

本包包含两个实验候选，使用等效仿真模型和仿真轨迹。未经实体机器人验证，不能直接上机。
程序只读取本地文件，不连接硬件，不发送控制指令。示例用于核对推理和异常回退，
不能据此推断在新路线上的通过率、真实执行器误差或硬件安全性。

## 运行

将 ZIP 完整解压至空目录，进入该目录执行 `python run_horizon.py`。
需要 Python 3.10 或更高版本、NumPy 和 ONNX Runtime CPU 版。
如需准备依赖可先联网运行 `python -m pip install numpy onnxruntime`。随后可离线运行。
脚本先验证 SHA256SUMS 和模型元数据，每个候选输出一行结果，全部成功时末行以 PASS 开头。

## 文件与输入

models/horizon_s1 和 models/horizon_s2 各含完整策略 perceptive.onnx、来源清单 manifest.json
和短序列 example.npz。模型内嵌两套首次承重预测器、误差半径估计、残差动态模型和
有限控制集预测控制。误差半径来自历史仿真，无法保证不同条件下的覆盖率。
推理无需 PyTorch、MuJoCo 或训练检查点。

输入 obs 为 float32 [1,999]。前 930 项为按观测项分组的十帧历史，随后是四项指令、
7×9 原始高度图和两个相对骨盆的沟沿位置，单位 m。输出 actions 为 float32 [1,29]。
关节次序和动作缩放在 ONNX 元数据内。fusion_policy.py 与 edge_history.hpp 分别提供
Python 和 C++ 沟沿估计器。每次新回合清空历史，在 50 Hz 策略采样时更新一次。

## 参考值与容差

每个示例来自旧仿真回归记录 gap215_offset105_v80_combined 的同种子默认策略轨迹。
取第 73 至 136 帧，扫描无额外延时，前四帧预热，余下 60 帧逐帧核验。
Base、Lead 仅保留参考动作。Horizon 参考值由独立的 PyTorch 控制分支计算。

- active 与 changed_vs_lead 分别统计相对 Base 与 Lead 原始动作变化超过 1e-4 的帧数。
  peak_target_change_rad 是相对 Base 的最大关节目标改变量。
- natural_fallback 记录扫描无法提供沟沿的帧数。forced_fallback 在全部 60 帧分别注入
  缺失、倒序和过远的沟沿，合计 180 次。同一环境三种回退的结果必须逐值完全一致，
  自然回退也须匹配。同一帧回退动作与保存的 Base 参考值的最大绝对误差上限为 1e-4。
- max_action_error 核对 Horizon 动作，最大绝对误差上限为 1e-4。
  max_edge_error_m 核对完整历史和预热重建的沟沿，容差为 1e-6 m。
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
    base = export.predict(export.session(export.model_path("base_" + seed)), obs[start:stop])
    lead = export.predict(export.session(export.model_path("lead_" + seed)), packet)
    controller, provenance = export.head(root, review, "horizon", seed)
    manifest = json.loads((folder / "manifest.json").read_bytes())
    if any(provenance[k] != manifest[k] for k in demo.PROVENANCE):
        raise ValueError(f"Stale controller, model or provenance for {seed}")
    diagnostic = controller.diagnose(torch.from_numpy(packet), torch.from_numpy(base))
    if not (diagnostic["weight"].gt(0).any() and diagnostic["delta"].abs().gt(1e-6).any()):
        raise ValueError("Inactive Horizon correction")
    np.savez_compressed(folder / "example.npz", obs=obs[first:stop], now_us=now[first:stop],
                        edges=edges, base=base, lead=lead, horizon=diagnostic["action"].numpy())


def collect(root, review, data, stage):
    for actor in demo.ACTORS:
        folder = stage / "models" / actor
        folder.mkdir(parents=True)
        for file in ("manifest.json", "perceptive.onnx"):
            shutil.copyfile(root / "models" / actor / file, folder / file)
        example(root, review, data, folder, actor[-2:])
    for file in (PROJECT / "tools/run_horizon.py", PROJECT / "cpp_deploy/include/edge_history.hpp",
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
            subprocess.run([sys.executable, "-I", "-B", "run_horizon.py"], cwd=clean, check=True)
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
    archive(args.root, args.review, args.data, args.output or args.root / "G1-Horizon.zip")
