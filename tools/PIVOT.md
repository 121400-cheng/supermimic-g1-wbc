# G1 Pivot 复现指南

[工程结论与风险](../cpp_deploy/PIVOT.md) · [350 场逐场评分](../review/g1-pivot/scores.csv) · [筛选结果](../review/g1-pivot/summary.json)

## 手头只有展示包或单场包

- 完整解压 `G1-Pivot-Review.zip`，直接打开 `index.html`。页面自带四个分组、十种对照、逐场筛选、计时曲线与三路 GIF。具备仓库中的 [review/g1-pivot](../review/g1-pivot/) 时，执行 `python -B -m tools.pivot_review` 可仅用标准库重新生成页面与压缩包。
- 完整解压 `G1-Pivot-SIL.zip` 到 Linux 或 WSL 的 Linux 文件系统，进入解压目录，执行 `python3 run_sil.py`。如需保留日志，传入 `--output ~/pivot-255-results` 指定一个尚不存在的目录。该包只复现 255 mm 感知退化、s1 的四个同步方案，包含冻结的模型、C++ 源码、场景和哈希清单。PASS 表示四次运行的评分及 16 个输出文件全部复现，包含原研究中的失败轨迹。
- 单场包需要 x86-64 Linux、Python 3.11+、CMake 3.20+、Ninja、支持 C++20 的 g++、MuJoCo 4.0.1、ONNX Runtime 1.32.0。原验证用 Ubuntu 与 GCC 13.3。无需原仓库、PyTorch、GPU 或显示器。跨计算平台或数值库可能导致轨迹字节差异。
- 上述两个 ZIP 及其 `.zip.sha256` 默认放在 `runs/g1_pivot/`。GitHub Desktop 提交源码、测试、文档及 `review/g1-pivot/` 下 10 个文件时应保留 `.gitattributes`。GitHub README 能直接显示动图。ZIP 和原始 `runs/` 数据保存在本地，未包含在普通 Git 提交中。

## 完整研究需要的历史输入

沿用 [Rebound 工作环境](REBOUND.md) 与仓库依赖。所有命令默认从仓库根目录执行。除上列基础环境，还需要 NumPy、PyTorch、ONNX、pytest，渲染需要 EGL、Pillow、imageio-ffmpeg 和中文字体。默认从 `/mnt/c/Windows/Fonts` 读取字体，可用 `--fonts` 指定目录。

| 来源 | 用途 |
|---|---|
| `runs/g1_relay/eval` 的原始摘要、两个种子的 CSV、二进制轨迹及 meta.txt | 复核 500 Hz 特征和分类输出 |
| `runs/g1_relay/models/relay_s{1,2}`、`runs/g1_lead/models/lead_s{1,2}` 下的 perceptive.onnx | 主策略和时延降级策略 |
| `runs/g1_rebound/eval` 的摘要、矩阵与 4 份旧场景 MJB | 旧工况与历史对照绑定 |
| [高频权重](../review/g1-rebound/fast_weights.npz)、[历史结果](../review/g1-rebound/fast.json)、[服务时间](../review/g1-relay/timing.csv) | 冻结观测器与配对时延 |

两份 ZIP 不含完整历史数据。更换模型、权重、源文件、场景或时延表会使原研究的哈希校验失效。保留已有实验，使用独立工作副本进行新研究。

## 1. 观测器与构建

```bash
set -e
export MUJOCO_GL=egl OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 -B -m tools.pivot_fast
PYTHON=python3 bash tools/pivot_rt/build.sh /tmp/g1_pivot_sil
```

仅核对已导出权重可给第一条 Python 命令加 `--export-only`。Windows 使用原历史数据复核原生分数时可加 `--wsl`。新 CMake 目标在构建目录生成驱动副本，插入时钟采样点并切换到 Pivot 控制器。保留原 [Rebound 驱动](../cpp_deploy/src/main_cpp_sim.cpp) 和默认控制路径。

## 2. 并发实测与确定性对照

```bash
python3 -B -m tools.pivot_live --capture
python3 -B -m tools.pivot_hold
python3 -B -m tools.eval_pivot --jobs 8
python3 -B -m tools.eval_pivot --jobs 8 --verify
python3 -B -m tools.report_pivot
python3 -B -m tools.pivot_confirm --jobs 8
```

- 计时采集串行进行，避免同时跑批量评估。已有本轮 `runs/g1_pivot/live/` 时省略 `--capture`，直接重算历史实测。新采集应通过 `--root` 和 `--out` 指定新目录，主机时间戳不会逐次相同。独立新测量仅供比较，发布页绑定本轮的停机窗口。
- 主矩阵初次运行冻结 350 场条件和源码哈希，只启动一个写入进程。中断后可继续校验已有完整分组。完成后 `--verify` 在临时目录重新执行每一场，并对照四类输出，生成 `runs/g1_pivot/audit.json`。已有完整原始目录时可以直接从此命令复核。
- 两拍确认脚本在单独临时目录编译变体，要求原研究摘要完全一致。只对同步 Pivot 的 50 个条件各重复两次，不改动主矩阵。

## 3. 渲染、打包与回归

```bash
python3 -B -m tools.pivot_demo
python3 -B -m tools.pivot_review
python3 -B -m tools.archive_pivot
python3 -B -m pytest -q -p no:cacheprovider tests/test_pivot_*.py
```

已有配套 GIF 和清单时跳过渲染。重新生成时可用 `--output` 指向新目录，核验后成对采用。单场归档器拒绝覆盖内容不同的同名包，可用 `--output` 另存。

本次完整项目回归在 Windows 通过 692 项、跳过 17 项，在 WSL 通过 702 项、跳过 3 项。Windows 缺少部分 Linux 原生工具链和训练运行条件。WSL 缺少 pyarrow 和部分 Numba 加速能力。已有 C++ 部署回归 4/4 通过，Pivot 原生模块单独由 pytest 编译和检查。测试数量不可跨平台相加。
