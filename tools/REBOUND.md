# G1 Rebound 复跑与打包

本轮沿用 [Relay](RELAY.md) 与 Lead 的策略权重。训练对象为接触观测器，控制实验另行编译 `g1_rebound_sim`。命令默认从仓库根目录执行。全部结果限于软件在环仿真。

## 选择合适的复核范围

| 手头材料 | 能复核的范围 | 操作 |
| --- | --- | --- |
| `G1-Rebound-Review.zip` | 384 场逐场评分、配对变化、时序和演示 | 完整解压后用浏览器打开 `index.html`，无需服务器 |
| 仓库的 [review/g1-rebound](../review/g1-rebound/) 和工具代码 | 校验附件、重新生成交互页面和复盘包 | `python -B -m tools.rebound_review`，仅用 Python 标准库 |
| `G1-Rebound-SIL.zip` | 从 C++ 源码和 ONNX 复跑一个工况的同步、带时延两条轨迹 | 在 Linux 文件系统解压，进入解压目录，运行 `python3 run_sil.py` |
| 已有完整历史模型和本轮原始轨迹 | 独立复跑 384 场并重新评分 | 先构建，再从下面的 `--verify` 开始 |
| 完整上轮原始材料 | 重建观测器、场景、轨迹、审计和包 | 按顺序执行下列步骤，使用独立的工作副本 |

两份 ZIP 和对应的 `.zip.sha256` 默认放在 `runs/g1_rebound/`，不随 Git 上传。GitHub Desktop 可以直接提交源码、测试、文档和 `review/g1-rebound/` 下的 11 个文件。保留 `.gitattributes` 中的 `review/** -text`，避免换行转换改变摘要。GitHub 上直接查看 README 可以看到 GIF，交互页面需下载完整目录后本地打开。

## 单场独立复跑

使用 x86-64 Linux 或 WSL，Python 3.11+、CMake 3.20+、Ninja、支持 C++20 的 g++、MuJoCo 4.0.1 与 ONNX Runtime 1.32.0。原验证使用 Ubuntu 和 GCC 13.3。包内附带模型、场景、时延、源码、元数据和哈希清单，无需原仓库、PyTorch、显示器或 GPU。保留日志可在解压目录中运行

```bash
python3 run_sil.py --output ~/rebound-257-results
```

输出目录应尚不存在。脚本在本机重新编译并跑 257 mm、偏移 −53 mm、感知退化的 s1 工况。每条轨迹包含物理 CSV、伺服 JSON、调度 CSV 和姿态二进制，共核对 8 个文件摘要。同步组通过，带时延组横向偏移超标。单场包只复现这一对，无法重算 384 场通过率。不同编译器或数学库可能影响逐字节一致性，具体以运行输出为准。

## 训练和全量评估的输入

- `runs/g1_relay/eval/` 中的原始矩阵、摘要、回归场景 MJB、两个种子的 `relay_s{1,2}/meta.txt`、原始 CSV 和二进制轨迹。另需 [Relay 计时 CSV](../review/g1-relay/timing.csv)。不能用展示页的统计量代替原始记录。
- `runs/g1_relay/models/relay_s{1,2}/perceptive.onnx` 和 `runs/g1_lead/models/lead_s{1,2}/perceptive.onnx` 共四个原始模型。保留上阶段原始字节，记录、模型、计时、控制库均有哈希检查。
- 沿用上轮 Python 环境，另需 NumPy、PyTorch、ONNX、pytest。重新渲染还需 EGL、Pillow、imageio-ffmpeg 和字体，默认读取 `/mnt/c/Windows/Fonts`，可传 `--fonts`。历史原始输入未打入上述两份 ZIP。

### 1. 观测器

原拟合使用 Windows Python 与 WSL 的 g++ 交叉核验。下面的第二条命令单独训练高频二分类器，仅用于离线比较。

```powershell
python -B -m tools.fit_rebound --refit --wsl
python -B -m tools.rebound_fast
```

Linux 环境下省略 `--wsl`。若只复核现有观测器，可用 `python3 -B -m tools.fit_rebound` 从冻结的 [C++ 权重](rebound_rt/contact_weights.hpp) 读回参数并比较两个实现。`--refit` 会对已有头文件核验重训结果，浮点库不同可能导致核验失败。若要比较不同训练条件，使用独立副本并保留原冻结结果。

### 2. Linux 或 WSL 构建、闭环和复跑

```bash
set -e
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MUJOCO_GL=egl
export build=/tmp/g1_rebound_sil
PYTHON=python3 bash cpp_deploy/build_sil.sh "$build"
cmake --build "$build" --target g1_rebound_sim
python3 -B -m tools.eval_rebound --jobs 8
python3 -B -m tools.eval_rebound --verify --jobs 8
```

默认写入 `runs/g1_rebound/eval/`。单个写入进程即可，`--jobs` 控制并发场数。首次运行冻结矩阵，后续校验并跳过已完成的组。可先用 `--arms relay rebound` 跑同步两组，补齐八组后才能独立核验。`--verify` 在临时目录重新运行，核对物理、调度、姿态和伺服输出，并将审计结果写入 `runs/g1_rebound/audit.json`。原研究对应 384 场、922,660 步，6 条历史回归轨迹与上轮 Relay 一致。

### 3. 诊断、展示与归档

```bash
python3 -B -m tools.rebound_clock
python3 -B -m tools.rebound_detection
python3 -B -m tools.rebound_receiver --jobs 8
python3 -B -m tools.rebound_demo
python3 -B -m tools.report_rebound
python3 -B -m tools.rebound_review
python3 -B -m tools.archive_rebound
python3 -B -m pytest -q -p no:cacheprovider tests/test_rebound_*.py
```

- 已有配套的 `comparison.gif` 与 `demo.json` 时跳过 `rebound_demo`。该命令拒绝覆盖这两个文件，如需重新渲染可先传 `--output` 到新目录，核验后成对使用。
- `rebound_clock` 从投递记录和时序表逐步重建调度。新接收时限复跑由 `rebound_receiver` 单独执行，48 个条件各跑两次。它与单场包归档器均校验本次冻结研究摘要。换模型或编译环境产生新摘要后应单独归档，原报告不能作为新实验的核验凭据。
- `report_rebound` 从原始轨迹重算评分、首碰窗口与筛选。先完成观测器和附加研究，再运行 `rebound_review`。复盘包有 11 个条目，含 HTML、9 份证据及摘要。可通过 [复盘测试](../tests/test_rebound_review.py) 在无原始轨迹时复算汇总和检查包内容。
- [工程记录](../cpp_deploy/REBOUND.md) 给出了指标定义、失效轨迹、判据和结论边界。
