# G1 Tide 训练、复现与打包

[工程结论](../cpp_deploy/TIDE.md) · [离线复盘](../review/g1-tide/index.html) · [高度预测](TIDE_FIT.md) · [主动保持](tide_hold/README.md) · [冻结试验定义](eval_tide.py)

## 查看与单场复现

直接打开 `review/g1-tide/index.html`，保留同目录中的动图和 JSON、CSV 附件。页面可以切换 42 个命中样本的足底轨迹、逐场工况与配对方案，另有旧路线对照、执行器和扰动响应。动图为实际姿态回放，按同一种执行抖动下 Tide 相对 Span 一得一失选取。首沟 261 mm 的例子完成跨沟，因横向偏移约 257.32 mm 超过 250 mm 上限而未通过。

本地 `runs/g1_tide/G1-Tide-Review.zip` 可供离线展示，`G1-Tide-SIL.zip` 用于复现一场七方案同场试验。两者附 SHA-256。根目录的 README、源码、测试和 `review/g1-tide/` 可通过 GitHub Desktop 提交。本地 `runs/` 按现有仓库规则忽略。

在 Linux 或 WSL 的 Linux 文件系统，进入两个压缩包所在目录。单场包使用 x86-64、Python 3.11+、CMake 3.20+、Ninja、支持 C++20 的 g++、MuJoCo 4.0.1 和 ONNX Runtime 1.32.0。

```bash
sha256sum -c G1-Tide-Review.zip.sha256 G1-Tide-SIL.zip.sha256
unzip G1-Tide-SIL.zip -d ~/g1-tide-sil
cd ~/g1-tide-sil
python3 run_sil.py --output ~/tide-results
```

输出目录应为新路径。独立包选取首个满足全部 12 项收发信号检查的主试验，首沟 213 mm、偏移 −101 mm、速度 0.82 m/s、种子 s1。Relay 至 Flow 的五组通过，Guard 与 Tide 因横向偏移超限未通过，都没有跌倒。选择标准不含成功率。普通构建与插桩构建两轮分别核对 35 份输出，另核对 710,500 个逐轴采样。重新构建的模拟器 ELF 摘要不同，控制库与物理记录一致。其他 CPU 或数值库可能改变浮点轨迹。

## 复现完整阶段

从仓库根目录使用原有 Linux 环境。先复现 [Span](SPAN.md) 与其历史依赖。全量训练和评分依赖未提交的 Cadence 姿态、Foresight 发令观测、历史场景、延时记录、Relay 与 Lead 模型及元数据、盲行模型等。轻量复盘包只供查看与复核结果，独立单场包只含该例依赖。

### 冻结输入、训练和主试验

```bash
export PYTHON=python MUJOCO_GL=egl PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
python -B -m tools.tide_fit
python -B -m tools.tide_geometry
python -B -m tools.tide_drive_fit
python -B -m tools.tide_drive
bash tools/tide_rt/build.sh
python -B -m tools.eval_tide --jobs 9
python -B -m tools.eval_tide --jobs 9 --verify
python -B -m tools.tide_edge
python -B -m tools.report_tide
```

- 高度网络使用 CPU 确定性训练，2,100 步。重新拟合时脚本逐字节检查已存在的权重。`tide_drive_fit` 复核历史开发集搜索，已冻结的控制器参数位于 [drive.hpp](tide_rt/drive.hpp)。
- 构建输出默认写入 `/tmp/g1_tide_sil`。主试验复用 Span 的物理执行和收包检查，临时目录通过符号链接指向 Tide 二进制。Heave 用 CMake 在构建目录生成 Span 规划器的单变量版本，只有截面计算增加垂直预测。历史源文件不变。
- 首次执行将场景、控制器、策略、种子、链路与验收条件写入 `runs/g1_tide/eval/matrix.json`。每个控制器与策略种子的 40 场完成后保存一次。验证模式重跑 560 场，核对物理、控制、姿态、伺服和驱动数据以及全部指标，再写入 `runs/g1_tide/audit.json`。计分要求审计摘要与原始文件一致。
- 五条新路线的首沟宽为 213、231、247、261、269 mm，第二沟分别再宽 40 mm。起始偏移 −101、+117、−64、+96、−127 mm，指令速度 0.82、0.80、0.81、0.80、0.79 m/s。主试验对观测、执行各施加 8 ms 时延，另有电机响应、回差和摩擦。抖动组实际为 12 ± 4 ms，规划仍按 8 ms 预算。六种链路复用同一批路线。所有验收均为仿真条件。

### 诊断干预和独立专项

```bash
python -B -m tools.tide_transfer
python -B -m tools.tide_joint
python -B -m tools.tide_replay
python -B -m tools.tide_capacity
python -B -m tools.tide_drive_switch
python -B -m tools.tide_hold
python -B -m tools.tide_bench
```

- `tide_transfer` 先核对 Span 历史轨迹，再在原始告警时刻评价骨盆位移。`tide_joint` 使用前述历史输入训练独立的七时距关节预测网络，2,600 步。它要求两个网络的归一化常量逐字节一致。预测头在 [tide_pose](tide_pose/predict.hpp)，与冻结主控制器分开存放。
- `tide_replay` 在临时副本只替换关节预测，复用同一场景、策略、时钟和执行器，连续核验两轮各 60 场。`tide_capacity` 将新旧模型在共同的 31 个缺口上对齐，另列发送偏置、膝髋踝实际相对变化、估计抬高和真实同沿净空。两者与驱动切换试验均不得替代原始评分。
- `tide_hold` 的故障、扰动、时钟与评分独立于跨沟矩阵。再次复跑可使用 `--out /tmp/tide-hold.json`。耗时随系统负载变化，重复测量可指定 `--out /tmp/tide-bench.json` 保留原报告。

### 复盘与核验

```bash
python -B -m tools.tide_demo --fonts /mnt/c/Windows/Fonts
python -B -m tools.tide_review
python -B -m tools.archive_tide
python -B -m pytest -q tests/test_*tide*.py tests/test_*span*.py
TIDE_HOLD_REPLAY=1 python -B -m pytest -q tests/test_tide_hold.py
```

动图和独立单场归档保护已有文件，重做时可用 `--output` 指向新目录或新文件。仅打包现有复盘数据时运行 `python -B -m tools.tide_review`，会复算事件、控制分组、门槛、执行器台架、交接和关节预测结果，核对摘要并导出 ZIP。附加的失联回放测试会重新编译和执行全部 153 场。原生探针需 Linux C++20 工具链。
