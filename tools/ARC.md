# G1 Arc 实验复现

[结果解读](../cpp_deploy/ARC.md) · [离线页面](../review/g1-arc/index.html) · [预先冻结的试验定义](eval_arc.py) · [独立接管试验](arc_recovery/README.md)

## 复现范围

本阶段增加 500 Hz 实验控制器，原部署控制器、策略权重及旧阶段的可执行路径保留。所有运动和接触来自 MuJoCo。没有 G1 真机测量，也没有把外部机器人数据当成本机标定。完整研究依赖未提交的历史原始日志和模型。仅查阅结果时可直接打开 `review/g1-arc/index.html`，该目录中的附件不依赖网络。

### 单场复现

本地 `runs/g1_arc/G1-Arc-SIL.zip` 是归档脚本导出的独立 Linux 包。先按同目录 `.zip.sha256` 校验，完整解压到 Linux 或 WSL 的 Linux 文件系统。在解压目录使用已安装 Python 3.11+、MuJoCo 4.0.1、ONNX Runtime 1.32.0、CMake 3.20+、Ninja、C++20 编译器的 x86-64 环境。

```bash
python3 run_sil.py
# 如需记录每个关节收到的指令，指定一个尚未创建的目录
python3 run_sil.py --output ~/arc-results
```

脚本在临时目录构建、运行六组同条件对照，再加入 29 轴有符号前馈探针复跑。检查 30 个输出的 SHA-256、策略结果、包序号和逐轴前馈。选择依据是信号覆盖数量，同分取主试验中按种子、路线排序的第一例。六组没有涵盖 Predict 与 Cue，不能据这一例计算通过率。跨 CPU、数学库和编译环境可能无法复现浮点轨迹。

### 全量研究

工作目录为仓库根目录。先复现 [Foresight](FORESIGHT.md) 以及它引用的历史阶段。至少需要 `runs/g1_foresight/eval`、`runs/g1_foresight/capture`、Relay 与 Lead 的两套策略及元数据、历史排队记录、冻结的 `runs/g1_1213/models/blind.onnx` 和先前报告。脚本按内容摘要校验。若更换原始输入，应创建独立研究目录并重新冻结协议。训练和复跑均保留先前的权重一致性检查。

```bash
export MUJOCO_GL=egl PYTHON=python
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
python -B -m tools.arc_fit
python -B -m tools.arc_geometry
python -B -m tools.arc_inverse
bash tools/arc_rt/build.sh
python -B -m tools.eval_arc --jobs 8
python -B -m tools.eval_arc --jobs 8 --verify
python -B -m tools.arc_toe
python -B -m tools.arc_edge
python -B -m tools.arc_first
python -B -m tools.arc_sole
python -B -m tools.arc_recovery
python -B -m tools.arc_bench
python -B -m tools.report_arc
python -B -m tools.arc_demo --fonts /mnt/c/Windows/Fonts
python -B -m tools.arc_review
python -B -m tools.archive_arc
```

- 本地历史训练用两组种子 382、913，各 1,550 步。每步正负样本数为 128 和 384。原始 116 维观测转换为 90 维镜像特征。训练使用 PyTorch 2.15.0+cu132，历史模型在其他环境重新训练可能无法逐字节一致。只复跑主试验时可复用已冻结的模型头文件与相应训练、几何报告。
- 构建脚本默认使用 `/tmp/g1_arc_sil`。首次评估在 `runs/g1_arc/eval/matrix.json` 固定源文件、场景、模型、工况和门槛。每完成 40 场保存一组。再次执行会核对已保存文件。验证模式要求完整 640 场，重新运行模拟并比对全部输出。只有生成 `runs/g1_arc/audit.json` 后才允许写出评分。可在独立复跑时同时启动 `python -B -m tools.report_arc --wait-audit 1200`，该命令最多等待 1,200 秒。
- 每场包含物理 CSV、姿态、控制诊断、伺服摘要和驱动摘要。姿态文件按小端 float64 储存时间与 36 维 qpos，含初始帧。图像每 50 个物理步取一帧。回放脚本保护已有结果，重做动图可用 `--output` 指向新的目录。计时样本取决于运行主机与调度，重新测量建议用 `--out` 另存文件。
- `arc_first.py` 和 `arc_sole.py` 在临时副本构建，复用同一套封存场景、策略和时钟。它们是看到主试验结果后才增加的诊断干预。全量评价严格使用原冻结版本。
- 本地 `G1-Arc-Review.zip` 包含网页、逐场与事件数据、动图和专项报告。`runs/` 和本地 ZIP 按仓库规则忽略。GitHub Desktop 中可发布的轻量版本保留在 `review/g1-arc/`，另含代码、文档与测试。

## 数据时钟与判据

`events.json` 每场提供同脚事件与三种预警。事件三元组依序为起点毫秒、脚侧、跨度毫秒。预警五元组依序为发送毫秒、脚侧、首个有效收包毫秒、预计剩余时间和窗中心。左脚为 0，右脚为 1。未送达的预警保留，收包时间为空值。第 k 拍发送时间为 2k ms，物理积分结果时间为 2(k+1) ms。相同脚侧相邻阳性采样间隔不超过 40 ms 时合并，跨度包含首尾采样。只认最近同脚新起点，起点当拍不可预报下一事件。预测、收到指令、实际动作和任务成功独立计数。

`scores.csv` 的位置时长、前馈时长按接收端采用的非零偏置和前馈包累计。单场峰值来自发送端最终投影。重规划申请、被拒次数与实际执行分开记录。`summary.json` 中 `new` 汇总三种链路，`gaps` 汇总六种。按相同 case 和策略种子配对，结果相同不代表轨迹相同。只有物理、姿态、伺服和驱动四份摘要均相同才计入 identical。

## 核验

```bash
python -B -m pytest -q tests/test_arc_*.py tests/test_archive_arc.py
ARC_RECOVERY_REPLAY=1 python -B -m pytest -q tests/test_arc_recovery.py
```

控制探针需要 Linux C++20 环境。接管模式额外复跑使用历史场景和零速策略。网页检查覆盖键盘交互、全部工况、候选对照组合、筛选项及附件一致性。重新生成报告后再打包，若摘要失配请先定位输入变化。
