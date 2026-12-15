# G1 Span 复现与交付

[结果与边界](../cpp_deploy/SPAN.md) · [离线页面](../review/g1-span/index.html) · [控制入口](span_rt/control_span.hpp) · [接管专项](span_handoff/README.md)

## 只查看结果

在浏览器打开 `review/g1-span/index.html`。所有交互数据已嵌入页面，保留同目录的动图和数据附件。第一张表可切换八组工况和十一对方案。足底截面表可按比较对象与接触区域筛选。动图按相同执行抖动条件选取一得一失，分别为首沟 211 mm 的 s1 和 271 mm 的 s2，选取规则见 [demo.json](../review/g1-span/demo.json)。

`runs/g1_span/G1-Span-Review.zip` 是可独立分发的离线展示包。完整解压后打开首页。GitHub Desktop 的项目变更包含轻量的 `review/g1-span/`、代码、文档和测试。仓库规则忽略本地 `runs/`，两个 ZIP 及原始轨迹不进入常规提交。

## 独立复现一场

`runs/g1_span/G1-Span-SIL.zip` 包含策略、场景、源码和运行脚本。在 Linux x86-64 或 WSL 的 Linux 文件系统操作。依赖 Python 3.11+、CMake 3.20+、Ninja、支持 C++20 的 g++、MuJoCo 4.0.1 和 ONNX Runtime 1.32.0。依赖装好后无需原仓库或网络。

在两个归档所在目录校验摘要。使用新的解压目录及日志目录。

```bash
sha256sum -c G1-Span-Review.zip.sha256 G1-Span-SIL.zip.sha256
unzip G1-Span-SIL.zip -d ~/g1-span-sil
cd ~/g1-span-sil
python3 run_sil.py --output ~/span-results
```

首沟 245 mm、偏移 +63 mm、速度 0.81 m/s、种子 s1 的主试验最先覆盖 10 项信号检查。该例只有 Relay 通过，其他五组跌倒。第一次运行六种方案，第二次在临时源码副本加入收发探针重建。每轮核对 30 份输出，另核对 424,125 个逐轴采样。原生二进制重建后的摘要不同，轨迹文件一致。跨数值库、CPU 或编译器可能产生浮点差异。复现通过表示记录相符。

## 复现完整研究

以下从仓库根目录执行，依赖 [Arc](ARC.md) 和此前各阶段的完整本地原始文件。轻量展示包和独立单场包均不含全量历史训练集。需要 Arc 的评估、Cadence 的姿态、Foresight 的观测、历史推理延时、Relay 模型与元数据、`runs/g1_1213/models/blind.onnx` 等。先核对历史阶段的输入摘要，使用原项目虚拟环境、Linux C++20 工具链与 EGL。代码与摘要按字节绑定，换行符也会影响校验。

```bash
export MUJOCO_GL=egl PYTHON=python
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
python -B -m tools.span_geometry
python -B -m tools.span_drive
bash tools/span_rt/build.sh
python -B -m tools.eval_span --jobs 8
python -B -m tools.eval_span --verify --jobs 8
python -B -m tools.span_edge
python -B -m tools.span_vertical
python -B -m tools.report_span
```

构建默认输出到 `/tmp/g1_span_sil`。试验矩阵由 [eval_span.py](eval_span.py) 生成并在首次运行前冻结。场景、策略和路径摘要见 `runs/g1_span/eval/matrix.json`。验证模式在临时目录独立运行，并逐场检查物理 CSV、姿态、控制诊断、伺服和驱动摘要。验证记录写入 `runs/g1_span/audit.json`。改变工况或控制器时保留原有结果，另开试验并重新冻结协议。

### 姿态模型及事后对照

```bash
python -B -m tools.span_fit
python -B -m tools.span_replay
python -B -m tools.span_replay --margin
python -B -m tools.span_replay --prior
python -B -m tools.span_projection
```

训练仅使用历史路线。已存在的权重必须逐字节一致。每次回放都在临时源码副本替换预测器，使用主试验的同一批场景、模型和排队记录运行两遍。无参数时只更换姿态预测。另两个开关互斥，分别使用历史校准高度误差或历史触壁缺口中位数。三组均独立于冻结评分。在 `future`、`margin`、`prior` 子目录的 `capture.json` 中记录新头文件和逐场输出摘要。

### 失联、耗时和展示

```bash
python -B -m tools.span_handoff
python -B -m tools.span_bench
python -B -m tools.span_demo --fonts /mnt/c/Windows/Fonts
python -B -m tools.span_review
python -B -m tools.archive_span
```

以上按首次生成的顺序列出。已有动图与单场包受写入保护，重新生成时使用 `--output` 指向新目录或新 ZIP 文件。计时与机器负载有关，再次测量可用 `python -B -m tools.span_bench --out /tmp/span-bench.json` 另存。若只重新打包当前展示材料，运行 `python -B -m tools.span_review` 即可。它会复算配对分数、门槛、时间和空间覆盖，并检查依赖文件、主试验、动图、拟合和追加试验的摘要。

## 核验与数据约定

```bash
python -B -m pytest -q tests/test_span_*.py tests/test_archive_span.py
SPAN_FIT_REPLAY=1 SPAN_HANDOFF_REPLAY=1 python -B -m pytest -q tests/test_span_*.py tests/test_archive_span.py
```

第二条命令增加完整历史留出集的 C++ 对齐和 153 场失联物理复跑。部分编译与物理测试在 Windows 会跳过，在已配置的 Linux 环境运行。

- [事件](../review/g1-span/events.json)使用毫秒。事件为起点、脚侧、持续跨度。预警为发送时间、脚侧、首个收包时间、预计剩余时间、窗中心。左脚为 0，右脚为 1。第 k 拍对应 2k ms，积分后的观测对应 2(k+1) ms。预警按同脚最近新起点匹配，动作是否实际到达独立检查。
- [截面](../review/g1-span/edge.json)以 Relay 首警建立共同的时间和几何基准。真实姿态按小端 float64 存为时间加 36 维 qpos，含初始帧。缺少交点与提前结束都保留。重复动作比较要求锁定前物理前缀一致，300 ms 不完整的窗口单列。
- [预测对照](../review/g1-span/projection.json)中的 `predicted_zero` 表示原始几何短缺量为零。高度余量和请求下限只改变控制目标，不改变这个几何诊断。复盘页的时空覆盖基于相同 31 个执行且基准净空为负的样本。
- [逐场评分](../review/g1-span/scores.csv)中的位置和前馈时长按实际收到的非零指令累计。峰值来自发送端最终投影。请求力矩与电机最终输出需区分。失联试验采用独立的时间轴、模型和状态机，详见[交接报告](span_handoff/README.md)。
