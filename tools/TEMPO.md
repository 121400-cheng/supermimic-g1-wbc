# G1 Tempo 训练与软件在环复现

[工程判断](../cpp_deploy/TEMPO.md) · [离线复盘](../review/g1-tempo/index.html) · [预测训练](TEMPO_PRED.md) · [执行器辨识与台架](TEMPO_DRIVE.md) · [有源保持](tempo_hold/README.md)

## 两种独立使用方式

- **展示结果。** 仓库中的 `review/g1-tempo/` 可以直接打开。单独分发时将 `runs/g1_tempo/G1-Tempo-Review.zip` 整包解压，再打开 `index.html`。页面使用同目录下的 GIF，筛选逻辑和逐场数据嵌入 HTML，无远程服务。完整矩阵、原生复演摘要及各报告摘要列于 `summary.json`。
- **复演三个场景。** `runs/g1_tempo/G1-Tempo-SIL.zip` 在 Linux 下解压，使用包内的 `run_sil.py`。包含仿真模型、ONNX、时序和构建材料。需要 x86-64 Linux、Python 3.11+、CMake 3.20+、Ninja、C++20、MuJoCo 4.0.1、ONNX Runtime 1.32.0。安装好依赖后无需仓库或网络。两个 ZIP 的校验文件紧邻各自的包，均留在本机生成目录。

```bash
cd runs/g1_tempo
sha256sum -c G1-Tempo-Review.zip.sha256
sha256sum -c G1-Tempo-SIL.zip.sha256
work=$(mktemp -d)
unzip -q G1-Tempo-SIL.zip -d "$work"
(cd "$work" && python3 run_sil.py --output "$work/results")
```

独立复演固定 S1 的 239 mm 标称、269 mm 动态与排队、257 mm 压力条件，各有七个版本。两轮各 105 份输出与原记录逐字节匹配。控制器共享库摘要一致，重建后的仿真程序 ELF 摘要有差异。该包用于验证输出可复现性。整体迁移结果以五条新路线为准。

## 全矩阵工作流

以下命令在项目根目录的 Linux 或 WSL 环境执行。需要原始 `runs/` 中的模型、Cadence 历史状态流、训练集、推理时序和上一阶段的二进制场景。仅有 Git 历史时可先使用独立复演包。下列工作流会生成报告。再训练或调参应使用独立实验目录，保留原始 `matrix.json` 及其输入哈希。

```bash
export PYTHON=python MUJOCO_GL=egl PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

# 本轮训练的是状态预测器，Relay 的两份策略和回退策略保持冻结。
# 使用仓库中的冻结权重复验时无需重复训练。
python -B -m tools.tempo_pred
python -B -m tools.tempo_drive
bash tools/tempo_rt/build.sh
python -B -m tools.eval_tempo --jobs 11
python -B -m tools.eval_tempo --jobs 12 --verify

# 对齐、外部评估、去抖和两组事后试验。
python -B -m tools.tempo_contact
python -B -m tools.tempo_external
python -B -m tools.tempo_debounce
python -B -m tools.tempo_dose
python -B -m tools.tempo_refine
python -B -m tools.tempo_hold
```

[构建入口](tempo_rt/CMakeLists.txt)先生成上一版控制器，在构建目录中应用[单次匹配的改动](tempo_rt/overlay.py)。原控制器源文件保持原样。实验模式只在仿真可执行文件中启用。受限逆解仅在获准的摆腿阶段运行，原运动学检查、净空否决和关节余量检查保留。

| 工况 | 传感 / 执行 / 抖动，ms | 动态驱动 | 推理耗时回放 |
|---|---|---|---|
| primary | 8 / 8 / 0 | 关 | 关 |
| jitter | 8 / 8 / 4 | 关 | 关 |
| dynamic | 8 / 8 / 0 | 开 | 关 |
| both | 8 / 8 / 0 | 开 | 开 |
| stress | 8 / 12 / 4 | 开 | 开 |

发送端时钟 2 ms，策略周期 20 ms，控制器声明延迟预算为 8 ms。压力工况故意保留预算与实际执行时延的差异。参照与候选配对使用同一场景、种子、目标速度和链路参数。对比历次报告请使用相同工况，不能直接比较两轮不同路线上各自的总通过率。

## 主要证据与检查

- [主评估](eval_tempo.py)先冻结政策模型、控制器、场景和判据。每个版本按固定顺序写入 35 个结果。复验会重新执行仿真并比对整行记录和五类输出摘要。运行中断可从最后一个完整版本继续。
- [接触分析](tempo_contact.py)核验控制模式、包序号、执行包龄、首次计划锁存和分歧前位姿。使用 Relay 首警选取观测窗口。若首个同脚承重或后续完整窗口缺失，记录缺失。未完成窗口和完整窗口内没有对侧事件分别编码。原判据与[额外去抖](tempo_debounce.py)分开。
- [减速代价](tempo_rt/decision.hpp)要求两个预测时距均提示降速，再结合支撑概率、末速和远期失稳风险。训练和标定只读历史数据。首警后 600 和 900 ms 在日志中均以预计触地为时间原点。实际承重对齐只在离线读数时使用。
- [比例扫描](tempo_dose.py)与[连续微调](tempo_refine.py)在临时目录编译。比例扫描包含 27 个标定、16 个回归、96 个额外新路线条件。微调复用 Pace 的 70 个条件。两组都重复执行并检查原始输出，均不改变主评估的决策。
- [接管](tempo_hold.py)共 137 个新分支，含 116 个主试验分支、16 个楼梯推力扫描分支和 5 个事后收紧力矩的诊断分支。原有对照、静态和负控分别核算。

## 打包与测试

```bash
# 动图从 500 Hz 姿态和实际收包日志重建。使用新的输出目录以便对照归档。
render_dir=$(mktemp -d)
python -B -m tools.tempo_demo --case gap218_offset114_v81_primary --seed s1 --output "$render_dir"
# 原始展示已包含比较动图和 demo.json。新实验需要将同一次渲染的两项放在其复盘目录中。
python -B -m tools.tempo_review
python -B -m tools.archive_tempo
python -B -m pytest -q -p no:cacheprovider tests/test_*tempo*.py tests/test_*landing*.py
TEMPO_DEBOUNCE_REPLAY=1 python -B -m pytest -q tests/test_tempo_debounce.py
TEMPO_HOLD_REPLAY=1 python -B -m pytest -q tests/test_tempo_hold.py
```

渲染默认读取 WSL 的 Windows 字体目录。其他系统可使用 `--fonts` 指定兼容字体目录。[复盘打包程序](tempo_review.py)重新汇总主判据、校验各报告来源、核对离线 CSV 和 GIF，再写入固定顺序和时间戳的 ZIP。页面在 324、390、768、1280 像素宽度核对过键盘切换、筛选、逐场信息与图像载入。
