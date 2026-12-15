# G1 Relay 复跑指南

本轮在 [Horizon](HORIZON.md) 上比较接触切换、跨沟伸腿保护和首拍力矩约束。全部证据来自软件在环仿真（SIL）或离线回放，尚无真机数据。下文命令从仓库根目录执行，解压包内命令例外。

## 按现有材料选择入口

- **只有展示包**。完整解压 `G1-Relay-Review.zip`，用浏览器打开 `index.html`。若已有仓库和完整的 `review/g1-relay/`，只需 `python3 -B -m tools.relay_review` 即可重建页面和展示包，无需仿真环境。
- **只有策略包**。完整解压 `G1-Relay.zip`，进入解压目录，用 Python 3.10+、NumPy 和 CPU 版 ONNX Runtime 执行 `python run_relay.py`。程序核验文件清单、两种子的沟沿历史、动作及异常输入回退，末行应以 `PASS` 开头。样例来自历史 Step 轨迹，不能用它复算闭环通过率。
- **已有完整试验目录**。保留原校准文件与模型，直接从下方 `eval_relay --verify` 开始复核。若仅需查阅已有时延，跳过重新计时，保留配套 CSV 与 JSON。
- **从历史数据重建**。在独立工作副本中准备下列依赖，使用新的 `runs/g1_relay/` 与 `review/g1-relay/` 输出目录。两个 ZIP 均不含完整历史输入。

## 完整复跑所需材料

使用 Linux 或 WSL 和上轮 Python 环境，需 Python 3.11+、NumPy、PyTorch、ONNX、MuJoCo 4.0.1、ONNX Runtime 1.32.0。单元测试用 pytest。调度测试用支持 C++17 的 g++，计时需要 Linux CPU 亲和性。动图需要 EGL、Pillow、imageio-ffmpeg，默认从 `/mnt/c/Windows/Fonts` 读取 `msyh.ttc`、`msyhbd.ttc`、`consolab.ttf`，可用 `--fonts` 指定目录。

| 历史输入 | 必需内容 |
| --- | --- |
| `runs/g1_stride/eval`、`runs/g1_step/data` | `default_s1/meta.txt`、Step 的 `index.json` 与原始 NPZ 样本 |
| `runs/g1_fusion`、`runs/g1_lead` | 评估索引、基准和参考 ONNX、`phase.pt`、两种子 `touchdown.pt` |
| `runs/g1_horizon` | `eval/` 的摘要、矩阵与回归场景 MJB，`models/` 中的 Horizon 图和清单，`train/` 中的残差与不确定性权重，以及 `timing.csv` |
| `review/g1-lead`、`review/g1-horizon` | 前者的 `fit.json`、`servo.json`，后者的 `impulse.json`、`residual.json`、`uncertainty.json`、`pulse.json`、`survival.json` |
| `/tmp/g1_fusion_sil` | 冻结的 `g1_cpp_sim` 和 `libg1_controller.so`。其他路径需给评估、复核和动图命令同时传 `--build-dir` |

原始运行目录通常不随 Git 分发。评估器核对上轮摘要、矩阵、运行库版本、构建和源码，报告另核对本轮矩阵。保留原始字节和换行，跨系统重写 JSON 也会改变 SHA-256。遇到摘要不符先恢复匹配的输入，避免把新校准和旧模型混用。

## 1. 拟合与导出

```bash
set -e
export CUDA_VISIBLE_DEVICES="" MUJOCO_GL=egl OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 -B -m tools.fit_relay_contact
python3 -B -m tools.fit_relay_torque
python3 -B -m pytest -q -p no:cacheprovider tests/test_relay_*.py tests/test_archive_relay.py
python3 -B -m tools.export_relay
```

- `contact.json` 使用 Horizon 阶段 5 条旧路线的 40 个相关窗口。每折留出整条路线，包括全部策略、种子和工况。按折外预测报告误差，最终增益用全部旧窗口重拟合。实测接触时刻仅用于事后分层。
- `torque.json` 使用 Step 两种子 48 条旧双沟轨迹，仅用 8 条回归路线拟合，另 4 条路线验证。固定当前动作，用 20 ms 后的仿真状态重算未截断 PD 需求。各关节取两种工况绝对预测误差 95 分位数的较大值，另留 2 mrad 回差与 4 ms 制动行程。零修正始终可选，已有超限请求不得进一步加重。该代理量无法覆盖采样间峰值或保证真机限矩。

两项校准写入 `review/g1-relay/`。既有网络保持冻结，本轮留出场次不参与拟合。导出器为 `switch`、`protect`、`guard` 三个单项和全开 `relay` 各生成 `s1`、`s2` 两个模型。每个 `runs/g1_relay/models/<组名>_<种子>/` 包含 `perceptive.onnx` 和 `manifest.json`，仅 Relay 另留每拍执行的 `direct.onnx` 作对照。接口为 opset 17，float32 输入 `obs[1,999]`，输出 `actions[1,29]`。

## 2. 闭环评估与独立复核

```bash
python3 -B -m tools.eval_relay --jobs 4
python3 -B -m tools.eval_relay --verify --jobs 4
python3 -B -m tools.check_relay
python3 -B -m tools.relay_divergence
python3 -B -m tools.relay_derating
python3 -B -m tools.relay_demo
```

每模型有 3 场历史回归和 21 场新留出。新路线含 5 条双沟、1 条楼梯、1 条平地，各跑 `clean`、`combined`、`noise`。主分析用前两组，噪声压力单列，原始记录按 `stress=true` 识别，不能仅看 `profile=combined`。双沟无碰通过要求通过且未碰壁、未触坑底。

- **评估**。包含旧 Lead 和 Horizon，共 6 组 × 2 种子 × 24 场。单进程写入 `runs/g1_relay/eval/`，先冻结 `matrix.json`，每完成一个模型便保存逐场 CSV、伺服报告并更新 `summary.json`。可先用 `--arms lead horizon` 跑参考组，再执行默认命令补齐。重复执行会校验并跳过已完成模型。
- **复核**。`complete=true` 后，`--verify` 在临时目录重跑全部 288 场并核对记录，含旧参考组的 12 场历史匹配，写入 `runs/g1_relay/audit.json`。`check_relay` 再读取 48 场 Relay 的 `.bin`，核对 C++ 与 ONNX 动作、关节目标、非沟回退及 PyTorch 偏差，生成 `replay.json`。
- **误差定位**。`relay_divergence` 专门复核本次唯一超阈值帧，在内存中读取导出图的候选代价，写入 `divergence.json`。原环境用 PyTorch 2.15.0+cu132 的 CPU 单线程。若其他平台产生不同偏差，保留新的 `replay.json`，不要套用旧诊断。只在匹配本次冻结实验时运行这一步。
- **降额**。`derating.json` 在旧 Step 组合扰动回归样本上固定状态与候选代价，按 100%、85%、70%、55% 限额重选 Guard 和 Relay 首拍。只能解释同状态下的筛选变化。
- **动图**。从 30 组新双沟配对中事后选两例，优先覆盖相对参考组的改善与退化。产出 `comparison.gif` 和含规则、来源摘要的 `demo.json`。脚本会拒绝覆盖已有同名文件。复核已有试验时跳过该命令，另做渲染检查可加 `--output runs/g1_relay/demo-check` 并使用空目录。

## 3. 调度、计时、报告与交付

```bash
python3 -B -m tools.relay_realtime
python3 -B -m tools.relay_timing
python3 -B -m tools.report_relay
python3 -B -m tools.archive_relay
python3 -B -m tools.relay_review
python3 -B -m pytest -q -p no:cacheprovider tests/test_report_relay.py
(cd runs/g1_relay && sha256sum -c G1-Relay.zip.sha256 G1-Relay-Review.zip.sha256)
```

1. `relay_realtime` 编译独立 C++ 调度测试，用 **Horizon 历史计时** 驱动模拟时钟，逐次对照 Python，生成 `realtime.json`。
2. `relay_timing` 读取审计后的 42 场 Relay 新留出轨迹，在宿主负载和共享逻辑核下轮换测量条件图、每拍执行图与 Lead。保存 `runs/g1_relay/timing.csv`、`timing.json`，并自动回放出 `relay_realtime.json`、`direct_realtime.json`。计时仅覆盖 ONNX Runtime 推理调用，受机器和负载影响。调度回放未接入闭环或硬件链路。
3. `report_relay` 核对摘要、逐场文件、降额、动图及调度回放，需将完整的 `demo.json` 和 `comparison.gif` 保留在 `review/g1-relay/`。程序向该目录复制 `timing.csv`，生成 `scores.csv` 与筛查报告 `summary.json`。原始逐场记录仍在 `runs/g1_relay/eval/summary.json`。重新计时后需重建报告和展示包。筛查不会自动批准部署。
4. `archive_relay` 打包两种子条件图和回放样例，在独立目录解压自测。若已有不同内容的策略包，用 `--output` 另选文件。`relay_review` 核验评分表和报告所列证据，生成 `review/g1-relay/index.html`，并收录该目录顶层的 JSON、CSV 和 GIF。打包前检查目录内没有无关文件。两个 ZIP 和各自的 `.sha256` 默认位于 `runs/g1_relay/`。
