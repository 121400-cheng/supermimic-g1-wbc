# G1 Horizon 闭环评估协议

[评估器](eval_horizon.py) 将九组策略在两个训练种子、相同路线和相同扰动下逐场配对。
每个模型运行 16 场历史回归和 24 场新留出，共 18 个模型、720 场。
评估仅读取已导出的 ONNX，不使用评估结果拟合模型。

| 组别 | 输入维度 | 模型来源 |
|---|---:|---|
| `base` | 997 | `runs/g1_fusion/models` 下的原始基准 |
| `lead` | 999 | `runs/g1_lead/models` 下的上一轮组合策略 |
| `risk`、`resid`、`mpc`、`riskresid`、`riskmpc`、`dynmpc`、`horizon` | 999 | `runs/g1_horizon/models` 下的本轮策略 |

各组模型名以 `_s1`、`_s2` 区分种子。所有模型均输出 29 维动作。
关节顺序、默认位置、动作比例、刚度和阻尼按原控制字段逐字节核验。
999 维输入沿用 [Fusion](FUSION.md) 的沟沿坐标接口。

## 冻结记录

历史回归复用 [Lead](LEAD.md) 留出集的 8 条路线，保留 `clean` 和 `combined`，
排除带 `stress=true` 的噪声场次。每个参考模型的 16 场均重新运行，
对照历史 CSV、伺服报告 SHA-256 和完整评分记录，包含 C++ 标准输出。四个参考模型须合计复现 64 场。

| 记录 | SHA-256 |
|---|---|
| Lead 场景与协议 `matrix.json` | `255a78f5b4581a94fc83b6f6f19f432d7807ff51c27922bd73e656b347d298b9` |
| Lead 原始汇总 `summary.json` | `5213300a9a977ffda2436481075e44451614cae3a0f0186960dcaf2fd8105f32` |
| Horizon 场景与协议 `matrix.json` | `7b6c615f3eca42a472b1177db0917c77927bbcb3d736b518388925038583743e` |

## 新留出

每条路线在同一场景、指令、时长和路线种子下运行三种工况。
双沟之间的平台长 1.40 m。平地沿用平坦地形，更新指令和种子。
各模型的新留出包含 15 场双沟、6 场楼梯和 3 场平地。

| 路线 | 首个障碍起点 mm | 两沟宽度或台阶尺寸 mm | 速度 cm/s | 时长 s | 路线种子 |
|---|---:|---|---:|---:|---:|
| 双沟 1 | 1212 | 200、240 | 79 | 7 | 105401 |
| 双沟 2 | 1053 | 217、257 | 84 | 7 | 105402 |
| 双沟 3 | 1196 | 243、283 | 77 | 7 | 105403 |
| 双沟 4 | 945 | 259、299 | 82 | 7 | 105404 |
| 双沟 5 | 1129 | 275、315 | 80 | 7 | 105405 |
| 五级直梯 1 | 1070 | 高 50、踏深 320 | 57 | 6.8 | 105406 |
| 五级直梯 2 | 1070 | 高 80、踏深 320 | 57 | 6.8 | 105407 |
| 平地 | — | — | 73 | 6 | 105408 |

控制和物理步进均为 500 Hz，策略为 50 Hz。

- `clean` 不额外增加链路延迟。
- `combined` 增加传感与执行各 8 ms 延迟、4 ms 力矩时间常数、2 mrad 回差半宽及 0.0025 被动摩擦比例。
- `noise` 在 `combined` 上叠加 [感知扰动](stride_noise.py)，包括状态估计噪声、扫描噪声、缺测及遮挡。

噪声场次沿用 `profile="combined"` 以复用伺服校验，另有 `stress=true`，名称以 `_noise` 结尾。
统计时将其单列。每模型的 `gap_clean_holdout`、`gap_combined_holdout`、`gap_noise_holdout`
各有 5 场。直接用原始记录的 `profile` 计数会混合后两组。

## Linux 或 WSL 复现

在项目根目录使用上一轮冻结构建 `/tmp/g1_fusion_sil`、MuJoCo 4.0.1 和 ONNX Runtime 1.32.0。
完整重建需要保留 `runs/g1_step/data` 的 208 条轨迹、`runs/g1_stride/eval` 的控制元数据、
`runs/g1_fusion/eval` 的索引及冻结图、`runs/g1_lead` 的两组首次承重权重、原始评估与历史回放审计。
原始仿真运行目录通常由 Git 忽略。只有公开报告时可运行文末的评分表复算测试。

### 从历史数据重建

在产生新场次前完成以下四步。使用与 [Lead](LEAD.md) 相同的 Python 环境和原始字节，避免自动转换换行。
模型只读取 Step 和 Lead 历史记录。新试验不参与归一化、权重拟合、区间标定或脉冲辨识。

```bash
set -e
export MUJOCO_GL=egl OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 -B -m tools.train_residual
python3 -B -m tools.calibrate_uncertainty
python3 -B -m tools.identify_horizon --jobs 3
python3 -B -m tools.export_horizon
```

两个残差网络各训练 48 轮，区间模型与两组承重预测器配套。辨识用 20 条旧轨迹的单拍分叉生成 2 输入、
2 输出、8 拍响应表。导出器核验旧模型和配方摘要，分别生成 7 组新策略的两个种子。
已经完成的同名导出物会先做一致性检查。不同实现应在单独的实验目录生成新模型并重新冻结评估。

### 闭环与复跑

以下 Bash 命令依次写入 `runs/g1_horizon/eval`，每完成一个模型的 40 场便保存一次。
`--jobs 4` 在单个进程内并发运行场次。同一个输出目录应由单个进程写入。

```bash
set -e
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 -B -m pytest -q -p no:cacheprovider tests/test_eval_horizon.py tests/test_eval_lead.py tests/test_eval_fusion.py
python3 -B -m tools.eval_horizon --jobs 4 \
  --model base_s1=runs/g1_fusion/models/base_s1/perceptive.onnx \
  --model base_s2=runs/g1_fusion/models/base_s2/perceptive.onnx \
  --model lead_s1=runs/g1_lead/models/lead_s1/perceptive.onnx \
  --model lead_s2=runs/g1_lead/models/lead_s2/perceptive.onnx

models=()
for arm in horizon risk resid mpc riskresid riskmpc dynmpc; do
  for seed in s1 s2; do
    actor="${arm}_${seed}"
    models+=(--model "$actor=runs/g1_horizon/models/$actor/perceptive.onnx")
  done
done
python3 -B -m tools.eval_horizon --jobs 4 "${models[@]}"
python3 -B -m tools.eval_horizon --verify --full --rerun --jobs 4 > runs/g1_horizon/audit.json
```

`--verify` 只读检查场景、模型、逐拍时序与汇总。`--full` 强制要求 18 个模型齐备。
`--rerun` 使用冻结构建在临时目录逐场复跑，比对 CSV、伺服报告和标准输出。
审计 JSON 给出 `matrix_sha256`、`summary_sha256`、场数、拍数、历史复现数与原生复跑标志。

### 控制审计与展示

```bash
python3 -B -m tools.check_horizon --jobs 3
python3 -B -m tools.report_horizon
python3 -B -m tools.horizon_effort
python3 -B -m tools.horizon_divergence --jobs 1
python3 -B -m tools.horizon_pulse --jobs 2
python3 -B -m tools.horizon_survival
python3 -B -m tools.horizon_precision
python3 -B -m tools.horizon_demo
python3 -B -m tools.horizon_timing --contended
python3 -B -m tools.archive_horizon
python3 -B -m tools.horizon_review
```

- `check_horizon` 为 384 条新轨迹重建 50 Hz 输入。每场都用 500 Hz 原生输出校验轨迹、动作、关节目标与限幅。
  对双沟另用实际发出的指令复算 40 ms 预测，按本次策略自身的闭环历史统计区间覆盖率。
- `report_horizon` 要求完整原生复跑和逐帧审计都已通过。调用时加 `--require-gain` 可把没有合格候选的情况转换为退出码 2。
  固定准入条件见 [horizon_screen.json](horizon_screen.json)。所有条件都满足也只获得进一步验证资格。
- `horizon_divergence` 在同一批 Lead 观察上比较首次动作差异。看各策略自身运行结果时，以 `scores.csv` 为准。
- `horizon_effort` 在 400 组双沟配对中检查请求力矩与机械功，分别计算完整轨迹和双方都尚未触壁、触底或失稳的相同时间段。
- `horizon_pulse` 在冻结后的新双沟上撤销一次单足修正，判断旧脉冲响应对真实修正剂量和接触阶段的适用范围。
- `horizon_survival` 用原始决策时刻的未承重概率缩放 Z 预测，复用撤销试验的位移标签。这是看到本轮数据后的探索性复算。
- `horizon_precision` 在旧历史上研究有限精度对离散选择的影响，比较近最优候选混合。两个探索脚本都不改写冻结策略及主试验。
- `horizon_demo` 默认从 `/mnt/c/Windows/Fonts` 读取中文字体。动图展示事后选取的对照，不能用来估计通过率。
- `horizon_timing` 宜在主要仿真任务结束后单独运行。比较单线程 CPU 推理及同一逻辑核争用，前端重建另计。
- `archive_horizon` 输出两组完整候选的离线包，解压后用 `python run_horizon.py` 检查自带的输入和输出。
  `horizon_review` 在 `review/g1-horizon` 中生成浏览器离线页面，并把报告、明细和动图打包。
  两个 ZIP 均输出至 `runs/g1_horizon`，附有 SHA-256 校验文件。

只复核公开统计时，在项目测试环境中运行以下命令，无需原始模型或 WSL。

```bash
python -B -m pytest -q -p no:cacheprovider tests/test_report_horizon.py tests/test_horizon_policy.py
```

## 如何判读

双沟 `passed` 要求完成、满足速度与位置阈值、末秒双踝越过末沟。
`clean_pass` 进一步排除触壁和触底。平地按指令速度评分，楼梯另查首级承重、登顶和完整通过。
`summary.json` 的 `stats` 分列回归和留出，`paired` 列出 72 组同种子对照。
例如 `paired.horizon_s1_vs_lead_s1.gap_noise_holdout.clean_pass` 列出相对 Lead 新增与失去的无碰通过场次。
对 `fall`、`wall` 和 `pit`，`gained` 表示新增不良事件。

不同策略和扰动共用路线，720 场不能视为独立样本。应分别报告两种子和三种工况，区分通过与无碰通过。
如果根据留出结果选择策略或调参，需要另设未参与选择的路线验证。扰动参数尚未由目标设备标定。
