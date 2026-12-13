# G1 抬脚与落点评估

这组试验在原 C++ MuJoCo 环境中比较三个方案，每种两个种子。每个模型 55 场，
共 330 场。主比较为同一种子、同一工况下的 `step` 与 `lift`。
再分别与 `base` 比较，检查新增抬脚和落点控制的收益与退化。

| 组别 | 模型 |
|---|---|
| `base_s1`、`base_s2` | 上轮 `default_s1`、`default_s2` 的原始 ONNX |
| `lift_s1`、`lift_s2` | 相位抬脚 |
| `step_s1`、`step_s2` | 在相位抬脚上加入显式落点控制 |

## 设计与计分

沿用上轮标为 `regression` 的 39 场及其原始场景、参数、时长和种子。上轮 14 场留出不参与本轮计分。
两个参考模型在回归集上的 78 份 CSV、78 份执行器报告和各项评分均与上轮逐一比对。
留出集在评估侧独立生成 8 条路线，每条运行 `clean`、`combined` 两种链路，合计 16 场。
不得根据这些留出工况的结果调参后仍将其作为新的留出证据。

| 留出路线 | 首个障碍起点 mm | 两沟宽度或台阶尺寸 mm | 指令速度 cm/s | 时长 s |
|---|---:|---|---:|---:|
| 双沟 1 | 1008 | 193、233 | 76 | 7 |
| 双沟 2 | 1248 | 212、252 | 84 | 7 |
| 双沟 3 | 1091 | 237、277 | 81 | 7 |
| 双沟 4 | 1163 | 257、297 | 78 | 7 |
| 双沟 5 | 937 | 283、323 | 84 | 7 |
| 五级直梯 1 | 1140 | 高 50、踏深 350 | 56 | 7.3 |
| 五级直梯 2 | 1140 | 高 80、踏深 350 | 56 | 7.3 |
| 变速平地 | — | — | 72 | 6 |

两沟间的平台长 1.40 m，边界从编译后的场景复核。物理与控制为 500 Hz，同步策略为 50 Hz。
`clean` 不增加链路延迟。`combined` 采用传感和执行各 8 ms 延迟、2 mrad 回差半宽、
0.0025 被动摩擦比例、4 ms 力矩时间常数。回归集另包含仅加两段延时的 `fixed`。
这些扰动取值为仿真假设，不能据此推断真实机器人表现。

沿用 [上一轮评分口径](STRIDE.md)。平地和双沟按各自指令速度考核速度偏差和终点距离。
双沟 `passed` 要求完整通过且末秒双踝均已越沟，`clean_pass` 还要排除足部擦壁、触底。
仅在双沟分组中解读无碰通过。直梯保留双脚首级承重、双脚登顶及完整通过。
`reference_passed` 只用于追溯旧版固定速度口径。

## WSL 复现

使用项目根目录与原 CPU 构建 `/tmp/g1_servo_sil`。所需原始参考数据位于
`runs/g1_stride/eval`。默认写入 `runs/g1_step/eval`，不同模型可以依次追加，
请避免多进程同时写同一个结果目录。

```bash
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 -B -m pytest -q -p no:cacheprovider tests/test_eval_step.py
python3 -B -m tools.eval_step --jobs 3 \
  --model base_s1=runs/g1_foothold/models/control_s1/perceptive.onnx \
  --model base_s2=runs/g1_foothold/models/control_s2/perceptive.onnx
python3 -B -m tools.eval_step --jobs 3 \
  --model lift_s1=runs/g1_step/models/lift_s1/perceptive.onnx \
  --model step_s1=runs/g1_step/models/step_s1/perceptive.onnx \
  --model lift_s2=runs/g1_step/models/lift_s2/perceptive.onnx \
  --model step_s2=runs/g1_step/models/step_s2/perceptive.onnx
python3 -B -m tools.eval_step --verify --full --rerun --jobs 3 > runs/g1_step/audit.json
```

`matrix.json` 的 SHA-256 为 `6437ac1f935ae3c6e70f2054273324c94a4837373f7122a8d284adf7a2e75396`。
`summary.json` 中 `stats` 按模型分组，`paired.step_s1_vs_lift_s1.gap_holdout` 等给出逐项增减。
`gained` 表示指标由假变真，对跌倒或擦壁即新增不良事件。
`--verify` 从原始数据重算得分，核验元数据、逐拍时序和配对。`--full` 要求六个模型均已完成。
`--rerun` 在临时目录另行重放，核对 CSV、执行器报告与标准输出。
判断效果时应分列回归和留出，并说明两个种子各自的表现。

## 感知退化与归档

六个模型评估结束后运行 `python3 -B -m tools.step_noise --jobs 2`，
在 8 条留出路线的 `combined` 链路上逐一增加传感噪声、缺测和遮挡，得到 48 个配对样本。
状态估计的独立零均值高斯噪声标准差依次为重力投影分量 0.005（随后归一化）、
角速度 0.02 rad/s、关节位置 0.002 rad、关节速度 0.05 rad/s。
扫描噪声标准差为 0.01 m，读数限于 −0.60 至 0.50 m。每格独立缺测概率 2%，
每帧另有 15% 概率随机遮挡 3×3 区域。所有路线均使用扫描掩码，原楼梯对照未启用该项。
失效格保留最近有效值至多 40 ms，随后归零。这些条件同时生效，不能从总变化中识别单一原因。

每场复跑核对 CSV、伺服报告、C++ 输出和二进制轨迹。使用同一个模型自身的传感与历史动作，
分别推理该模型和配对的原始基准，按相位网络独立重构关节修正。扫描判据命中和实际动作修正分别计数。
`max_deployed_delta_rad` 比较同一拍有无修正的目标，`max_step_rad` 比较相邻策略拍。
逐场结果位于 `runs/g1_step/noise/summary.json`，摘要位于 `review/g1-step/noise.json`。

生成审核和决策报告后运行 `python3 -B -m tools.archive_step`。默认生成
`runs/g1_step/G1-Step.zip` 和相邻的 `.sha256` 文件。解压后在包内执行
`python smoke.py --verify` 核对文件，`python smoke.py` 测试六个 ONNX，
`python phase_smoke.py` 验证两个相位网络和动作重构。后两项为 CPU 单帧验证。
