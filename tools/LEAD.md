# G1 Lead 预测落脚与伺服补偿评估

这组实验分别检验预测落脚、伺服补偿，以及二者联合使用时的收益和退化。
[评估器](eval_lead.py) 只读取已导出的 ONNX 和历史记录，评估期间不拟合参数。
原始基准和 Fusion 沿用上一轮模型，五组策略各有 `s1`、`s2` 两个种子。
[伺服预测](lead_servo.py) 的系数来自历史 Step 仿真回归数据，
[模型导出](export_lead.py) 独立检查动作一致性和边界异常时的回退。

| 组别 | 输入维度 | 落脚依据 | 伺服补偿 |
|---|---:|---|---|
| `base` | 997 | 原始基准 | 关 |
| `fusion` | 999 | 融合沟沿与固定 100 ms 相位预测 | 关 |
| `plan` | 999 | 融合沟沿与首次承重预测 | 关 |
| `servo` | 999 | 融合沟沿与固定 100 ms 相位预测 | 开 |
| `lead` | 999 | 融合沟沿与首次承重预测 | 开 |

[控制分支](../lead_policy.py) 在相同的 999 维输入上读取本体历史、指令、扫描和两道沟沿坐标。
预测落脚使用首次承重的时间分布与位置估计。伺服补偿依据历史关节状态、历史动作和当前目标估计跟踪误差，
只沿已有修正方向增加提前量，附加量不超过 20 mrad 与原请求绝对值一半中的较小值，修正总幅值上限为 70 mrad。
这些限制针对落脚修正分量。实际关节跟踪与目标设备上的控制效果仍需实测。

## 400 场如何构成

每模型先跑 16 场回归，再跑 24 场留出。回归取自 [Fusion](FUSION.md) 的 8 条新路线，
保留 `clean` 和 `combined`，排除带 `stress=true` 的噪声场次。复用上一轮的场景二进制、指令、种子、
C++ 程序与控制器动态库。两个 `base` 和两个 `fusion` 模型各有 16 场需要逐场重现，
合计 64 场。每场检查原始 CSV、伺服报告的 SHA-256 和完整评分记录，包括 C++ 标准输出。

新留出每条路线均运行三种工况。同一路线的模型与工况共用场景、时长、速度和路线种子。
两道沟之间的平台长 1.40 m。平地沿用相同地形，更换指令速度和种子。

| 路线 | 首个障碍起点 mm | 两沟宽度或台阶尺寸 mm | 速度 cm/s | 时长 s | 路线种子 |
|---|---:|---|---:|---:|---:|
| 双沟 1 | 986 | 202、242 | 83 | 7 | 103101 |
| 双沟 2 | 1181 | 221、261 | 78 | 7 | 103102 |
| 双沟 3 | 1075 | 239、279 | 81 | 7 | 103103 |
| 双沟 4 | 1258 | 263、303 | 79 | 7 | 103104 |
| 双沟 5 | 1036 | 277、317 | 82 | 7 | 103105 |
| 五级直梯 1 | 1050 | 高 50、踏深 330 | 59 | 6.7 | 103106 |
| 五级直梯 2 | 1050 | 高 80、踏深 330 | 59 | 6.7 | 103107 |
| 平地 | — | — | 71 | 6 | 103108 |

物理与控制为 500 Hz，策略为 50 Hz。`clean` 无附加延迟。`combined` 使用传感和执行各 8 ms 延迟、
4 ms 力矩时间常数、2 mrad 回差半宽和 0.0025 被动摩擦比例。
`noise` 在 `combined` 上叠加[上一轮感知扰动](stride_noise.py)，含状态估计噪声、扫描噪声、缺测与遮挡。
原始记录中 `noise` 仍有 `profile="combined"`，另有 `stress=true`，名称以 `_noise` 结尾。
聚合统计将三组分开，每模型每组 8 场，其中双沟 5 场。

## Linux 或 WSL 复现

在仓库根目录使用 Fusion 冻结的构建 `/tmp/g1_fusion_sil`、MuJoCo 4.0.1 与 ONNX Runtime 1.32.0。
需要保留 `runs/g1_stride/eval`、`runs/g1_step/data`、`runs/g1_step/train`、`runs/g1_fusion` 原始记录和下方列出的模型文件。
先在独立副本生成训练、辨识和模型文件，已有冻结结果时可跳过这三步。模型导出拒绝覆盖已存在的目录。
两个评估写入命令依次运行。每个模型的全部 40 场完成后才追加到 `runs/g1_lead/eval/summary.json`。

```bash
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 -B -m pytest -q -p no:cacheprovider tests/test_eval_lead.py tests/test_eval_fusion.py
python3 -B -m tools.train_touchdown
python3 -B -m tools.lead_servo
python3 -B -m tools.export_lead
python3 -B -m tools.eval_lead --jobs 3 \
  --model base_s1=runs/g1_fusion/models/base_s1/perceptive.onnx \
  --model base_s2=runs/g1_fusion/models/base_s2/perceptive.onnx \
  --model fusion_s1=runs/g1_fusion/models/fusion_s1/perceptive.onnx \
  --model fusion_s2=runs/g1_fusion/models/fusion_s2/perceptive.onnx
python3 -B -m tools.eval_lead --jobs 3 \
  --model plan_s1=runs/g1_lead/models/plan_s1/perceptive.onnx \
  --model servo_s1=runs/g1_lead/models/servo_s1/perceptive.onnx \
  --model lead_s1=runs/g1_lead/models/lead_s1/perceptive.onnx \
  --model plan_s2=runs/g1_lead/models/plan_s2/perceptive.onnx \
  --model servo_s2=runs/g1_lead/models/servo_s2/perceptive.onnx \
  --model lead_s2=runs/g1_lead/models/lead_s2/perceptive.onnx
python3 -B -m tools.eval_lead --verify --full --rerun --jobs 3 > runs/g1_lead/audit.tmp &&
  mv runs/g1_lead/audit.tmp runs/g1_lead/audit.json
python3 -B -m tools.check_lead --jobs 3
python3 -B -m tools.report_lead
python3 -B -m tools.lead_pulse --mixed --jobs 2
python3 -B -m tools.lead_lag --jobs 2
python3 -B -m tools.archive_lead
python3 -B -m tools.lead_review
```

`--verify` 从原始记录重算评分、时序和分组。`--full` 要求十个模型齐全。
`--rerun` 用冻结构建在临时目录复跑全部场次，逐一比对 CSV、伺服和标准输出。
审计记录包括 `summary_sha256`、`matrix_sha256`、场数、拍数、历史复现数及原生复跑标志。
本轮 `matrix.json` 的 SHA-256 为 `255a78f5b4581a94fc83b6f6f19f432d7807ff51c27922bd73e656b347d298b9`。

已有附加试验结果时，给 `tools.lead_lag` 加 `--verify` 可从磁盘复核。评估器先校验原生构建的摘要，重新编译后应先确认与上一轮一致。
动图已随项目保留。可用 `MUJOCO_GL=egl python3 -B -m tools.lead_demo --output runs/g1_lead/demo` 在新目录重渲染。字体默认读取 WSL 挂载的 Windows 目录，换平台时可传入 `--fonts`。重建展示包前需将同一次主试验的 `comparison.gif` 和 `demo.json` 放到 `review/g1-lead`。

不依赖原始日志的检查可运行 `python3 -B -m pytest -q tests/test_lead_review.py tests/test_lead_policy.py`。展示包解压后打开 `index.html`。模型包解压后安装 NumPy 与 ONNX Runtime，运行 `python run_lead.py`。模型包只包含两个 Lead 试验模型及相关参考文件。

## 结果判读

双沟的 `passed` 检查完整通过、速度、进度、侧向偏移与末秒双踝越沟情况，
`clean_pass` 还要求全程未触壁、未触底。平地按目标速度评分，楼梯单独检查首级承重、登顶与完整通过。
`stats` 按模型、路线、扰动和数据分组汇总，`paired` 提供同种子内共 20 组配对。

- 比较 `plan` 与 `fusion`、`lead` 与 `servo`，判断预测落脚在有无补偿时的影响。
- 比较 `servo` 与 `fusion`、`lead` 与 `plan`，判断补偿在两种落脚方式下的影响。
- 例如 `paired.lead_s1_vs_fusion_s1.gap_noise_holdout.clean_pass` 给出新增和失去无碰通过的场次。
  对 `fall`、`wall` 或 `pit`，`gained` 表示新增不良事件。

请区分回归与留出、各策略种子和三种工况。两个种子与三种扰动共用几何，400 场不能视作独立样本。
若据此调参，应将这些路线转作回归并另设留出。当前证据仅限上述仿真条件。

[验收规则](lead_screen.json) 对三个候选分别与 Base、Fusion 比较。回归、新双沟主试验、感知退化三组均要求通过不减少、跌倒与停机不增加，平地和楼梯的日志应逐场一致。主试验要求新增至少一次无碰通过，其余组无碰通过不减少。`python3 -B -m tools.report_lead --require-gain` 在没有候选达标时返回 2。补偿的增量判定只比较匹配的两组策略，不含额外时序压力试验，不能单独作为切换策略的依据。

[单拍试验](lead_pulse.py) 以 `--mixed` 运行时，Fusion 和 Plan 分别撤去首次达到 10 mrad 的前后修正，Servo 和 Lead 只撤去首次达到 5 mrad 的额外补偿。只在当时未承重的脚上选择，始终保留抬脚。不要把两种干预合并计算。各分支保留自己后续的闭环响应。两支均在 160 ms 内未承重时，承重前的位移字段留空。
