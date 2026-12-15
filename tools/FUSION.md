# G1 双沟边界时序融合评估

本轮检验一个假设。保持 Step 的相位网络、抬脚与落点增益不变，用最近几帧扫描估计沟沿位置，能否减少脚擦壁或触底，同时保持平地和楼梯表现？主比较在同一种子、同一工况下进行，比较 `fusion` 和 `step`。两者也分别与原始 `base` 比较。

## 模型与输入

| 模型 | 输入维度 | 沟沿位置的来源 |
|---|---:|---|
| `base_s1`、`base_s2` | 997 | 原始基准，无显式落点修正 |
| `step_s1`、`step_s2` | 997 | Step v1 单帧扫描 |
| `fusion_s1`、`fusion_s2` | 999 | 前 997 维不变，末两维为近沿和远沿相对骨盆的前向距离，单位 m |

[导出工具](export_fusion.py) 校验 Step 发布包和模型摘要，保留原权重，修改 ONNX 中两个沟沿坐标的来源。
它用旧回归数据检查单帧坐标能否逐值复现 Step 动作，并与 [NumPy 独立实现](../fusion_policy.py) 比较。
三组都输出 29 维动作，控制字段按原关节顺序、默认位置、动作比例、刚度和阻尼逐字节核对。

[C++ 前端](../cpp_deploy/include/edge_history.hpp) 在 50 Hz 观测时刻处理 7×9 高度图。它从中间五行寻找连续低洼列和出口支撑面，
按前进指令速度与采样时间把历史边界平移到当前时刻，最多使用 80 ms 内的五份不同采样。
重复时间戳不会多次加权，间隔超过 40 ms 会重置历史。最新扫描超过 60 ms、缺少有效边界等情况下返回 `(-9, -9)`。
若边界顺序错误，或相对单帧估计偏移超过 0.35 m，ONNX 回退到基准动作。
速度跟踪误差和侧滑可能使补偿产生偏差。场景几何只用于造景与评分，前端不读取真实沟沿坐标或实际前进速度。

## 冻结工况

每模型 40 场，六个模型共 240 场。前 16 场继承 [Step](STEP.md) 的全部留出场景并改作回归。
原有四个基准的 64 场逐场比对历史 CSV、伺服报告的 SHA-256 和完整评分记录，包括 C++ 标准输出。
新留出包含下表 8 条路线，每条以相同的场景、速度、时长与随机种子运行三次，合计 24 场。
路线一旦用于调参，后续比较应将它们归为回归集。

| 路线 | 首个障碍起点 mm | 两沟宽度或台阶尺寸 mm | 速度 cm/s | 时长 s | 路线种子 |
|---|---:|---|---:|---:|---:|
| 双沟 1 | 1226 | 196、236 | 79 | 7 | 100901 |
| 双沟 2 | 1027 | 218、258 | 77 | 7 | 100902 |
| 双沟 3 | 1154 | 241、281 | 82 | 7 | 100903 |
| 双沟 4 | 963 | 266、306 | 80 | 7 | 100904 |
| 双沟 5 | 1117 | 281、321 | 83 | 7 | 100905 |
| 五级直梯 1 | 1080 | 高 50、踏深 340 | 57 | 7 | 100906 |
| 五级直梯 2 | 1080 | 高 80、踏深 340 | 57 | 7 | 100907 |
| 平地 | — | — | 74 | 6 | 100908 |

两沟之间的平台长 1.40 m。控制与物理步进均为 500 Hz，策略同步运行于 50 Hz。

- `clean` 不额外注入链路延迟。
- `combined` 增加传感与执行各 8 ms 延迟、4 ms 力矩时间常数、2 mrad 回差半宽和 0.0025 被动摩擦比例。
- `noise` 在 `combined` 上叠加 [感知退化](stride_noise.py)，包括状态估计和扫描噪声、2% 单格缺测及每帧 15% 概率的 3×3 遮挡。楼梯同时启用扫描掩码。这组试验不能分辨各项扰动的独立影响。

为保持伺服和时序校验一致，压力场次在 `matrix.json` 和原始记录里沿用 `profile="combined"`，额外标记 `stress=true` 且名称以 `_noise` 结尾。
统计时将其单列，避免重复计数。例如每模型的 `gap_combined_holdout` 和 `gap_noise_holdout` 分别有 5 场。

## Linux 或 WSL 复现

在项目根目录使用 MuJoCo 4.0.1 和 ONNX Runtime 1.32.0。完整复现需要原始
`runs/g1_step/eval`、`runs/g1_step/data` 和 `releases/g1-step-v1/G1-Step.zip`。
构建可执行文件和动态库后，首次评估会固定本轮构建的 SHA-256。已有模型目录时跳过导出。
评估支持按模型追加，单个目录只运行一个写入进程。

```bash
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 -B -m pytest -q -p no:cacheprovider tests/test_eval_fusion.py
bash cpp_deploy/build_sil.sh /tmp/g1_fusion_sil
python3 -B -m tools.export_fusion
python3 -B -m tools.eval_fusion --jobs 3 \
  --model fusion_s1=runs/g1_fusion/models/fusion_s1/perceptive.onnx \
  --model step_s1=runs/g1_fusion/models/step_s1/perceptive.onnx \
  --model base_s1=runs/g1_fusion/models/base_s1/perceptive.onnx \
  --model fusion_s2=runs/g1_fusion/models/fusion_s2/perceptive.onnx \
  --model step_s2=runs/g1_fusion/models/step_s2/perceptive.onnx \
  --model base_s2=runs/g1_fusion/models/base_s2/perceptive.onnx
python3 -B -m tools.eval_fusion --verify --full --rerun --jobs 3 > runs/g1_fusion/audit.tmp &&
  mv runs/g1_fusion/audit.tmp runs/g1_fusion/audit.json
```

`--verify` 只读检查模型、场景、控制字段与逐拍时序，重算评分和配对。
`--full` 要求六个模型齐全。`--rerun` 额外用冻结的构建在临时目录复跑，逐场比对 CSV、伺服报告和标准输出。
审计 JSON 给出 `summary_sha256`、`matrix_sha256`、`episodes`、`ticks`、`regression_matches` 和 `native_regenerated`。
独立测量 CPU 推理可执行 `python3 -B -m tools.fusion_latency`。计时范围限于预热后的 Python ONNX Runtime 调用，未覆盖扫描处理、传输与执行。

## 读取结果

在 `runs/g1_fusion/eval/summary.json` 中分别检查每个种子的 `stats` 和 `paired`。
平地与双沟按实际指令速度检查跟踪与终点距离。双沟 `passed` 还要求末秒双踝均已越过末沟，
`clean_pass` 进一步排除擦壁和触底。楼梯单独检查完整通过、双脚首级承重及双脚登顶。
例如 `paired.fusion_s1_vs_step_s1.gap_noise_holdout.clean_pass` 列出同一路线上新增和失去的无碰通过。
对 `wall`、`pit`、`fall` 等不良事件，`gained` 意味着新增问题。

两个模型种子共享路线，三组工况也共享几何。应报告各组分母、增减场次和失效类型，
避免把 240 场视为独立物理试验。扰动参数尚无目标设备标定，结果仅支持仿真范围内的比较。

## 分层复核

仅克隆仓库时可运行以下检查。第一项从已归档的分场结果重算判定，第二项用临时生成的 ONNX 验证真实 C++ 接口。需要 Python 3.11 以上、项目测试依赖和已构建的 `g1_replay`。合成图只用于输入输出测试。

```bash
python3 -B -m pytest -q tests/test_fusion_review.py tests/test_fusion_policy.py tests/test_fusion_pulse.py
python3 -B -m tools.smoke_fusion --binary /tmp/g1_fusion_sil/g1_replay
```

已有完整本地试验时，可依次核对下列项目。脚本默认写到 `review/g1-fusion`，复测会更新本地报告。推理计时应单独运行。两组探针和 GIF 都使用已经计过分的路线。

```bash
python3 -B -m tools.verify_fusion_replay
python3 -B -m tools.check_fusion --jobs 3
python3 -B -m tools.report_fusion
python3 -B -m tools.fusion_delay --jobs 2
python3 -B -m tools.fusion_latency
python3 -B -m tools.fusion_pulse --jobs 2
python3 -B -m tools.archive_fusion
MUJOCO_GL=egl python3 -B -m tools.fusion_demo --output runs/g1_fusion/demo
```

- 已有 `runs/g1_fusion/delay` 时给 `fusion_delay` 加 `--verify`。GIF 工具需指定可用的字体目录，默认使用 WSL 挂载的 Windows 字体。另选空输出目录可避免覆盖已归档动图。
- `report_fusion --require-gain` 在性能门槛未达标时返回 2，普通报告命令允许记录负结果。新双沟相对两个参照都要求多一次无碰通过，回归与噪声组要求无碰通过不减少。每组都要求通过不减少、跌倒不增加、平地与楼梯日志逐场一致。通过也只意味着可以进一步仿真。
- `fusion_pulse` 在临时目录给图加一次性动作替换，取首次未承重且前后修正绝对值至少 10 mrad 的脚。先核对未修改轨迹及动作，再逐决策核对分支上只有一次动作与同历史原策略不同，且仅改变该侧髋和踝俯仰。每个分支跑两遍，核对完整记录与伺服输出。测试图不会进入模型包。
- `runs/g1_fusion/G1-Fusion.zip` 解压后可直接运行 `python run_fusion.py`。它用 NumPy 和 ONNX Runtime 核验两个模型的短记录，无需完整仿真环境。完整闭环数据、控制器及原训练工程仍需另外保留。
