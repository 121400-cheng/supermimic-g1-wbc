# G1 扫描路由与步幅训练的离线评估

每个种子评估四个策略。基础对照 `default` 取自上次对照权重，专项策略 `specialist` 取自独立场地训练的落脚权重。
`route` 将两者按扫描结果组合，`plan` 在路由基础上继续训练。主比较为同种子的 `plan` 与 `route`，
另外保留与来源策略的逐场配对，便于检查组合后的退化。

追加的等预算消融在独立目录用同一套 53 场协议。最终报告将该目录内的 `plan_s1`、`plan_s2` 记为 `monitor_s1`、`monitor_s2`。见[包含消融、分支回放和感知退化的复现步骤](../cpp_deploy/STRIDE.md)。

## 评估矩阵

每个模型共 53 场，8 个模型共 424 场。报告时分别列出回归和留出，尤其区分双沟通过与无碰通过。
前一轮已用过的全部 39 场都归入 `regression`，其场景二进制、参数、时长、指令速度及随机种子保持原样。
四个旧模型在这些工况上的 156 份 CSV 和 156 份执行器报告逐一比对来源文件及其 SHA-256。
上轮曾标为 `new` 的路线也属于本轮回归。

新增 7 条 `holdout` 路线独立生成场景，每条各跑 `clean`、`combined` 一次，共 14 场。

| 类型 | 几何，单位 mm | 速度 cm/s | 时长 s |
|---|---|---:|---:|
| 双沟 | 首沟起点 1142，沟宽 198、238 | 79 | 7 |
| 双沟 | 首沟起点 972，沟宽 224、264 | 82 | 7 |
| 双沟 | 首沟起点 1193，沟宽 261、301 | 79 | 7 |
| 双沟 | 首沟起点 1088，沟宽 279、319 | 82 | 7 |
| 五级直梯 | 首级起点 1030，踏深 310，高 50 | 58 | 6.5 |
| 五级直梯 | 首级起点 1030，踏深 310，高 80 | 58 | 6.5 |
| 平地 | 相同类型的平地，独立生成，改变速度 | 68 | 6 |

双沟中间平台长 1.40 m。两条直梯与既有 C++ 仿真使用相同的跑道生成方法。
`clean` 无额外延迟和机械扰动。`combined` 使用 8 ms 传感延时、8 ms 执行延时、2 mrad 回差半宽、
0.0025 被动摩擦比例及 4 ms 力矩时间常数。回归另保留仅加 8 + 8 ms 延迟的 `fixed`。
同步策略 50 Hz，控制与物理步 500 Hz。这里的机械扰动为仿真假设，未在真实机器人上辨识。

## 读数

双沟和平地均按各场实际指令速度计算 `passed`。须完成全程、无跌倒和停机、横偏不超过 0.25 m，
首秒之后的航向平均速度距目标不超过 0.15 m/s，终点至少达到指令速度乘时长的 70%。
双沟还要求末尾 1 s 双踝持续越过第二道沟。直梯沿用既有承重、登顶及完成判据。
原评估默认速度目标的判定另存为 `reference_passed`，用以区分改判与轨迹改变。

双沟 `clean_pass` 需要通过且未检测到足部擦壁或触底。`no_contact` 只表示没有这两种接触。
其他场景为统一布尔字段，`wall`、`pit` 填假，`clean_pass` 等于 `passed`，只在双沟中解读无碰率。
`clean` 是链路条件，和是否擦壁相互独立。

`summary.json` 中 `models` 记录模型哈希和路径，`episodes` 保留逐场得分、原始 CSV 和执行器报告路径及哈希。
`stats` 包含 `regression`、`holdout`、`gap_regression`、`gap_holdout` 等分组。
`paired.plan_s1_vs_route_s1.gap_holdout.clean_pass` 列出相同工况上新增及失去的无碰通过。
对于跌倒、擦壁等不良事件，`gained` 表示新增不良事件。相同路线与不同链路的试验互相关联，不能视为独立训练种子。

## 在项目根目录复现

使用原 WSL 环境与 `/tmp/g1_servo_sil` 冻结构建。保留两批历史原始文件，避免对同一输出目录并发写入。
可将多个 `--model` 分批运行，已完成的同名模型仅校验文件。默认输出为 `runs/g1_stride/eval`。

```bash
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 -B -m pytest -q -p no:cacheprovider tests/test_eval_stride.py
python3 -B -m tools.eval_stride --jobs 3 \
  --model default_s1=runs/g1_foothold/models/control_s1/perceptive.onnx \
  --model default_s2=runs/g1_foothold/models/control_s2/perceptive.onnx \
  --model specialist_s1=runs/g1_foothold/isolated/models/contact_s1/perceptive.onnx \
  --model specialist_s2=runs/g1_foothold/isolated/models/contact_s2/perceptive.onnx
python3 -B -m tools.eval_stride --jobs 3 \
  --model route_s1=runs/g1_stride/models/route_s1/perceptive.onnx \
  --model route_s2=runs/g1_stride/models/route_s2/perceptive.onnx \
  --model plan_s1=runs/g1_stride/models/plan_s1/perceptive.onnx \
  --model plan_s2=runs/g1_stride/models/plan_s2/perceptive.onnx
python3 -B -m tools.eval_stride --verify --full --rerun --jobs 3 > runs/g1_stride/audit.json
```

`--verify` 从原始日志复算逐拍时序并对照 C++ 评估使用的评分函数，核验分组及配对。
`--full` 要求八个模型全部到齐。`--rerun` 另在临时目录重跑 C++ 并核对两种文件哈希和标准输出。
审核 JSON 含原始汇总及矩阵哈希、样本数和重放标志。冻结矩阵的 SHA-256 为
`8a8b9a81f497a8e9390db079e9ff1a9ea3b25a2a0b1227047d5e0a091c0a6a96`。
