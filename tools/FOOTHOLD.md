# G1 双沟落脚评估

本轮在 CPU 上离线运行 997 维策略、C++ 控制器和 MuJoCo，使用 500 Hz 物理步与 50 Hz 策略更新。
每个模型 13 条路线、每条 3 种链路，共 39 场。两组初始模型及各自的对照、落脚训练模型合计 234 场。
同一路线上的链路变体共享场景，统计时应保留配对关系。只有两个训练种子，结果不能作为真机安全性或可靠性估计。

本页记录第一版 234 场的冻结设计。后续修正训练地形后又用相同矩阵独立评估四个模型，共 156 场。[完整 2×2 对照和复现命令](../cpp_deploy/FOOTHOLD.md)汇总两批 390 场，另存的 78 场中间统计已包含在第二批中。

## 冻结设计

| 首沟宽 mm | 第二沟宽 mm | 首沟起点 mm | 相对 1100 mm 偏移 | 指令 cm/s | 分类 |
|---:|---:|---:|---:|---:|---|
| 215 | 255 | 1205 | +105 | 80 | 回归 |
| 245 | 285 | 1045 | −55 | 80 | 回归 |
| 270 | 310 | 1135 | +35 | 80 | 回归 |
| 190 | 230 | 955 | −145 | 77 | 新增 |
| 207 | 247 | 1175 | +75 | 83 | 新增 |
| 230 | 270 | 1065 | −35 | 77 | 新增 |
| 252 | 292 | 1235 | +135 | 83 | 新增 |
| 285 | 325 | 1015 | −85 | 77 | 新增 |

中间平台长 1.40 m。每次双沟仿真 7 s，平地 0.75 m/s 跑 6 s。
5 cm 和 8 cm 直梯各有两条路线，均为五级、踏深 32 cm。旧路线首级距起点 89 cm、速度 61 cm/s，
新路线首级距起点 110 cm、速度 55 cm/s。平地、三条旧双沟和两条旧楼梯均复用上轮冻结的场景二进制、参数、种子和时长。
“新增”只表示此前的执行器适应评估未包含该路线。

| 链路 | 传感与执行延时 | 附加模拟执行器扰动 |
|---|---|---|
| `clean` | 0 + 0 ms | 无 |
| `fixed` | 8 + 8 ms | 无 |
| `combined` | 8 + 8 ms | 回差半宽 2 mrad、被动摩擦比例 0.0025、力矩时间常数 4 ms |

扰动值沿用上轮设定，尚未从实体电机辨识。仿真使用同步策略，不包含主机异步推理等待。
平地和双沟启用反馈及扫描掩码，楼梯沿用上一轮的直梯控制方式。

## 复现

在项目根目录使用原 WSL 环境，保留 `runs/g1_adaptation/eval` 及原模型。
默认构建目录为 `/tmp/g1_servo_sil`，默认输出为 `runs/g1_foothold/eval`。
首批两组基准使用上轮各自种子的 robust 权重。后续可逐一追加模型，避免对同一个评估目录并发写入。

```bash
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 -B -m pytest -q -p no:cacheprovider tests/test_eval_foothold.py tests/test_foothold_speed_check.py
python3 -B -m tools.eval_foothold --jobs 3 \
  --model base_s1=runs/g1_adaptation/models/robust_s1/perceptive.onnx \
  --model base_s2=runs/g1_adaptation/models/robust_s2/perceptive.onnx
python3 -B -m tools.eval_foothold --verify --jobs 3
python3 -B -m tools.eval_foothold --jobs 3 \
  --model control_s1=runs/g1_foothold/models/control_s1/perceptive.onnx \
  --model contact_s1=runs/g1_foothold/models/contact_s1/perceptive.onnx \
  --model control_s2=runs/g1_foothold/models/control_s2/perceptive.onnx \
  --model contact_s2=runs/g1_foothold/models/contact_s2/perceptive.onnx
python3 -B -m tools.eval_foothold --verify --full --jobs 3
python3 -B -m tools.foothold_speed_check --full --output review/g1-foothold-speed.json
python3 -B -m tools.eval_foothold --verify --full --rerun --jobs 3
```

`matrix.json` 固定工况、场景哈希、软件版本、前次报告和执行文件指纹。
本轮冻结文件的 SHA-256 为 `3b76a590e5bfeed8f5ea71590a2061a6e08afcc6f1b9401f0d918a19d50baaa9`。
复用同名模型时检查哈希。每增加一个完整模型，更新一次 `summary.json`。
`complete` 只代表已列出的模型各跑完 39 场。交付总表需用 `--full` 检查全部 6 个模型。
`--verify` 读取原始 CSV、执行器 JSON 和 ONNX，重算得分、统计、配对、元数据及独立的逐拍时序，
并比较基准与上轮同工况的 CSV 及执行器 JSON 哈希。`--rerun` 另在临时目录重跑 C++，
核对新生成的 CSV、执行器 JSON 和标准输出。执行器激活次数的原始来源为 C++ 计数器。

## 读数与基准

`stats` 按模型汇总，`paired` 在同种子、同工况内给出每项指标由假变真和由真变假的列表。
对跌倒、沟壁接触等指标，`gained` 表示新增不良事件。每种链路各有单独分组。
`gap_regression` 为 9 场旧双沟，`gap_new` 为 15 场新双沟。

双沟 `passed` 继承 `eval_ascent.score` 和 `run_sil.summarize`。
须完成全程、无跌倒和停机、横偏不超过 0.25 m，最后 1 s 双踝均在第二道沟后方。
沿用固定 0.80 m/s 评分目标，去掉首秒的航向平均速度与该值相差不超过 0.15 m/s，终点至少 3.92 m。
实际控制指令按表发送。按每条实际指令另算速度和终点门槛，两个基准的 48 场双沟均无判定变化。
`clean_pass` 还要求全程未检测到脚与沟壁或沟底接触。`no_contact` 本身不保证完成。
`drop` 是足部下落触发的失败，可能先于沟底接触出现。楼梯保留双脚首级承重、双脚登顶和完整通过三项判据。

`foothold_speed_check` 独立读取双沟 CSV，核对文件及原判据，再将速度目标改为各场指令，
并将终点门槛按 `0.70 × 7 s × 指令速度` 计算。77、80、83 cm/s 对应 3.773、3.920、4.067 m。
其他条件和轨迹保持不变。输出中 `fixed` 和 `command` 是两种评分口径，适用于所有链路。
`changed` 逐条列出判定变化，避免相反方向的变化被总数抵消。`paired` 比较同种子的落脚训练与对照。
不带 `--full` 时可核对当前已完成的任意批次，不带 `--output` 时只打印 JSON。

| 基准 | 全部通过 | 平地 | 楼梯 | 旧双沟 | 新双沟 | 双沟无碰通过 | 双沟擦壁 | 全部跌倒 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| base_s1 | 19/39 | 3/3 | 8/12 | 3/9 | 5/15 | 0/24 | 24/24 | 20/39 |
| base_s2 | 19/39 | 3/3 | 7/12 | 2/9 | 7/15 | 1/24 | 23/24 | 17/39 |

基准共 197735 个物理步。两组各 18 场旧工况，36 场的原始 CSV 与执行器报告均与上轮匹配。
