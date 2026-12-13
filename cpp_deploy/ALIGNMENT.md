# G1 仿真与部署时序对齐

**当前决定是保留默认策略。** 新训练的物理模型更接近 C++ 部署仿真。细分到 2 ms 的延迟训练在两个种子上的收益方向相反，且双沟退化。建议用 `control_s1` 观察横偏，用 `timed_s2` 复现较高的直梯通过数，继续对照两者的失效工况。所有运行均在本机离线完成，未启用 DDS 或连接 G1。

[逐场得分](../review/g1-alignment/scores.csv) · [独立复核](../review/g1-alignment/summary.json) · [等待回放配对](../review/g1-waits/pairs.csv) · [物理对照](PHYSICS_PARITY.md) · [主机实测](HOST_TIMING.md)

## 同一策略为什么会得到两个结果

本机可打开 MP4（本机 `runs/g1_alignment/demo/comparison.mp4`） 或 GIF（本机 `runs/g1_alignment/demo/comparison.gif`）。示例特意选取发生变化的一组。`timed_s1` 以 0.51 m/s 接近 1.17 m 外的五级直梯，每级高 8 cm、深 34 cm。两路的传感、扫描和执行队列均不附加延迟。左侧同步推理在当前控制拍生效，7.9 秒结束时通过。右侧按实测等待序列采纳动作，在 4.094 秒跌倒。205 条输出中，190 条等 2 ms、14 条等 4 ms、1 条等 6 ms。两路都重跑并核对原始 CSV 的 SHA-256，画面来自 500 Hz 关节位姿，跌倒后保留末帧。见[渲染程序](../tools/wait_demo.py)。

## 改了什么，怎样核对

- [训练入口](../perceptive_wbc.py)新增可选的 `--transport step` 和 `--transport tick`，两组都用 Euler、100/50 次迭代上限、500 Hz 物理和 IMU 航向反馈、50 Hz 策略，沿用上一轮的承重奖励和扫描退化。旧训练命令不带该参数时保留原行为。
- [训练时序](../deployment_timing.py)在同一积分边界读取位置和速度，重建重力方向、陀螺、关节状态和航向。只延迟策略所见的本体状态。执行端在指定物理拍切换目标，PD 继续用当前反馈。起步保持默认位姿，历史缓存上一条已发出的网络动作。环境分别重置时清空对应目标和航向。GPU 测试直接核对了两段各 10 拍的实际位置目标和 3/8 个环境局部重置。
- [物理验证](../review/g1-physics-parity.json)使用 12 个上楼前接触平地的姿态，另设 12 个悬空对照，固定目标 20 ms。关闭额外延迟和随机化，Warp CPU 相对 C++ 直接力矩参考的接触关节速度 RMSE 从 0.0790 降至 0.000405 rad/s。固定迭代数、单改积分器也能重现主要差异。该实验没有覆盖台阶棱边撞击、真实驱动器或 GPU 上的长时间运动。
- [子步一致性](../review/g1-substeps.json)在平地对上一轮 S1 运行 49 种传感与执行组合，另测 0+20 ms。30,000 个物理拍的生效序号均正确。2,950 个非初始策略样本的本体观测和航向指令最大绝对差分别为 5.96×10⁻⁸、2.98×10⁻⁸。按生效序号索引 C++ 发出的目标与训练调度目标完全一致。这里没有直接测量任何硬件关节力矩。
- [C++ 等待回放](src/g1_realtime_controller.cpp)使用独立的虚拟时钟模式。`g1_cpp_sim --policy-waits FILE` 每次推理读取一个等待拍数，范围 1 至 9，放行时保留观测原始时间戳。采纳之前保持旧目标，之后再进入执行 FIFO。文件长度要覆盖指定仿真时长，超出部分不消费。不能同时启用 `--async` 或同步格式的 `--trace`。超过一个策略周期的阻塞、丢帧或覆盖要用异步故障实验另测。

## 训练与冻结评估

从[上一轮](ASCENT.md)的 S1 和 S2 第 128 轮分别加载 actor 和 critic，重新初始化优化器，冻结底座。配对种子为 4613 和 7481。每组训练 64 轮，128 个环境、每轮 24 步、两遍 PPO，四组共 786,432 条策略步。扫描延迟另取 0、20 或 40 ms。

`control` 只随机执行延迟，0 和 20 ms 各一半。`timed` 每个回合以 1/4 概率取 0+0 ms，1/4 取 8+8 ms，另外 1/2 在 0 至 12 ms 的 2 ms 网格独立抽取本体和执行延迟。两种设计的总时延期望均为 10 ms。按实际存活步数加权，两个对照分别为 8.70 和 9.55 ms，细粒度组为 9.63 和 10.07 ms。分布形状、延迟分配和实际均值都不同，不能把差异归因于分辨率这一个因素。主机等待序列仅用于独立回放。

| 策略 | 5 cm | 8 cm | 直梯通过 | 直梯跌倒 | 平地通过 | 双沟通过 | 双沟无碰壁触底通过 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 上一轮 S1 | 18/22 | 5/22 | 23/44 | 19 | 8/8 | 5/8 | 2/8 |
| 整拍 S1 | 21/22 | 8/22 | 29/44 | 14 | 8/8 | 3/8 | 0/8 |
| 2 ms S1 | 19/22 | 3/22 | 22/44 | 22 | 8/8 | 3/8 | 1/8 |
| 上一轮 S2 | 14/22 | 6/22 | 20/44 | 19 | 8/8 | 1/8 | 0/8 |
| 整拍 S2 | 19/22 | 11/22 | 30/44 | 13 | 8/8 | 0/8 | 0/8 |
| 2 ms S2 | 20/22 | 12/22 | 32/44 | 11 | 8/8 | 1/8 | 0/8 |

每套运行相同 60 场，[场景、扰动与判据](../tools/ALIGNMENT.md)在新模型评估前冻结。360 场原始 CSV 共 1,035,294 行，另用[独立程序](../tools/audit_alignment.py)重建包顺序、观测年龄、脚底承重和得分。上一轮、整拍、2 ms 组三者的直梯合计分别为 43/88、59/88、54/88。两种新方法都改变了积分、航向和训练量，与上一轮比较只能说明组合效果。

同一起点比较 2 ms 组与整拍组，S1 新过 1 场、丢 8 场，S2 新过 8 场、丢 6 场。按扰动拆开，同步无延迟 13/16 对 13/16，固定 8+8 ms 为 9/16 对 12/16，执行端抖动为 10/16 对 8/16，4 ms 力矩滤波为 3/8 对 6/8。直梯每场最大横偏的平均值，整拍 S1 约 17.1 cm，2 ms S2 约 25.5 cm。两种子和重复使用的地形组合不足以估计实机通过概率。

## 额外 288 场等待回放

在 WSL 两个逻辑 CPU 上，用上一轮 S1 在平地测得 1,200 个观测提交至控制器采纳的等待拍数。干净和延迟两组各 2 段，每段 300 次。延迟组的传感和执行各设 8 ms，扫描另设 20 ms。原生异步程序在延迟组从本体采样到命令首次接收的 P50/P99 是 18.022/27.957 ms，虚拟同步常规值为 16 ms。该测量包含本机调度，不能当成 G1 总线参数。

每套模型、每种链路重跑 8 个楼梯组合。同步、按 AB 顺序拼接、交换两段为 BA 各跑一次。AB 和 BA 复用相同测量，均按实际运行长度取前缀。只重放采纳等待的拍数，物理时钟仍为 2 ms，未重放墙钟迟到和追拍。使用新构建重跑的 48 个干净同步工况均与原冻结 CSV 逐字节一致。共核验 849,185 个控制拍。

| 模型 | 干净 同步 / AB / BA | 延迟 同步 / AB / BA | 三次全过的工况 |
|---|---:|---:|---:|
| 上一轮 S1 | 6 / 5 / 5 | 5 / 3 / 4 | 7/16 |
| 整拍 S1 | 6 / 6 / 6 | 4 / 3 / 3 | 7/16 |
| 2 ms S1 | 7 / 7 / 5 | 2 / 3 / 3 | 5/16 |
| 上一轮 S2 | 8 / 7 / 7 | 2 / 2 / 3 | 7/16 |
| 整拍 S2 | 7 / 5 / 5 | 2 / 5 / 6 | 6/16 |
| 2 ms S2 | 6 / 6 / 6 | 4 / 3 / 5 | 5/16 |

96 个模型与工况组合中，同步通过 59 个，三次全过 37 个。同步通过却在等待回放至少失败一次的有 22 个，其中 6 个两次都失败。反过来，8 个同步失败的工况在两次回放中都通过。这个实验说明落脚对时序敏感，无法推出增加延迟一定使成绩下降。

[逐组明细](../review/g1-waits/pairs.csv)中 `lost_any=1` 标出上述 22 组。`load_threshold` 表示两脚各自曾持续承重通过的最高共同门槛，0 表示至少一只脚未达到首阶条件，6 表示到达顶端平台。28 次由通过变失败的回放中，7 次为 0，9 次为 4，另有 1 次达到 6 仍未满足所有完成条件。门槛记录整段轨迹的进度，不能直接据此断定碰撞位置。

## 保存与复现

四组训练归档（本机 `runs/g1_alignment/G1-Alignment.zip`）约 248 MB，含四份感知 ONNX、训练状态、配置、时序统计及冻结评估摘要。解压后可从任意目录运行 `python smoke.py`，默认只使用离线样例。已另行解压、独立校验文件并验证四组各 29 维输出。续训依赖原始训练仓库和上一轮权重，环境状态会重新初始化。原始日志、回放、媒体和两套构建保存在 `runs/g1_alignment/`，不随模型 ZIP 打包。

以下命令在项目根目录的 WSL 训练环境运行。`/tmp/g1_showcase_build` 为当次冻结构建，`/tmp/g1_timing_replay` 为增加等待回放后的构建。两个版本的仿真程序及控制器库另存于 `runs/g1_alignment/simulators.tar.gz`，使用时仍需要匹配的 MuJoCo 与 ONNX Runtime 动态库。

```bash
export PYTHONPATH="$PWD" MUJOCO_GL=egl OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -B -m tools.audit_alignment --check
python -B -m tools.check_substeps --build-dir /tmp/g1_showcase_build --out runs/substeps-repeat.json
python -B -m tools.extract_waits --output-dir runs/waits-repeat
bash cpp_deploy/build_sil.sh /tmp/g1_timing_replay
python -B -m tools.replay_waits --build-dir /tmp/g1_timing_replay --out runs/replay-repeat
python -B -m tools.diagnose_waits --raw runs/replay-repeat --output-dir runs/pairs-repeat
python -B -m tools.wait_demo --build-dir /tmp/g1_timing_replay --output runs/demo-repeat
```

新训练请另建输出根，设置 `C` 为包含 `unified_flagship_g1` 的目录。新构建有独立哈希，应建立新评估矩阵。原始 `audit_alignment` 专门验证本轮冻结摘要。

```bash
A=runs/g1_ascent
R=runs/g1_alignment_repeat
bash tools/train_alignment.sh "$C" "$A" "$R"
python -B -m tools.export_alignment --checkpoint-root "$C" --source "$A" --root "$R"
python -B -m tools.eval_alignment --build-dir /tmp/g1_timing_replay --output-dir "$R/eval" \
  --model baseline_s1="$A/models/ascent_s1_long/perceptive.onnx" \
  --model baseline_s2="$A/models/ascent_s2_long/perceptive.onnx" \
  --model control_s1="$R/models/control_s1/perceptive.onnx" \
  --model timed_s1="$R/models/timed_s1/perceptive.onnx" \
  --model control_s2="$R/models/control_s2/perceptive.onnx" \
  --model timed_s2="$R/models/timed_s2/perceptive.onnx"
python -B -m tools.archive_timing --root "$R" --source "$A"
```

## 验证边界

本轮 WSL 的 240 项 Python 测试和 3 项 CTest 通过。[独立 ONNX 回放](../review/g1-waits/onnx_check.json)比较两套历史模型和四套新模型，合成输入下 Python 与 C++ 的原始动作和目标角最大差均为零，并通过时间戳、非有限输入及超时测试。

仍需区分编码器偏置作用在哪一侧。当前 mjlab 在观测与位置伺服两侧使用偏置，C++ 的 `--bias` 只扰动策略输入。下一轮优先验证首阶和第四级之后的接触、执行端带宽与编码器偏置，再用独立主机轨迹复测。已有[第三方 G1 台架拟合](ANCHOR_HISTORY.md)只能约束部分执行器参数。目标设备上的 IMU 安装、总线抖动、伺服响应、温升限幅与足底接触仍需实际测量。
