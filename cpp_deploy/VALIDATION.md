# G1 软件在环验证

> **后续进展**　[2026-12-13 对照实验与复现](PROGRESS.md) 补充了控制反馈、长时漂移、接收端超时、接触诊断和训练边界测试。本页保留第一轮基线数据。

2026-12-12 · 29 关节 · 934 维盲控与 997 维感知 · 无真机、无 DDS 收发

**建议把 934 维盲控作为平地回归基线，997 维继续作为感知实验分支。** 本次打通了从训练检查点到模拟电机的逐层复核。两者都能在平地直行，但都没通过全部扰动测试。修正导出的感知策略在第二道沟附近容易失败，不能沿用历史演示的通关结论。

[逐场结果 CSV](../review/g1-sil-2026-12-12.csv) 包含所有 107 场，含失败、对照和故障注入。新导出模型、轨迹与报告保存在本机 `runs/`，该目录不进入 Git。原训练检查点保留在 WSL。历史 [初审](../review/engineering-review.md) 以 `2a366fc` 为准。

## 1. 对齐到了哪里

| 复核对象 | 做法 | 本机结果 |
|---|---|---|
| 导出 | 两份原始检查点，五组输入，比较现行 PyTorch Actor、封装和 CPU ONNX Runtime | 最大动作绝对差 9.54 × 10⁻⁷ |
| 传感器到目标角 | 用 22 条确定性闭环记录逐拍重建 Python 历史和 C++ 回放，含提前跌倒片段 | 53,549 个控制周期。Python ORT、C++ 回放和记录中的动作与目标角最大差 0，策略拍打包观测差 0 |
| 训练策略对实录 | 重新加载 PyTorch 权重，用实录上一步动作独立重建 10 帧历史 | 5,359 个策略帧。动作最大差 2.86 × 10⁻⁶，目标角 1.67 × 10⁻⁶ rad，均小于 10⁻⁴ |
| 电机映射和时延 | Python 关闭 MuJoCo 内置执行器，按实录目标独立计算力矩，经 `qfrc_applied` 驱动 | 8 条轨迹、17,634 拍。关节角、速度、投影重力、角速度按 float32 对比差 0。161 个关节限幅事件的逐拍计数完全匹配 |
| 可重复性 | 新进程重复双模型平地基准、16 ms 延迟和过期注入 | 7 份 CSV 的 SHA-256 均与首轮相同 |
| 异步时序 | 主机实时时钟驱动 500 Hz 循环，50 Hz 工作线程接收观测后唤醒 | 16 场、39,770 拍。未观测到起拍比计划晚 ≥2 ms。独立推理基准 P99 为 1.491 / 1.451 ms |
| 故障 | 状态冻结、扫描冻结、乱序、未来帧、NaN/Inf、推理异常及线程停滞 | 三次物理冻结注入均按预期切到阻尼。原生单测和合成回放另验证故障锁存、重置与重启 |

只有保存 NPZ 的 22 场进入逐拍模型复核。回放使用相同输入，电机对照仍使用同一 MuJoCo物理引擎。独立闭环的长时间轨迹可以分离。异步起拍延迟、单次推理耗时和传感器到电机的总延迟是三种不同的指标。宿主机结果无法给出目标计算平台的实时保证。

## 2. 平地和双沟的实际表现

平地命令为 0.75 m/s，6 s。双沟为 0.80 m/s，7 s。两者横向、转向原始命令为零，目标高度 0.73 m。双沟区间为 [1.10, 1.36] m 与 [2.76, 3.06] m，坑深 1 m。

我为本轮仿真选择了如下判据，尚未经真机标定。跑满时长且无跌倒或控制器停机，全程最大横向偏移 ≤0.25 m，首秒后航向系平均前速与命令相差 ≤0.15 m/s，终点前进距离 ≥指令积分的 70%。双沟还要求末秒内双踝 x 均持续超过 3.06 m。踝点是代理指标，未证明全足净空。跌倒沿用项目的相对骨盆高度、倾斜与支撑足下沉判据，改为每 2 ms 检查，首个失败即停止。

| 测试集 | 934 盲控 | 997 感知 |
|---|---:|---:|
| 全部平地行走场次，含对照 | 22 场走完，19 场达标 | 30 场走完，27 场达标 |
| 无航向辅助 → IMU 短时航向保持，最大横偏 | 57.0 → 7.8 cm | 54.0 → 9.0 cm |
| 16 ms 总线延迟，平地平均速度 | 0.761 m/s | 0.761 m/s |
| 64 ms 总线延迟，平地平均速度 | 0.918 m/s，超差 | 0.920 m/s，超差 |
| 固定编码器偏差与陀螺仪偏差，种子 11 | 横偏 31.5 cm，超差 | 横偏 30.4 cm，超差 |
| 全部双沟场次，含对照 | 22 场均提前失败 | 30 场中 9 场走完并越沟，2 场同时达标 |
| 无附加延迟，双沟 | 2.290 s 在 x=1.790 m 失败 | 4.436 s 在 x=2.997 m 失败 |
| 16 ms 总线延迟，双沟 | 2.516 s 在 x=1.877 m 失败 | 2.026 s 在 x=1.326 m 失败 |

两个模型的试验数量不同，997 额外有扫描干预。扰动强度由工程假设给出，随机项只用 11、29、47 三个种子。上表的场次不能作为现实通关概率。独立验收脚本排除故意关闭航向、清零和乱序高程的对照。平地含 46 场行走和 3 场故障，**45/49 达标**。双沟以盲控作负对照，感知策略 **2/25 达标**。两组均有未通过项。

### 三个影响部署判断的发现

1. **修正导出会改变步态。** 原 997 ONNX 缺少基础潜变量的 `tanh`。同一 C++ 物理管线和 16 ms 双沟条件下，旧模型走满 7 s 至 6.103 m，只补 `tanh` 的对照在 1.320 m 失败，按检查点重导并恢复全精度映射后在 1.326 m 失败。三者对应 `runs/g1_archive_sil`、`runs/g1_tanh_only` 和 `runs/g1_validation`。不能按单次通关倒推哪套模型符合训练定义。修正后清零高程，平地、双沟的关节状态、命令、动作、目标角逐拍与盲控一致。
2. **64 ms 总线延迟未触发控制器超时，仍影响跟踪。** 输入与执行各 32 ms，策略动作保持还会增加 0–18 ms。在控制器侧动作来源最老为 50 ms，在电机侧最大年龄达 82 ms。60 ms 阈值只管控制器收到的状态、动作与控制节拍。尚未验证真实电机侧的指令过期处理。平地未见力矩饱和，双沟失败附近会出现较大力矩请求，不能据此认定饱和导致跌倒。
3. **感知数据分布不一致。** 旧训练包含几何组 0 和 2，实查训练场景组 0 为地形，组 2 包含本体视觉几何。CPU 默认立姿的几何复现有两束可能击中髋部。未测 GPU 训练全程自命中率。后续新训练默认仅用组 0，`--legacy-scan-groups` 可复现旧选择，写入 `training_scan.json`。本轮使用原权重，没有重训。997 当前输入仍是模拟射线高程，并未验证真实深度测量、遮挡或建图。

## 3. 共用哪些代码

- [前向计算与导出](../loco4d_policy.py) 共享基础编码器、残差和门控。4D 历史归一化统一使用 ±10 截断。旧盲控导出未覆盖该截断，极端输入行为可能变化。导出工具校验两份历史模型哈希，将原任务配置解析出的 29 个位置偏置、缩放和 PD 增益逐项对照存档三位小数，再写入全精度值。旧动作尺度最大相对舍入差约 0.67%。
- [仿真主循环](src/main_cpp_sim.cpp) → [短时航向保持](include/heading_hold.hpp) → [共享控制器](src/g1_realtime_controller.cpp) → [模拟电机](src/mujoco_backend.cpp)。部署候选的仿真和回放均调用 `step_impl`。虚拟时钟策略同拍返回，异步模式由工作线程返回，首个动作到来前保持默认姿态。三槽队列只传最新值。两个模式都要求回合开始时重置历史。
- 本体观测为骨盆系投影重力、角速度、29 个相对关节角、29 个关节速度、29 个上一步原始动作。10 帧按观测项分别展平，再接四维命令，感知版再接 7 行 × 9 列高程。关节按 ONNX 名称映射，不依赖 MuJoCo 内部数组恰好同序。重力仍由姿态真值合成，角速度取骨盆坐标系陀螺仪。世界系位移和速度仅用于评分。原始航向真值只在旧对照脚本显式使用。
- 接收端用当前关节反馈计算 `tau_ff + kp * (q_des - q) + kd * (dq_des - dq)`。按场景逐关节力矩范围截断，仅施加一次。仿真步后刷新派生量，避免新关节角拼接上一拍 IMU。启动时检查传动关系、2 ms 步长、增益、有限值与名称。当前模型力矩上限有 5、25、50、88、139 N·m 五档，仅代表本场景配置。
- 传感器、策略、扫描分别保留采集时间。状态和动作超过 60 ms、扫描超过 80 ms 时触发软件锁存。冻结于第 1 秒，最后一帧分别采于 998 / 980 ms，首次超龄为 1060 / 1062 ms。记录时间 `t` 为物理步结束时刻，比发命令晚 2 ms。故障时仿真在本地绕过队列，检查零刚度和阻尼指令后只再积分一拍。它没有验证真实断链后能否收到指令，也没有验证机器人能否在阻尼状态下站稳。

### 仿真假设

| 标识 | 具体干预 |
|---|---|
| `open` / `imu` | 无航向反馈 / 由重力投影与陀螺积分短时相对航向，显式转向时重置 |
| `lag4/8/16/24/64` | 总线毫秒数对半分给本体采集和目标传输。队列预填初始值 |
| `scan` | 扫描周期从 20 改成 40 ms，另加 30 ms 延迟，最大样龄 68 ms |
| `zero` / `shuffle` / `missing` | 同一 997 策略分别使用全零、固定随机置换、2% 点缺失并填入 −0.60 m |
| `bias` | 每关节整局固定偏置，均匀分布 ±0.01 rad。陀螺 z 轴加 0.01 rad/s |
| `noisy` | 高斯标准差依次为重力分量 0.005、角速度 0.02 rad/s、关节角 0.002 rad、关节速度 0.05 rad/s、扫描 0.01 m |
| `combined` | 8 ms 总线、低频延迟扫描和白噪声。盲控忽略扫描 |
| `heavy` / `slip` | 机器人各刚体质量与惯量同乘 1.1 / 滑动摩擦同乘 0.6 |
| `async` / `async_combined` | 按主机单调时钟调度的基准 / 组合扰动。超期可发生追赶，不模拟真实总线 |
| `stale` / `stale_scan` | 本体 / 扫描冻结，保留原始时间戳，另有 4 ms 执行延迟 |

## 4. 复现与排障

以下命令从本仓库根目录运行。使用 Linux 或 WSL，激活已有 SuperMimic 训练环境，确保本地源码在 Python 搜索路径最前面。实测为 GCC 13.3、Python 3.13、PyTorch 2.15.0、ONNX Runtime 1.32.0、MuJoCo 4.0.1，上游 SuperMimic 提交 `5fb92297ab4fe3d86629d9f0c635334791bb0d5f`。训练权重及上游源码未打包入本仓库。只加载可信来源的检查点。

```bash
# 本机 WSL 示例
cd "$(git rev-parse --show-toplevel)"
SM=$HOME/supermimic_ws/supermimic
source "$SM/.venv/bin/activate"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}" MUJOCO_GL=egl
ckpt="$SM/logs/SuperMimic-MaxCoord-G1"
build=$(mktemp -d)
out="runs/retest-$(date +%Y%m%d-%H%M%S)"
mkdir -p "$out"

bash cpp_deploy/build_sil.sh "$build"
python -m pytest -q tests
python -m tools.export_aligned --full-precision --checkpoint-root "$ckpt" --output-dir "$out/models"
python cpp_deploy/verify_replay.py --binary "$build/g1_replay" --models "$out"/models/*.onnx --output "$out/replay.json"
python -m cpp_deploy.run_sil --build-dir "$build" --models "$out"/models/*.onnx --output-dir "$out/sil" --record imu combined lag16 zero
report="$out/sil/summary.json"
python -m tools.verify_actor_traces --checkpoint-root "$ckpt" --models-dir "$out/models" --report "$report" --output "$out/models/actor_replay.json"
python -m tools.verify_motor_traces --models-dir "$out/models" --report "$report" --output "$out/models/motor_verification.json"
python -m tools.check_sil_evidence --models-dir "$out/models" --report "$report" --scene flat
python -m tools.check_sil_evidence --models-dir "$out/models" --report "$report" --scene gap
```

矩阵默认完整跑完并记录所有失败。`complete: true` 只表示执行完毕。验收命令输出未通过的模型、场景、干预与种子，有未通过项时返回 2。上面最后两条在当前基线上均应返回 2。快速回归可单独运行以下命令。

```bash
python -m cpp_deploy.run_sil --build-dir "$build" --models "$out"/models/*.onnx --output-dir "$out/smoke" --scenes flat --profiles imu lag16 stale stale_scan --record imu --require-pass
python cpp_deploy/verify_replay.py --binary "$build/g1_replay" --models "$out/models/perceptive.onnx" --trace "$out/sil/perceptive_gap_lag16_11.npz"
```

没有训练依赖时，安装 CPU PyTorch、pytest、NumPy、onnx、onnxruntime、mujoco，配合 CMake、Ninja 和 C++20 编译器可运行单测、构建和不带 `--models` 的合成回放，默认使用历史 ONNX。完整矩阵另依赖 mjlab 及上游任务。旧 [推理基准](verify_cpp_parity.py) 和 [独立闭环对照](verify_cpp_sim2sim.py) 已改为显式传 `--binary`、`--output-dir`，避免覆盖历史结果。

### 记录格式与证据位置

本机主矩阵为 `runs/g1_validation/summary.json`，伴随每场 500 Hz CSV 和选定的 NPZ。模型、检查点哈希、合成测试、训练策略与电机复核分别位于 `runs/g1_native/` 下的 `manifest.json`、`replay.json`、`actor_replay.json`、`motor_verification.json`。主机推理计时在 `runs/g1_host_benchmark/`。主矩阵 SHA-256 为 `9af5fbade7cb98e458fff278b24c2211b5a3b85ed8c7ea29685e5e11641f5d26`。

NPZ 的 `now_us` 从 0 开始每拍 +2000，`timestamp_us`、`scan_timestamp_us` 是同一时钟下的采集时刻，允许重复。`projected_gravity[N,3]`、`imu_ang_vel[N,3]`、`q[N,29]`（绝对角）、`dq[N,29]`、`cmd[N,4]`（经航向修正）和 `scan[N,63]` 对应控制器实际收到的输入。`joint_names` 对齐 ONNX。`raw_action`、`q_des` 均为传输延迟前的 float32 输出。未来接入真实记录时，必须另存原始包到达时刻与设备时间，按因果顺序重采样到此网格，不能用插值引入未来数据。缺扫描时间戳的旧轨迹无法检验扫描新鲜度。

## 5. 下一轮工程优先级

1. **先查动作到达时刻和估计漂移。** 在现有矩阵里加入带时间相关性的抖动、丢包与漂移，区分策略计算耗时和接收端实际动作年龄。先解决 `bias/11` 横偏以及 `lag64` 超速，再做长时直行、停走和转弯。现有阈值均为软件试验选择。
2. **用真实可获得的感知输入训练。** 固定新扫描过滤，增加延迟、遮挡和缺测掩码，区分缺测与深坑。重训前先核查自动重置、超时 bootstrap 与 GAE 跨回合问题。保留现在的失败轨迹，按不同起步相位、沟宽和速度做未参与调参的评测。
3. **建立下一层接口验证。** [Unitree 官方 MuJoCo 项目](https://github.com/unitreerobotics/unitree_mujoco) 提供 SDK2 仿真接口。后续先在隔离仿真环境核对 G1 的 `unitree_hg` 消息、关节索引、坐标系、时间戳与校验，再测通信链路。当前 [模拟适配器](include/unitree_sdk2_adapter.hpp) 只测试内存数据，不能据此认定 IDL、CRC 或模式位已对齐。
4. **有设备后再校准。** 先做只读采集与离线影子回放，测量传感噪声、固定偏差、延迟分布、驱动响应、死区、摩擦、力矩随转速和温度的变化。将实测分布写回仿真，保留独立实测日志复核。当前没有硬件操作、底层固件或实机稳定性的证据。
