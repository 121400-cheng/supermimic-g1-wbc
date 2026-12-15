# SuperMimic G1 · 人形机器人全身控制

从全向行走、负载适应到连续跨沟，研究 Unitree G1 在感知延迟、执行器动态和接触切换下如何稳定落脚。项目包含训练代码、ONNX 策略、C++20 控制器和 MuJoCo 闭环评估。

**[36 组实验与视频](STAGES.md)　·　[模型下载](#模型与代码)　·　[最新实验报告](cpp_deploy/PULSE.md)　·　[复现方法](tools/PULSE.md)　·　[研究记录](RESEARCH.md)**

[![G1 Pulse 两组同场仿真，左侧仅等待，右侧联合补偿。先展示动态驱动下的改善，再展示链路抖动下的退步。](docs/media/stages/pulse.gif)](docs/media/stages/pulse.mp4)

**同一条双沟路线，两种结果。** 左侧只等待 6 ms，右侧同时补偿规划时间与收包响应。动态驱动下，右侧从跌倒变为通过。换成带抖动的链路，结果反转。[高清 MP4](docs/media/stages/pulse.mp4) · [轨迹来源与校验](docs/media/stages/pulse.json)

> 所有行走画面和闭环结果均来自仿真。公开设备数据仅用于离线辨识。尚未在目标 G1 真机验证，实验策略未设为默认部署。

## G1 Pulse 的结果

在五条新地形上分别测试五种链路条件和两组策略种子。每行 50 场，按相同条件配对。

| 规划与执行方案 | 通过 | 无碰通过 | 跌倒 | 前馈大跳变¹ | 首段关节误差² |
|---|---:|---:|---:|---:|---:|
| Accord 零等待基准 | 27 | 2 | 19 | 123 | 442.16 mrad |
| 仅等待 6 ms | 29 | 2 | 19 | 142 | 463.27 mrad |
| 等待 6 ms，补偿规划时间 | 26 | 2 | 19 | 151 | 462.72 mrad |
| **等待 6 ms，联合补偿** | **30** | **2** | **19** | **114** | **459.19 mrad** |

¹ 统计髋、膝、踝安装前馈单拍变化超过 0.95 N·m 的关节拍数。

² 首次连续收包 160 ms 内，比较实际关节角与已安装目标，45 对样本有完整窗口。

同样等待 6 ms 时，联合补偿的配对误差平均下降 **4.08 mrad**，35 对改善。新增两场通过、丢失一场通过。新增与避免跌倒各一场。相对零等待基准，误差仍高 17.03 mrad。

| 工程问题 | 目前证据 |
|---|---|
| [规划能否按时完成](review/g1-pulse/live.json) | 在 WSL 本机每组实测 3 场。独立规划与联合补偿的写入超期为 0/6,501 拍，同步搜索为 12/6,628 拍。实测采纳样本有限。 |
| [反馈能否降低跳变](tools/PULSE_DRIVE.md) | 360 组非理想台架工况中，平均最大跳变从 1.230 降到 1.155 N·m。仅 16 组同时改善跳变、误差和相位。 |
| [双足如何交接载荷](tools/PULSE_CONTACT.md) | 517 个规划窗口中，逐脚冲量预测误差从 9.059 降至 4.927 N·s。双支撑漏检仍多，模型只做旁路评估。 |
| [接管结束后能否站稳](tools/pulse_hold/README.md) | 32 场主动保持均持续站立，强制阻尼后全部失稳。原停机逻辑保持不变。 |

[逐场评分 CSV](review/g1-pulse/scores.csv) 共 1,037 场，包含对照、实测和重复复演。完整口径见 [Pulse 工程报告](cpp_deploy/PULSE.md)。

## 三分钟浏览项目

1. 在 GitHub 直接浏览 [阶段索引](STAGES.md)。每组均列出数据、代表模型或控制器、MP4 和 GIF。
2. 用 GitHub Desktop 克隆后，双击 [docs/index.html](docs/index.html) 打开本地展厅。无需启动 Python 或仿真器。
3. 打开 [Pulse 交互复盘](review/g1-pulse/index.html)，选择路线和策略，拖动时间轴核对足底载荷、膝角和前馈。也可查看 [Step 的 90 场逐帧对照](docs/replay.html)。

| 早期训练 | 动力学与迁移 | 落脚控制 | 近期研究 |
|---|---|---|---|
| [全向速度控制](results/gifs/omnidirectional_velocity_control.mp4) | [在线辨识与负载扰动](results/gifs/rma_payload_and_500N_push.mp4) | [Step 双沟](docs/media/comparison.mp4) | [Pact 全身接触](docs/media/stages/pact.mp4) |
| [五技能跟踪](results/gifs/acrobatic_5skill_wm_ghost.mp4) | [跨仿真抗推与滑移](results/gifs/sim2sim_push_ice_recovery.mp4) | [Relay 实时调度](docs/media/stages/relay.mp4) | [Accord 动态支撑](docs/media/stages/accord.mp4) |
| [楼梯与地形感知](docs/media/g1.mp4) | [公开数据系统辨识](cpp_deploy/SERVO_LAB.md) | [Arc 摆腿重规划](docs/media/stages/arc.mp4) | [Pulse 异步规划](docs/media/stages/pulse.mp4) |

## 模型与代码

| 内容 | 入口 |
|---|---|
| 联合训练与基础策略 | [共享解码器与世界模型](releases/g1-joint/) · [7 个基础 ONNX](results/onnx/) |
| 六个早期代表模型、右腿系统辨识 | [独立 ONNX、元数据与校验工具](releases/g1-baselines/) |
| 步态、感知和时序策略 | [Step](releases/g1-step-v1/) · [Fusion](releases/g1-fusion-v1/G1-Fusion.zip) · [Lead](releases/g1-lead-v1/G1-Lead.zip) · [Horizon](releases/g1-horizon-v1/G1-Horizon.zip) · [Relay](releases/g1-relay-v1/G1-Relay.zip) |
| 运行时控制 | [C++20 控制器](cpp_deploy/) · [Pulse 规划与收发器](tools/pulse_rt/) · [采纳前复核](tools/pulse_guard/) |

Rebound 至 Pulse 复用 Relay 主策略与 Lead 后备策略。独立控制改动及参数按阶段保留。模型之间的观测维数不同，请使用对应元数据。Step 大包通过 Git LFS 管理，[历史发布说明](releases/g1-step-v1/README.md) 列出了完整校验方式。

### 快速检查

在仓库根目录运行。前两项只需要 Python 标准库，第三项使用 NumPy 和 ONNX Runtime。

```bash
python -B -m tools.stage_index --verify
python -B -m tools.pulse_review
python -B releases/g1-baselines/verify.py
```

[完整复现说明](tools/PULSE.md) 写明了 WSL、MuJoCo、历史数据和模型依赖。仓库保留精选权重、数据摘要与验证代码，大规模仿真记录和正式续训状态保存在本地。

## 致谢与许可

本项目基于 [HybridRobotics/SuperMimic](https://github.com/HybridRobotics/supermimic) 和 [mjlab_research](https://github.com/HybridRobotics/mjlab_research) 扩展。训练背景、原始方法与引用见 [研究记录](RESEARCH.md)。[项目许可](LICENSE)。
