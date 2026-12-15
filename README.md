# SuperMimic G1

**人形机器人全身控制** · 29 自由度 · MuJoCo 仿真

从起身、转向到连续跨沟，观察 Unitree G1 如何在负载突变、感知延迟和双脚交接时保持平衡。

**[36 组实验](STAGES.md) · [跨沟对照](#跨沟对照) · [右脚接触复盘](#最新研究) · [模型与代码](#模型与代码)**

## 全身运动

| 全向行走与转向 | 起身、跳跃与落地 |
| :---: | :---: |
| [![G1 从静止起步，前进、横移、转身并停下](docs/media/home/velocity.webp)](results/gifs/omnidirectional_velocity_control.mp4) | [![机器人从地面起身并跳跃，半透明轮廓显示世界模型预测](docs/media/home/skills.webp)](results/gifs/acrobatic_5skill_wm_ghost.mp4) |
| 跟踪前进、横移与转向指令<br>[原 GIF](results/gifs/omnidirectional_velocity_control.gif) · [跟踪数据](results/velocity-rl/velocity.json) | 半透明轮廓显示世界模型的 32 步预测<br>[原 GIF](results/gifs/acrobatic_5skill_wm_ghost.gif) · [五技能评估](results/five-skills-eval.json) |

| 低姿穿过限高门 | 行走中控制双臂 |
| :---: | :---: |
| [![G1 在横梁前降低骨盆，保持低姿行走穿过限高门](docs/media/home/gate.webp)](results/gifs/loco4d_duck_walk_gate.mp4) | [![G1 边行走边调整双臂姿态，演示上肢动作和下肢步态的独立控制](docs/media/home/arms.webp)](results/gifs/locomanip_upper_lower_decoupled.mp4) |
| 在速度指令中加入骨盆高度<br>[原 GIF](results/gifs/loco4d_duck_walk_gate.gif) · [通行数据](results/loco4d/loco4d_report.json) | 分别控制步态和 14 个上肢关节<br>[原 GIF](results/gifs/locomanip_upper_lower_decoupled.gif) · [负载测试](results/locomanip/locomanip_report.json) |

**点击动图可查看原始 MP4。** 所有动作均为仿真回放。公开设备数据仅用于离线辨识，尚未在目标 G1 真机上验证，实验策略未替换默认控制器。

## 抗扰与地形

| 推挤与低摩擦 | 负载突变与在线辨识 |
| :---: | :---: |
| [<img src="docs/media/home/slip.webp" width="374" alt="G1 受到推挤后调整步伐，在低摩擦地面横移">](results/gifs/sim2sim_push_ice_recovery.mp4) | [![左侧演示行走中增加负载，右侧演示不同方向推挤后的恢复](docs/media/home/payload.webp)](results/gifs/rma_payload_and_500N_push.mp4) |
| 推挤后恢复步态，低摩擦横移<br>[原 GIF](results/gifs/sim2sim_push_ice_recovery.gif) · [抗扰测试](results/sim2sim/sim2sim_report.json) | 增加 4 kg 负载，观察骨盆下沉幅度<br>[原 GIF](results/gifs/rma_payload_and_500N_push.gif) · [在线辨识](results/rma_sysid/rma_sysid_push_report.json) |

| 总线延迟 64 ms | 多地形统一控制 |
| :---: | :---: |
| [![相同的模拟总线延迟下，比较基础策略与经过延迟训练的策略](docs/media/home/delay.webp)](results/gifs/opt2_delay_symmetry_comparison.mp4) | [![对比基础策略与统一策略经过路沿、楼梯、限高门和下坡的表现](docs/media/home/control.webp)](results/gifs/unified_flagship_all_in_one.mp4) |
| 同一时延下比较两组策略的稳定性<br>[原 GIF](results/gifs/opt2_delay_symmetry_comparison.gif) · [延迟扫描](results/sim2real_opt2/opt2_report.json) | 一套策略连续应对路沿、台阶和限高门<br>[原 GIF](results/gifs/unified_flagship_all_in_one.gif) · [综合评估](results/unified_flagship/unified_flagship_report.json) |

| 仅靠本体感知越障 | 加入地形高度扫描 |
| :---: | :---: |
| [![平地策略与无视觉地形策略在路沿和坡面上行走](docs/media/home/blind.webp)](results/gifs/opt3_blind_terrain_traversal.mp4) | [![左右对比无地形扫描和有地形扫描时的跨沟表现](docs/media/home/perception.webp)](results/gifs/perceptive_15cm_stairs_gap.mp4) |
| 不输入地形图，观察脚步如何适应路沿<br>[原 GIF](results/gifs/opt3_blind_terrain_traversal.gif) · [越障数据](results/blind_terrain_opt3/opt3_report.json) | 在沟沿前比较有无高度扫描时的落脚点<br>[原 GIF](results/gifs/perceptive_15cm_stairs_gap.gif) · [感知对照](results/perceptive_wbc/perceptive_report.json) |

| Ascent · 五级直梯 | Showcase · 连续跨沟 |
| :---: | :---: |
| [![同一组台阶上，左侧直梯对照，右侧加入承重奖励](docs/media/home/stairs.webp)](docs/media/stages/ascent.mp4) | [![扫描延迟 40 毫秒时，机器人先后跨过 21 和 25 厘米宽的沟](docs/media/home/gaps.webp)](docs/media/g1.mp4) |
| 加入承重奖励，登顶 **31/64 → 40/64**<br>[原 GIF](docs/media/stages/ascent.gif) · [训练报告](cpp_deploy/ASCENT.md) | 扫描延迟 40 ms，跨过 21 cm 和 25 cm 两道沟<br>[原 GIF](docs/media/stages/showcase.gif) · [回放说明](cpp_deploy/SHOWCASE.md) |

**如何读这两段回放**　左侧楼梯实验汇总了两个训练种子，跌倒总数从 30 次降至 21 次，但有 7 场原本没跌倒的工况转为跌倒。右侧选自 38 秒视频的第 12.2–19.2 秒。画面中全程无碰，同一策略在 25 场双沟测试中仅 2 场无碰达标。

## 跨沟对照

### Step · 抬脚更高，能否减少碰壁？

[![三路同场回放，从左到右为基础策略、相位抬脚、抬脚加落点修正](docs/media/home/step.webp)](docs/media/comparison.mp4)

左、中、右依次为基础策略、按步态相位抬脚、抬脚再修正落点。**抬脚让更多仿真完成路线，但 20 场都碰过沟壁。** 加入落点修正后，有 2 场恢复了无碰通过。

| 五条新双沟路线，每组 20 场 | 通过 | 其中无碰通过 | 跌倒 |
|---|---:|---:|---:|
| 基础策略 | 9 | **6** | 10 |
| 相位抬脚 | **15** | 0 | **3** |
| 抬脚加落点修正 | 11 | 2 | 7 |

[原 GIF](docs/media/comparison.gif) · [逐场评分](review/g1-step/scores.csv) · [Step 训练与留出评估](cpp_deploy/STEP.md)

### Pulse · 同样等待 6 ms，补偿有用吗？

[![同一条双沟路线，左侧仅等待，右侧补偿规划时间和收包响应，第二段加入链路抖动后结局反转](docs/media/home/pulse.webp)](docs/media/stages/pulse.mp4)

左侧只等待，右侧同时补偿规划耗时与执行器收包响应。第一段在动态驱动下，右侧从跌倒变为通过。第二段加入链路抖动，**同一条路线的结果反转**。

[原 GIF](docs/media/stages/pulse.gif) · [轨迹来源与校验](docs/media/stages/pulse.json) · [逐场评分](review/g1-pulse/scores.csv) · [Pulse 工程报告](cpp_deploy/PULSE.md)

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

<details>
<summary>展开 Pulse 计时、前馈、双支撑和接管退出数据</summary>

| 工程问题 | 目前证据 |
|---|---|
| [规划能否按时完成](review/g1-pulse/live.json) | 在 WSL 本机每组实测 3 场。独立规划与联合补偿的写入超期为 0/6,501 拍，同步搜索为 12/6,628 拍。实测采纳样本有限。 |
| [反馈能否降低跳变](tools/PULSE_DRIVE.md) | 360 组非理想台架工况中，平均最大跳变从 1.230 降到 1.155 N·m。仅 16 组同时改善跳变、误差和相位。 |
| [双足如何交接载荷](tools/PULSE_CONTACT.md) | 517 个规划窗口中，逐脚冲量预测误差从 9.059 降至 4.927 N·s。双支撑漏检仍多，模型只做旁路评估。 |
| [接管结束后能否站稳](tools/pulse_hold/README.md) | 32 场主动保持均持续站立，强制阻尼后全部失稳。原停机逻辑保持不变。 |

[逐场评分 CSV](review/g1-pulse/scores.csv) 共 1,037 场，包含对照、实测和重复复演。完整口径见 [Pulse 工程报告](cpp_deploy/PULSE.md)。

</details>

## 执行器辨识

**台架上拟合得更准，能否直接用于行走？** 在 NVIDIA Anchor-Lab 的 12 条独立扫频记录上，纯神经网络的位置均方根误差比物理模型低 **22.70%**。但在 20 场行走仿真中，**68.70%** 的受评关节时刻超出了训练命令范围。三类模型目前只做离线预测。

[![右腿六关节扫频对照。左图为逐条记录的误差，右图为髋关节和膝关节的实测曲线与三种模型预测。](review/g1-servo-transfer/comparison.png)](cpp_deploy/SERVO_LAB.md)

[物理模型、神经网络与残差模型](cpp_deploy/SERVO_LAB.md) · [逐条误差](review/g1-servo-transfer/scores.csv) · [六轴参数](releases/g1-baselines/sysid/) · [执行器压力测试](cpp_deploy/SERVO_STRESS.md)

## 最新研究

### Harbor · 为什么单步只超限 1 拍，连续闭环却超限 21 拍？

在首沟宽 267 mm、辅助减幅减半的仿真中，G1 跨过第二道 307 mm 宽的沟，右脚落在远岸平台上。两套仿真都没有碰壁，却对**右脚哪一部分正在承重**给出了不同结果。

[![267 mm 路线的 80 ms 回放。4442 至 4444 ms 两条曲线同时超限，下一拍重置到相同状态后差异回落，连续闭环的差异仍高于 0.01 rad/s。](review/g1-harbor-edge/velocity.svg)](review/g1-harbor-edge/README.md)

蓝线每隔 2 ms 让原生 MuJoCo 和 MuJoCo-Warp 从相同状态、相同载荷重新出发。绿线让各自的反馈影响下一步。两条曲线在 4442–4444 ms 同时超限。到下一拍，蓝线已降至 **0.000003 rad/s**，绿线仍为 **0.154009 rad/s**。四个历史窗口共 160 拍，所有超限都集中在图中这一段。0.01 rad/s 仅用于软件诊断。

| 4442 → 4444 ms · 同一初态和载荷 | 原生法向力 | Warp 法向力 | 右踝俯仰速度差的绝对值 |
|---|---:|---:|---:|
| 原始接触对 34/2 | 0 N | 63.48 N | 0.697960 rad/s |
| 仅在模型副本中隔离 34/2 | 0 N | 0 N | 0.000004 rad/s |

**跨后端一致性仍未通过。** 34/2 指右脚的一段碰撞体与平台，表中只列这一对的法向力。换一个起点，两端都靠它承重。隔离实验定位了这一拍的差异，实际接触规则和默认控制器保持不变。

[完整报告](review/g1-harbor-edge/README.md) · [160 拍数据](review/g1-harbor-edge/scan.csv) · [42 组重启对照](review/g1-harbor-edge/probes.csv) · [验证代码](tools/harbor_edge/)

**交互复盘**　克隆仓库后，用浏览器打开 [review/g1-harbor-edge/index.html](review/g1-harbor-edge/index.html)。默认定位到 4442 ms。切换到「267 mm · 原恢复」，点击「定位预警」，可查看 4468 ms 两端法向力均为零的误报。

### 支撑交接与落脚稳定性

**两脚交接时，多保留一些支撑腿和腰部的辅助，会更稳吗？** 对每条历史路线，都从相同的仿真状态分叉，保留原有策略和输入时序。表中用第一道沟的宽度区分路线。

| 首沟宽度 | 原恢复方案 | 减幅减半 | 加快恢复 |
|---|---|---|---|
| 267 mm | 完成，碰壁 3 拍 | **无碰壁完成** | 完成，碰壁 59 拍 |
| 262 mm | 完成，碰壁 2 拍 | **跌倒，碰壁 79 拍** | 完成，碰壁 2 拍 |
| 271 mm | 完成，碰壁 23 拍 | 完成，碰壁 32 拍 | 完成，碰壁 23 拍 |

每拍 2 ms，记录整场受力碰壁的采样数。连续接触会计入多拍。这三组是已知工况，不能据此估计新路线的通过率。[支撑交接实验](review/g1-harbor-handoff/README.md) · [同状态配对结果](review/g1-harbor-next/01-intervention/README.md)

### Harbor · 指令、动作与长期风险

| 研究问题 | 本地仿真观察 |
|---|---|
| 能否提前选出更好的动作？ | 在 3.2 秒固定窗口内，262 mm 减半组比原方案多碰壁 48 拍，模型只预测多 2.35 拍。267 mm 实际少 3 拍，模型却预测多 25.07 拍。 |
| 指令变了，为什么动作没变？ | 262 mm 加快恢复时，5 个关节连续 8 拍的目标发生变化。模拟执行器的回差吸收了全部 40 个差异，最终写入力矩相同。 |
| 何时能发现后续跌倒？ | 唯一一条跌倒轨迹上，骨盆倾角预警比首次受力碰壁晚 720 ms。另 7 条未跌倒轨迹有 3 条误报。 |
| [同输入回放能否复现闭环分歧？](review/g1-harbor-response/04-loop/README.md) | 将原生轨迹记录的力矩连续送入两个后端，4 个 80 ms 窗口的关节速度最大差均小于 0.01 rad/s。允许反馈改变后续力矩，267 mm 减半组的右踝俯仰速度差达到 0.698 rad/s。 |

[动作预测、驱动响应、长期风险与闭环验证](review/g1-harbor-response/README.md)

### 从链路抖动到双支撑交接

| 阶段 | 对照结果 |
|---|---|
| [**Bridge**](cpp_deploy/BRIDGE.md) · 首次规划 | 收包历史一致，将首次规划提前量从 6 ms 降至零，在 246 mm 工况避免了跌倒，在 250 mm 工况却新增跌倒。 |
| [**Confluence**](cpp_deploy/CONFLUENCE.md) · 收发协同 | 新路线 48 场中，通过从 26 增至 27，跌倒从 15 减至 13。另 97 组历史回归中新增 6 场跌倒。 |
| [**Harbor**](cpp_deploy/HARBOR.md) · 闭环干预 | 同一批 48 组工况下，原控制器通过 28 组，全身风险控制通过 27 组，双支撑融合通过 26 组。三者均跌倒 17 次。 |

**验证边界**　单次规划耗时 9.393 ms 只覆盖规划调用。完整负载下 24 条请求有 4 条总耗时超过 10 ms。停机仿真中，使用配准的高位座托与双道水平限位，16/16 次可保持 2 秒。撤去夹具，16/16 次失稳。普通座椅、真实掉电和整机实时性均未验证。

Bridge、Confluence 和 Harbor 的工程报告单独列出，未计入 [36 组视频演示](STAGES.md)。各阶段对照条件不同，不能将场次相加计算总通过率。

## 研究路线

前 10 组基础控制实验见上方动图。下表按研究问题整理其余 26 组，每个阶段都可查看原始报告。

| 研究问题 | 阶段报告 |
|---|---|
| 地形感知与上楼训练 | [Showcase](cpp_deploy/SHOWCASE.md) · [Ascent](cpp_deploy/ASCENT.md) · [Alignment](cpp_deploy/ALIGNMENT.md) · [Adaptation](cpp_deploy/ADAPTATION.md) |
| 落点奖励、步幅与沟沿估计 | [Foothold](cpp_deploy/FOOTHOLD.md) · [Stride](cpp_deploy/STRIDE.md) · [Step](cpp_deploy/STEP.md) · [Fusion](cpp_deploy/FUSION.md) |
| 提前落脚、预测约束与策略调度 | [Lead](cpp_deploy/LEAD.md) · [Horizon](cpp_deploy/HORIZON.md) · [Relay](cpp_deploy/RELAY.md) |
| 触壁后恢复、阻抗与卸载 | [Rebound](cpp_deploy/REBOUND.md) · [Pivot](cpp_deploy/PIVOT.md) · [Cadence](cpp_deploy/CADENCE.md) |
| 触壁预测、摆腿重规划与全足净空 | [Foresight](cpp_deploy/FORESIGHT.md) · [Arc](cpp_deploy/ARC.md) · [Span](cpp_deploy/SPAN.md) · [Tide](cpp_deploy/TIDE.md) |
| 执行器补偿与落脚稳定 | [Reach](cpp_deploy/REACH.md) · [Anchor](cpp_deploy/ANCHOR.md) · [Landing](cpp_deploy/LANDING.md) · [Tempo](cpp_deploy/TEMPO.md) |
| 全身规划、支撑切换与收包反馈 | [Strata](cpp_deploy/STRATA.md) · [Pact](cpp_deploy/PACT.md) · [Accord](cpp_deploy/ACCORD.md) · [Pulse](cpp_deploy/PULSE.md) |

[36 组数据、模型、MP4 和 GIF](STAGES.md) · [逐阶段研究记录](RESEARCH.md)

## 模型与代码

训练阶段使用可微世界模型学习全身动作。导出 ONNX 后，C++20 控制器以 50 Hz 运行策略，500 Hz 更新关节控制。MuJoCo 闭环记录落脚、接触和执行器响应，用于比较相同初态下的策略差异。

| 内容 | 入口 |
|---|---|
| 联合训练与基础策略 | [共享解码器与世界模型](releases/g1-joint/) · [7 个基础 ONNX](results/onnx/) |
| 六个早期代表模型、右腿系统辨识 | [独立 ONNX、元数据与校验工具](releases/g1-baselines/) |
| 步态、感知和时序策略 | [Step](releases/g1-step-v1/) · [Fusion](releases/g1-fusion-v1/G1-Fusion.zip) · [Lead](releases/g1-lead-v1/G1-Lead.zip) · [Horizon](releases/g1-horizon-v1/G1-Horizon.zip) · [Relay](releases/g1-relay-v1/G1-Relay.zip) |
| 运行时控制 | [C++20 控制器](cpp_deploy/) · [Pulse 规划与收发器](tools/pulse_rt/) · [采纳前复核](tools/pulse_guard/) |

Rebound 至 Pulse 复用 Relay 主策略与 Lead 后备策略。独立控制改动及参数按阶段保留。模型之间的观测维数不同，请使用对应元数据。Step 大包通过 Git LFS 管理，[历史发布说明](releases/g1-step-v1/README.md) 列出了完整校验方式。

### 查看回放

用 GitHub Desktop 克隆仓库后，在本机打开 [视频展厅](docs/index.html) 即可浏览全部 36 组回放。打开 [Step 逐帧对照](docs/replay.html) 或 [Pulse 交互复盘](review/g1-pulse/index.html)，可沿时间轴查看足底载荷、膝角和前馈变化。这些 HTML 页面需在本地浏览器中打开。

### 快速检查

在仓库根目录运行。第一条命令核对阶段索引与展厅，第二条在本地生成 Pulse 复盘包，第三条校验复盘包。这三项只需 Python 标准库。最后一条用 NumPy 和 ONNX Runtime 复核六个模型。

```bash
python -B -m tools.stage_index --verify
python -B -m tools.pulse_review
python -B -m tools.pulse_review --verify
python -B releases/g1-baselines/verify.py
```

[完整复现说明](tools/PULSE.md) 写明了 WSL、MuJoCo、历史数据和模型依赖。仓库保留精选权重、数据摘要与验证代码，大规模仿真记录和正式续训状态保存在本地。

## 致谢与许可

本项目基于 [HybridRobotics/SuperMimic](https://github.com/HybridRobotics/supermimic) 和 [mjlab_research](https://github.com/HybridRobotics/mjlab_research) 扩展。训练背景、原始方法与引用见 [研究记录](RESEARCH.md)。[项目许可](LICENSE)。
