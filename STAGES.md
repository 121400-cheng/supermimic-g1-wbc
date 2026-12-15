# SuperMimic G1 · 36 组实验与演示

[项目首页](README.md) · [逐阶段研究记录](RESEARCH.md) · [本地视频展厅](docs/index.html) · [六轴系统辨识参数](releases/g1-baselines/sysid/)

每组列出代表材料。早期策略有多种消融分支，演示文件仅代表其中一组。Rebound 至 Pulse 复用 [Relay 主策略](releases/g1-relay-v1/G1-Relay.zip) 和 [Lead 后备策略](releases/g1-lead-v1/G1-Lead.zip)，各行链接指向相应的控制器与权重。不同试验组的策略组合和输入接口见分项报告。

Fusion 至 Accord 的 MP4 按原始 GIF 帧和播放时长转码。Pulse 重新仿真四条轨迹并验证原记录摘要，提供 [选片与哈希](docs/media/stages/pulse.json)。RMA 的估计器由 [实验脚本](rma_sysid_push_recovery.py) 在线实验前拟合，表内链接为其行走策略。

## 控制与接触

| 项目与报告 | 数据 | 模型与实现 | 视频 | 动图 |
|---|---|---|---|---|
| [Pulse · 异步规划与收包反馈](cpp_deploy/PULSE.md) | [结果](review/g1-pulse/scores.csv) | [控制器](tools/pulse_rt/) | [MP4](docs/media/stages/pulse.mp4) | [GIF](docs/media/stages/pulse.gif) |
| [Accord · 支撑切换与安装响应](cpp_deploy/ACCORD.md) | [结果](review/g1-accord/scores.csv) | [控制器](tools/accord_rt/) | [MP4](docs/media/stages/accord.mp4) | [GIF](review/g1-accord/comparison.gif) |
| [Pact · 接触动力学与收发协同](cpp_deploy/PACT.md) | [结果](review/g1-pact/scores.csv) | [控制器](tools/pact_rt/) | [MP4](docs/media/stages/pact.mp4) | [GIF](review/g1-pact/comparison.gif) |
| [Strata · 全身时空联合规划](cpp_deploy/STRATA.md) | [结果](review/g1-strata/scores.csv) | [控制器](tools/strata_rt/) | [MP4](docs/media/stages/strata.mp4) | [GIF](review/g1-strata/comparison.gif) |
| [Tempo · 首次补偿与有源接管](cpp_deploy/TEMPO.md) | [结果](review/g1-tempo/scores.csv) | [控制器](tools/tempo_rt/) | [MP4](docs/media/stages/tempo.mp4) | [GIF](review/g1-tempo/comparison.gif) |
| [Landing · 首次摆腿补偿](cpp_deploy/LANDING.md) | [结果](review/g1-landing/scores.csv) | [控制器](tools/landing_rt/) | [MP4](docs/media/stages/landing.mp4) | [GIF](review/g1-landing/comparison.gif) |
| [Anchor · 提前规划与落脚稳定](cpp_deploy/ANCHOR.md) | [结果](review/g1-anchor/scores.csv) | [控制器](tools/anchor_rt/) | [MP4](docs/media/stages/anchor.mp4) | [GIF](review/g1-anchor/comparison.gif) |
| [Reach · 执行器响应与落点净空](cpp_deploy/REACH.md) | [结果](review/g1-reach/scores.csv) | [控制器](tools/reach_rt/) | [MP4](docs/media/stages/reach.mp4) | [GIF](review/g1-reach/comparison.gif) |
| [Tide · 骨盆垂直运动预测](cpp_deploy/TIDE.md) | [结果](review/g1-tide/scores.csv) | [控制器](tools/tide_rt/) | [MP4](docs/media/stages/tide.mp4) | [GIF](review/g1-tide/comparison.gif) |
| [Span · 全足轨迹与地形净空](cpp_deploy/SPAN.md) | [结果](review/g1-span/scores.csv) | [控制器](tools/span_rt/) | [MP4](docs/media/stages/span.mp4) | [GIF](review/g1-span/comparison.gif) |
| [Arc · 摆腿重规划与逆动力学](cpp_deploy/ARC.md) | [结果](review/g1-arc/scores.csv) | [控制器](tools/arc_rt/) | [MP4](docs/media/stages/arc.mp4) | [GIF](review/g1-arc/comparison.gif) |
| [Foresight · 提前预测触壁](cpp_deploy/FORESIGHT.md) | [结果](review/g1-foresight/scores.csv) | [控制器](tools/foresight_rt/) | [MP4](docs/media/stages/foresight.mp4) | [GIF](review/g1-foresight/comparison.gif) |
| [Cadence · 卸载和步态恢复](cpp_deploy/CADENCE.md) | [结果](review/g1-cadence/scores.csv) | [控制器](tools/cadence_rt/) | [MP4](docs/media/stages/cadence.mp4) | [GIF](review/g1-cadence/comparison.gif) |
| [Pivot · 自适应阻抗与平衡预瞄](cpp_deploy/PIVOT.md) | [结果](review/g1-pivot/scores.csv) | [控制器](tools/pivot_rt/) | [MP4](docs/media/stages/pivot.mp4) | [GIF](review/g1-pivot/comparison.gif) |
| [Rebound · 触壁后恢复](cpp_deploy/REBOUND.md) | [结果](review/g1-rebound/scores.csv) | [控制器](tools/rebound_rt/) | [MP4](docs/media/stages/rebound.mp4) | [GIF](review/g1-rebound/comparison.gif) |

## 策略与预测

| 项目与报告 | 数据 | 模型与实现 | 视频 | 动图 |
|---|---|---|---|---|
| [Relay · 实时调度与后备策略](cpp_deploy/RELAY.md) | [结果](review/g1-relay/scores.csv) | [模型包](releases/g1-relay-v1/G1-Relay.zip) | [MP4](docs/media/stages/relay.mp4) | [GIF](review/g1-relay/comparison.gif) |
| [Horizon · 不确定性和约束预测](cpp_deploy/HORIZON.md) | [结果](review/g1-horizon/scores.csv) | [模型包](releases/g1-horizon-v1/G1-Horizon.zip) | [MP4](docs/media/stages/horizon.mp4) | [GIF](review/g1-horizon/comparison.gif) |
| [Lead · 提前落脚与响应补偿](cpp_deploy/LEAD.md) | [结果](review/g1-lead/scores.csv) | [模型包](releases/g1-lead-v1/G1-Lead.zip) | [MP4](docs/media/stages/lead.mp4) | [GIF](review/g1-lead/comparison.gif) |
| [Fusion · 多帧沟沿估计](cpp_deploy/FUSION.md) | [结果](review/g1-fusion/scores.csv) | [模型包](releases/g1-fusion-v1/G1-Fusion.zip) | [MP4](docs/media/stages/fusion.mp4) | [GIF](review/g1-fusion/comparison.gif) |
| [Step · 相位抬脚与落点修正](cpp_deploy/STEP.md) | [结果](review/g1-step/scores.csv) | [模型包](releases/g1-step-v1/G1-Step.zip) | [MP4](docs/media/comparison.mp4) | [GIF](docs/media/comparison.gif) |

## 训练与对齐

| 项目与报告 | 数据 | 模型与实现 | 视频 | 动图 |
|---|---|---|---|---|
| [Stride · 跨沟步幅规划](cpp_deploy/STRIDE.md) | [结果](review/g1-stride/scores.csv) | [ONNX](releases/g1-baselines/stride.onnx) | [MP4](docs/media/stages/stride.mp4) | [GIF](docs/media/stages/stride.gif) |
| [Foothold · 落脚奖励与几何校验](cpp_deploy/FOOTHOLD.md) | [结果](review/g1-foothold/scores.csv) | [ONNX](releases/g1-baselines/foothold.onnx) | [MP4](docs/media/stages/foothold.mp4) | [GIF](docs/media/stages/foothold.gif) |
| [Adaptation · 执行器扰动适应](cpp_deploy/ADAPTATION.md) | [结果](review/g1-adaptation/scores.csv) | [ONNX](releases/g1-baselines/adaptation.onnx) | [MP4](docs/media/stages/adaptation.mp4) | [GIF](docs/media/stages/adaptation.gif) |
| [Alignment · 采样与执行时钟对齐](cpp_deploy/ALIGNMENT.md) | [结果](review/g1-alignment/scores.csv) | [ONNX](releases/g1-baselines/alignment.onnx) | [MP4](docs/media/stages/alignment.mp4) | [GIF](docs/media/stages/alignment.gif) |
| [Ascent · 楼梯和链路时延](cpp_deploy/ASCENT.md) | [结果](review/g1-ascent/scores.csv) | [ONNX](releases/g1-baselines/ascent.onnx) | [MP4](docs/media/stages/ascent.mp4) | [GIF](docs/media/stages/ascent.gif) |
| [Showcase · 地形感知续训](cpp_deploy/SHOWCASE.md) | [结果](review/g1-showcase.json) | [ONNX](releases/g1-baselines/showcase.onnx) | [MP4](docs/media/g1.mp4) | [GIF](docs/media/stages/showcase.gif) |

## 基础控制

| 项目与报告 | 数据 | 模型与实现 | 视频 | 动图 |
|---|---|---|---|---|
| 在线辨识与负载突变 | [结果](results/rma_sysid/rma_sysid_push_report.json) | [ONNX](results/onnx/policy_unified_flagship_g1.onnx) | [MP4](results/gifs/rma_payload_and_500N_push.mp4) | [GIF](results/gifs/rma_payload_and_500N_push.gif) |
| 全身统一控制 | [结果](results/unified_flagship/unified_flagship_report.json) | [ONNX](results/onnx/policy_unified_flagship_g1.onnx) | [MP4](results/gifs/unified_flagship_all_in_one.mp4) | [GIF](results/gifs/unified_flagship_all_in_one.gif) |
| 地形感知与楼梯 | [结果](results/perceptive_wbc/perceptive_report.json) | [ONNX](results/onnx/policy_perceptive_g1.onnx) | [MP4](results/gifs/perceptive_15cm_stairs_gap.mp4) | [GIF](results/gifs/perceptive_15cm_stairs_gap.gif) |
| 上肢动作与下肢行走 | [结果](results/locomanip/locomanip_report.json) | [ONNX](results/onnx/policy_locomanip_g1.onnx) | [MP4](results/gifs/locomanip_upper_lower_decoupled.mp4) | [GIF](results/gifs/locomanip_upper_lower_decoupled.gif) |
| 无视觉越障 | [结果](results/blind_terrain_opt3/opt3_report.json) | [ONNX](results/onnx/policy_blind_terrain_4d_g1.onnx) | [MP4](results/gifs/opt3_blind_terrain_traversal.mp4) | [GIF](results/gifs/opt3_blind_terrain_traversal.gif) |
| 时延与左右对称性 | [结果](results/sim2real_opt2/opt2_report.json) | [ONNX](results/onnx/policy_sim2real_4d_g1.onnx) | [MP4](results/gifs/opt2_delay_symmetry_comparison.mp4) | [GIF](results/gifs/opt2_delay_symmetry_comparison.gif) |
| 跨仿真推力与低摩擦测试 | [结果](results/sim2sim/sim2sim_report.json) | [ONNX](results/onnx/policy_velocity_rl_g1.onnx) | [MP4](results/gifs/sim2sim_push_ice_recovery.mp4) | [GIF](results/gifs/sim2sim_push_ice_recovery.gif) |
| 四维控制与低姿通行 | [结果](results/loco4d/loco4d_report.json) | [ONNX](results/onnx/policy_loco4d_g1.onnx) | [MP4](results/gifs/loco4d_duck_walk_gate.mp4) | [GIF](results/gifs/loco4d_duck_walk_gate.gif) |
| 五技能与世界模型 | [结果](results/five-skills-eval.json) | [权重](releases/g1-joint/) | [MP4](results/gifs/acrobatic_5skill_wm_ghost.mp4) | [GIF](results/gifs/acrobatic_5skill_wm_ghost.gif) |
| 全向速度跟踪 | [结果](results/velocity-rl/velocity.json) | [ONNX](results/onnx/policy_velocity_rl_g1.onnx) | [MP4](results/gifs/omnidirectional_velocity_control.mp4) | [GIF](results/gifs/omnidirectional_velocity_control.gif) |
