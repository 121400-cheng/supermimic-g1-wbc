# SuperMimic G1 · 各阶段研究记录

[项目首页](README.md) · [数据、模型与影像索引](STAGES.md)

本页保留各阶段当时的实验设计、对照结果和运行方法。不同阶段的任务、场景、模型和统计口径有所差异。最终部署结论以各分项技术报告为准。

## G1 Pulse · 异步落脚规划与收包反馈

[交互复盘](review/g1-pulse/index.html) · [工程报告](cpp_deploy/PULSE.md) · [复验说明](tools/PULSE.md) · [1,037 场行走记录](review/g1-pulse/scores.csv) · [台架](tools/PULSE_DRIVE.md) · [双足接触](tools/PULSE_CONTACT.md) · [接管](tools/pulse_hold/README.md)

**在同样等待 6 ms 的五条新路线中，联合补偿使通过数从 29/50 增至 30/50，首次收包后 160 ms 的关节误差平均降低 4.08 mrad。** 两组各跌倒 19 场，其中一场避免跌倒，另一场新增跌倒。相对零等待基准，跟踪误差仍高 17.03 mrad。行走记录包含对照、时序实测和重复复演。

| 新地形方案 | 通过 / 50 | 无碰通过 | 跌倒 | 超过 0.95 N·m 的前馈跳变关节拍 |
|---|---:|---:|---:|---:|
| Accord 零等待 | 27 | 2 | 19 | 123 |
| 仅等待 6 ms | 29 | 2 | 19 | 142 |
| 等待 6 ms，并补偿规划时间 | 26 | 2 | 19 | 151 |
| 等待 6 ms，联合时间与收发补偿 | 30 | 2 | 19 | 114 |

本机软件在环每组 3 场，独立规划线程与联合补偿在 6,501 个控制拍中没有写入超期，同步搜索为 12/6,628。双足冲量预测仍处于旁路评估，32 个新接管分支均在强制阻尼后失稳。尚无目标真机测量，未更改默认部署。

## G1 Accord · 支撑切换与执行器安装响应

[交互复盘](review/g1-accord/index.html) · [工程报告](cpp_deploy/ACCORD.md) · [复验说明](tools/ACCORD.md) · [560 场评分](review/g1-accord/scores.csv) · [同步动图](review/g1-accord/comparison.gif)

**新链路在 50 个新条件中多通过 2 场、无碰通过增加 2 场，跌倒总数不变。** 比较的是同一批新路线上的动态支撑基准 Release。加入安装预测后只改变 1 场物理轨迹，没有额外改变整场结局。七组各 80 场，重复复演全部一致。保留原部署配置。

| 新路线方案 | 通过 / 50 | 跌倒 | 无碰通过 |
|---|---:|---:|---:|
| Release 支撑切换与原收发 | 24 | 19 | 4 |
| Paired 只换收发端 | 26 | 19 | 6 |
| Forecast 只加安装预测 | 24 | 19 | 4 |
| Accord 两项合用 | 26 | 19 | 6 |
| 事后追加 · 每次摆腿联合选择链路与轨迹 | 25 | 20 | 6 |

- [对齐首包后的三轴目标](review/g1-accord/contact.json)发现，相比 Release，Accord 在 46 对完整窗口中有 39 对跟踪误差变大。预计过沿时的[膝前馈预测](review/g1-accord/transition.json)平均绝对误差为 0.223 N·m。
- [单核计时](review/g1-accord/timing.json)中，缓存使候选搜索中位耗时从 4.99 降到 3.66 ms，仍有 23/24 次超过 2 ms。主试验未把新增计算耗时注入闭环，尚不能证明硬件实时性。
- [收包历史](tools/ACCORD_RISK.md)改善前馈跳变预测，跌倒预测略有退化。[主动接管](tools/accord_hold/README.md)的 16 条有源轨迹均维持至 25 秒，转为全阻尼后仍全部在一秒内失稳。

同一条 231 mm 双沟路线 s1，动态与标称执行器下胜负互换。Paired 和 Accord 两列的姿态逐拍相同。所有结果均来自仿真。

![G1 Accord 三组控制器的关节安装与支撑切换回放](review/g1-accord/comparison.gif)

## G1 Pact · 全身接触动力学与收发协同补偿

[交互复盘](review/g1-pact/index.html) · [工程报告](cpp_deploy/PACT.md) · [复现步骤](tools/PACT.md) · [800 场评分](review/g1-pact/scores.csv) · [同步动图](review/g1-pact/comparison.gif)

**全身接触规划把新路线通过数从 26 提到 30。再加收发补偿和首次风险约束后，通过数回落到 27。** 五条新双沟路线、两份冻结策略、五种时延及驱动工况共 50 个配对条件。另有 26 个历史回归和 4 个非沟对照。十组控制器共 800 场，原生复演一致。四个预设候选均未通过全部晋级检查，保留现有部署配置。

| 新路线方案 | 通过 / 50 | 跌倒 | 无碰通过 |
|---|---:|---:|---:|
| Strata 原方案 | 26 | 20 | 6 |
| Contact 全身接触规划 | 30 | 17 | 5 |
| Duplex 仅改变收发链路 | 24 | 20 | 3 |
| Fusion 接触规划加收发补偿 | 25 | 20 | 2 |
| Pact 再加首次风险约束 | 27 | 18 | 3 |
| 追加试验 · 支撑切换配原链路 | 27 | 15 | 7 |

- [承重核验](review/g1-pact/bearing.json)发现 75 次规划中，对侧脚全程承重只有 5 次。[切换承重约束](review/g1-pact/release.json)在 26 对相同轨迹上将骨盆高度变化预测误差从 0.084 降到 0.035 mm。用于控制后新路线少跌倒 5 场，但[历史回归](review/g1-pact/challenge.json)出现 2 场新跌倒。
- [双端补偿](tools/PACT_DRIVE.md)降低了发送目标误差，按接收端安装目标计算的误差升高。[连续丢包](review/g1-pact/loss.json)后 48 ms 内的最大前馈跳变从 3.99 降到 1.20 N·m，整场通过从 9/20 降到 7/20。
- [风险代价](tools/PACT_RISK.md)在 46 次首次决策中改变 26 次选择，主要受历史覆盖不足影响。[有源接管](tools/pact_hold/README.md)在 44 条受扰轨迹中均保持到 21 秒，强制全阻尼后全部在一秒内失稳。

下图采用同一条 227 mm 路线与相同策略。只换执行器模型，Strata 和 Contact 的通过结果就互换。示例来自软件在环，尚无目标真机验证。

![G1 Pact 在标称与动态执行器下的三路同步回放](review/g1-pact/comparison.gif)

## G1 Strata · 全身时空联合规划与收包补偿

[交互复盘](review/g1-strata/index.html) · [工程报告](cpp_deploy/STRATA.md) · [训练与复现](tools/STRATA.md) · [800 场评分](review/g1-strata/scores.csv) · [同步动图](review/g1-strata/comparison.gif)

**同一批 50 个新双沟条件下，Strata 相比 Landing 多通过 1 场，少跌倒 2 场，无碰通过仍只有 2 场。** 逐场对照，新增 5 场通过、丢失 4 场通过，避免 4 次跌倒、引入 2 次跌倒。高时延抖动工况通过数从 7 降至 5。全部研究改动限于软件在环，保留现有部署配置。

| 新路线对照 | 通过 | 跌倒 | 无碰通过 |
|---|---:|---:|---:|
| Landing 基准 | 26/50 | 19 | 2 |
| Body 联合调整摆腿、支撑腿与腰部 | 27/50 | 19 | 1 |
| Receive 仅按到包修正 | 26/50 | 20 | 2 |
| Coupled 合并以上两项 | 23/50 | 21 | 1 |
| Strata 再加首次自适应幅值 | 27/50 | 17 | 2 |
| 事后收紧变化目标至 0.60 N·m/拍 | 28/50 | 17 | 1 |

- [实际仿真姿态](review/g1-strata/geometry.json)重建了 47 对完整窗口。Strata 在 40 对中的最小足底净空降低，配对差中位数为 −0.079 mm。[重拟合各峰值时刻的关节轨迹](review/g1-strata/sync.json)改变了 14 场运动，完整闭环少通过 1 场。
- [执行器台架](tools/STRATA_DRIVE.md)的 450 条非理想轨迹中，按安装目标计算的误差从 2.921 降至 2.878 mrad，按发送目标计算则升高。[收紧变化目标](review/g1-strata/slew.json)使主试验中超过 0.60 N·m 的跳变从 500 拍降到 238 拍，但增加了一次抖动工况跌倒。
- [首次补偿训练](tools/STRATA_ADAPT.md)使用历史仿真数据，策略网络保持冻结。[接管退出](tools/strata_hold/README.md)的 44 对受扰分支均带动力保持到 21 秒，随后切到全阻尼，全部在两秒内失稳。尚无目标真机验证。

下图是事后选取的两次反例。第一幕 Body 通过，第二幕 Landing 通过。Strata 两次都因横移超限而未通过。

![G1 Strata 两条新路线的 Landing、Body、Strata 三路同步回放](review/g1-strata/comparison.gif)

## G1 Tempo · 首次补偿、跨沟稳定与有源接管

[交互复盘](review/g1-tempo/index.html) · [工程报告](cpp_deploy/TEMPO.md) · [训练与复现](tools/TEMPO.md) · [630 场评分](review/g1-tempo/scores.csv) · [同步动图](review/g1-tempo/comparison.gif)

**同样通过 23/50，联合方案却多跌倒 3 次。** 本阶段把首次摆腿的逆动力学补偿、双时域速度预测和前馈限幅拆开验证。239 mm 常规工况恢复通过，218 mm 新路线出现相反结果。配对比较中，Tempo 相对 Landing 新增 1 场通过、丢失 1 场通过，新增 4 次跌倒、避免 1 次跌倒。部署控制器维持原状。

| 同一批新路线 | 通过 | 跌倒 | 无碰通过 |
|---|---:|---:|---:|
| Landing 上阶段联合方案 | 23/50 | 19 | 2 |
| Guard 首次风险回退 | 22/50 | 21 | 2 |
| Smooth 仅改受限逆解 | 25/50 | 20 | 2 |
| Tempo 三项联合 | 23/50 | 22 | 2 |

- [新路线预测](review/g1-tempo/external.json)中，预计触地后 900 ms 的前移平均绝对误差从 144.8 降至 108.3 mm。49 次首警中有 40 个完整窗口。[连续轨迹修正](review/g1-tempo/refine.json)仅改变 1 场轨迹。
- [执行器台架](tools/TEMPO_DRIVE.md)的 360 条非理想轨迹中，末段前馈更平滑，按收包目标计算的误差从 2.742 升至 3.304 mrad。
- [有源接管](tools/tempo_hold/README.md)在 44 个受扰分支中全部恢复。含静态对照的 72 个新控制分支撤到纯阻尼后全部失稳。尚无目标真机验证。

下图第一幕是用于设计的旧故障，第二幕是新路线反例。每幕按 Landing、Guard、Tempo 同步回放。

![G1 Tempo 同一条首次修正规则在两种地形上的相反结果](review/g1-tempo/comparison.gif)

## G1 Landing · 落脚后的稳定性与首次摆腿补偿

[交互复盘](review/g1-landing/index.html) · [工程报告](cpp_deploy/LANDING.md) · [训练与复现](tools/LANDING.md) · [600 场评分](review/g1-landing/scores.csv) · [分段补偿](review/g1-landing/phase.json) · [四条额外路线](review/g1-landing/choice.json)

**在本轮 50 个新双沟条件中，仅对第一次获准的摆腿修正启用逆动力学补偿，就复现了全程补偿的逐场通过与跌倒结果。** 首次修正同时影响了两条路线，239 mm 上新增两次跌倒，269 mm 上多通过三场。仅在后续动作启用补偿时，通过与跌倒和原驱动逐场相同，无碰通过增加一场。

| 同一批新双沟对照 | 整场通过 | 跌倒 | 无碰通过 |
|---|---:|---:|---:|
| Anchor 上阶段联合方案 | 23/50 | 22 | 2 |
| Rescue 完整候选与缺案回退 | 21/50 | 20 | 2 |
| Balance 加落脚状态预测代价 | 21/50 | 20 | 2 |
| Drive 加执行器逆动力学补偿 | 24/50 | 21 | 3 |
| Landing 同时启用两项 | 24/50 | 21 | 3 |

- [落脚状态预测](tools/LANDING_PRED.md)按首次实际承重对齐。相对 Anchor，Landing 在 40 对完整的 600 ms 窗口里，骨盆横移峰值的配对中位差为 −0.69 mm。已建立支撑后的风险预测仍需校准。
- [驱动台架](tools/LANDING_DRIVE.md)的 360 条非理想工况中，按实装目标计算的平均跟踪 RMSE 从 3.703 降到 2.901 mrad，前馈触限次数增加。
- [本地接管](tools/landing_hold/README.md)降低刚度并加入踝反馈后，受扰保持从 0/28 提升到 27/28，原有源控制为 28/28。带踝反馈的 55 个存活分支撤到阻尼后全部在 1 秒内失稳。

Landing 通过上阶段两个跌倒样例和一个原有改善样例。额外四条新路线上，Landing 通过 12/24，Balance 通过 15/24。两组沿用相同策略种子。**软件在环结果尚不足以支持切换部署控制器。**

下图按 Short、Rescue、Landing 三路同步播放，展示相同链路下 269 mm 与 261 mm 两种不同结局。

![G1 Landing 两组动态执行器及推理排队的三路对照](review/g1-landing/comparison.gif)

## G1 Anchor · 跨沟前何时修正，落脚后能否站稳

[交互复盘](review/g1-anchor/index.html) · [工程分析](cpp_deploy/ANCHOR.md) · [训练与复现](tools/ANCHOR.md) · [720 场评分](review/g1-anchor/scores.csv) · [新路线复验](review/g1-anchor/replication.json) · [三路动图](review/g1-anchor/comparison.gif)

**提前准备轨迹可以减少部分触壁，整场通过仍取决于后续落脚。** 长窗提前 100–160 ms 准备预案，短窗在 40–120 ms 重新确认脚侧、沟沿和时刻。相对 Tide，联合控制在 40 次配对事件中持续避碰从 4 次增至 10 次，其中仅 5 次最终通过。主试验 720 场共 1,909,302 个控制周期已独立复跑。以下为九种方案中的五种，每种有 60 场新双沟对照。

| 控制方案 | 整场通过 | 无碰通过 | 跌倒 |
|---|---:|---:|---:|
| Tide 历史对照 | 28 | 1 | 27 |
| Short 仅短窗 | 24 | 3 | 33 |
| Confirm 双阶段 | 28 | 4 | 28 |
| Queue 双阶段加时延估计 | 29 | 4 | 28 |
| Anchor 加入姿态、支撑与时延估计 | 26 | 4 | 30 |

- [分解确认与缓存](review/g1-anchor/split.json)后，精简求解的 Lite 在原路线通过 30/60。换四条路线复验，Lite 通过 10/24，低于 Short 的 11/24 和 Tide 的 13/24。两次相对 Short 的新增失败都发生在动态执行器叠加推理排队时。
- [执行器压力测试](review/g1-anchor/stress.json)中，Queue 在相同收包上的时延平均绝对误差从 5.04 降至 1.11 ms，整场通过却从 Confirm 的 16/30 降至 12/30。
- [失联接管](tools/anchor_hold/README.md)中，缓慢伸膝使稳态关节力矩平方和的配对中位数降低 69.07%，但变姿增加机械做功。退出主动保持的 168 个分支全部在两秒内失稳。

**仅有软件在环证据，继续保留原部署控制器。** 动图按 Tide、Confirm、Anchor 排列，分别展示一次新增通过与一次新增失败。

![两条双沟路线上的 Tide、Confirm 与 Anchor 同步重放](review/g1-anchor/comparison.gif)

## G1 Reach · 执行器响应、提前摆腿与落点净空

[交互复盘](review/g1-reach/index.html) · [工程分析](cpp_deploy/REACH.md) · [训练、复现与打包](tools/REACH.md) · [560 场评分](review/g1-reach/scores.csv) · [144 场追加验证](review/g1-reach/priority.json) · [三路动图](review/g1-reach/comparison.gif)

**把脚往前送，能否同时保住高度？** 在同一批双沟场景中，提前摆腿让沟沿净空中位增加 1.43 mm，增加前送目标又损失了 1.67 mm。支撑腿和腰部协同补回 0.57 mm。完整 Reach 在 34 个与 Tide 都能测量的触壁前截面上净增 0.35 mm，仍全部低于台面。保留原部署配置，本阶段只有软件在环证据。

| 新双沟方案 | 主链路 | 理想 | 感知退化 | 执行抖动 | 动态执行器 | 动态加排队 | 总通过 | 跌倒 | 无碰通过 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Relay 旁路 | 7 | 6 | 6 | 3 | 6 | 5 | 33/60 | 20 | 3 |
| Tide 上轮 | 6 | 5 | 6 | 4 | 5 | 6 | 32/60 | 22 | 2 |
| Pose 关节预测 | 7 | 5 | 7 | 3 | 5 | 6 | 33/60 | 23 | 3 |
| **Track 执行器响应** | **5** | **6** | **7** | **4** | **5** | **7** | **34/60** | **20** | **5** |
| Early 提前摆腿 | 6 | 6 | 6 | 3 | 5 | 6 | 32/60 | 25 | 2 |
| Place 前送落点 | 4 | 6 | 6 | 3 | 5 | 3 | 27/60 | 27 | 2 |
| Reach 支撑腿与腰部协同 | 5 | 6 | 5 | 3 | 6 | 5 | 30/60 | 26 | 1 |

每列链路分母为 10，另有每方案 8 场历史回归、12 场平地与楼梯。主试验 560 场、1,636,373 个控制周期已独立复跑，24 个历史基准一致。下方 Tide 旧报告使用不同路线，跨方案比较应以本表同场数据为准。

- [执行器响应](tools/REACH_DRIVE.md)在 300 组独立仿真台架的 40–120 ms 窗内，将仅按延时平移的角度预测误差从 4.125 降到 1.804 mrad。Track 在追加路线上的通过数低于 Tide，泛化仍待验证。
- [提前预警](tools/REACH_EARLY.md)与原预测器共同命中 65 次旁路事件，中位提前 40 ms。Reach 与 Track 的 39 对同脚有效修正中，收到指令的时刻中位提前 52 ms，另丢失 1 场覆盖。
- [新增净空保护](tools/reach_priority/reserve.inc)在另一批 4 条路线、24 个场景与种子组合中，将 Reach 的通过数从 10 提高至 12，无碰通过从 1 增至 4，跌倒从 12 降至 10。Tide 仍有 15 场通过、6 场跌倒。
- [接管与抗扰](tools/reach_hold/README.md)分别将主动减速后 5 秒存活从 24/48 提高到 28/48，四次水平扰动后 14.5 秒存活从 19/24 提高到 22/24。两组撤回主动控制后仍全部复跌。

![G1 Reach 三路配对仿真，第一幕新增通过，第二幕新增失败](review/g1-reach/comparison.gif)

## G1 Tide · 骨盆垂直预测与连续时间全足轨迹

[交互复盘](review/g1-tide/index.html) · [工程分析](cpp_deploy/TIDE.md) · [训练、复现与打包](tools/TIDE.md) · [560 场评分](review/g1-tide/scores.csv) · [逐场净空](review/g1-tide/edge.json) · [三路动图](review/g1-tide/comparison.gif)

**预见缺口后，机器人能抬高多少？** 在 5 条新双沟路线、2 个策略种子、6 种链路上，Tide 通过 29/60，Span 通过 27/60。整场无碰通过从 2 场增至 4 场。首警后持续避开同脚触壁的次数却从 9/42 降至 4/42。原控制器 Base 保留，本阶段只有软件在环证据。

| 方案 | 主试验 | 理想 | 感知退化 | 执行抖动 | 动态执行器 | 动态加排队 | 双沟通过 | 跌倒 | 无碰通过 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Relay 旁路记录 | 5 | 2 | 2 | 4 | 7 | 6 | 26/60 | 31 | 1 |
| Span 上轮控制 | 5 | 2 | 3 | 4 | 7 | 6 | 27/60 | 27 | 2 |
| Heave 只改高度 | 5 | 2 | 3 | 4 | 7 | 6 | 27/60 | 27 | 2 |
| Sweep 静态扫掠 | 7 | 2 | 5 | 5 | 5 | 5 | 29/60 | 23 | 2 |
| Flow 动态扫掠 | 5 | 2 | 3 | 5 | 6 | 6 | 27/60 | 25 | 2 |
| Guard 随下降量调节抬脚下限 | 5 | 4 | 3 | 4 | 7 | 5 | 28/60 | 25 | 1 |
| **Tide 加入执行器残差补偿** | **6** | **5** | **3** | **4** | **6** | **5** | **29/60** | **25** | **4** |

各链路列分母为 10。另有每方案 8 场历史回归、12 场平地与台阶对照。560 场已独立复跑，核对 1,581,577 个物理步和 16 个历史参考。不同阶段的路线不同，表内使用同场比较。

- [骨盆垂直预测](tools/TIDE_FIT.md)使用发令时可获得的关节、IMU、扫描和命令历史。在 42 次首警命中中，触壁前位移 RMSE 从静态参考的 38.23 mm 降至 13.68 mm。
- [全足规划](tools/tide_rt/sweep.hpp)检查七个胶囊扫过沟沿的八个时间区间，联合计算两个轨迹峰值。35 对可测截面相对 Span 的净空中位增量为 0.824 mm，仍全部低于台面。
- [追加关节预测](review/g1-tide/pose.json)在同一批 31 个负净空样本上，将在线识别从 1 次提高到 31 次，持续避开触壁恢复至 7/42。[抬脚响应](review/g1-tide/capacity.json)显示真实净空相对 Relay 仅提高 2.01 mm，缺口中位数约 9.99 mm。
- [执行器台架](review/g1-tide/drive.json)的回落后误差从 1.986 降至 1.329 mrad。小幅与运动背景仍有退化。[独立抗扰试验](tools/tide_hold/README.md)中，四次 120 N 冲击后的 22 秒存活从 10/24 提高到 20/24，撤掉主动支撑后仍会失稳。

![G1 Tide 两组执行抖动回放，第一组 Tide 改善，第二组 Tide 横向超限](review/g1-tide/comparison.gif)

## G1 Span · 地形感知全足轨迹、执行器补偿与失联交接

[交互复盘](review/g1-span/index.html) · [三路动图](review/g1-span/comparison.gif) · [工程分析](cpp_deploy/SPAN.md) · [复现与打包](tools/SPAN.md) · [480 场评分](review/g1-span/scores.csv) · [试验门槛](review/g1-span/summary.json)

**足尖已过沟沿，足底中段或后跟仍可能撞上立面。** 新控制器在三个未来时刻、五个候选沟沿位置检查每只脚的七个胶囊截面，联合调整髋、膝、踝。六种链路合计通过 34/60，比同场 Relay 多 1 场、比 Arc 多 2 场。主试验通过 4/10，低于两个对照的 5/10。无碰通过仍为 2/60，保留默认 Base。

| 方案 | 主试验 | 理想 | 感知退化 | 执行抖动 | 动态执行器 | 动态加排队 | 合计通过 | 跌倒 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Relay 旁路记录 | 5 | 6 | 7 | 4 | 5 | 6 | 33/60 | 22 |
| Arc 足尖规划 | 5 | 5 | 5 | 5 | 7 | 5 | 32/60 | 23 |
| Free 全足可重复 | 4 | 5 | 7 | 5 | 5 | 5 | 31/60 | 24 |
| Lock 同沿锁定 | 4 | 5 | 7 | 5 | 5 | 5 | 31/60 | 24 |
| Passive 锁定，无前馈 | 5 | 6 | 7 | 5 | 3 | 5 | 31/60 | 23 |
| **Span 锁定，新前馈** | **4** | **5** | **8** | **5** | **5** | **7** | **34/60** | **22** |

每列为 5 条新双沟路线 × 2 个策略种子。每个方案另有 8 场历史回归与 12 场平地、台阶对照。480 场已独立复跑，核验 1,390,428 个物理步。下方旧阶段的路线与本表不同。当前证据均来自仿真，尚无 G1 实机标定。

- [全足截面与重复动作](review/g1-span/edge.json)中，32 对同沿截面的配对净空中位差相对 Relay 为 +1.011 mm，相对 Arc 为 −0.940 mm。32 对仍全部低于台面。[高度参考对照](review/g1-span/vertical.json)显示，31 次获准动作从发令到触壁前的骨盆下降中位数达 24.44 mm，沿用发令时的台面高度会使 31 个负净空全部变为非负。同沿锁定把重规划从 126 次降至 88 次，Free 与 Lock 的逐场通过结果相同。
- [历史姿态拟合](review/g1-span/future.json)把 80 ms 关节预测误差从 126.1 降至 87.4 mrad。[三组追加对照](review/g1-span/projection.json)共 180 场，抬高修正下限后跌倒从 22 场减至 20 场，但感知退化组通过从 8 场降至 5 场。
- [执行器仿真台架](review/g1-span/drive.json)的 72 个留出条件中，平均跟踪误差从 6.446 降至 6.241 mrad，小幅动作和回落后误差仍需改善。
- [独立失联试验](tools/span_handoff/README.md)中，24 场完成从零速网络到本地阻抗的平滑交接，均保持至 10 秒。撤去主动支撑后全部在 466–504 ms 内失稳。

![同一执行抖动下，Relay、Arc、Span 分别跨过两组双沟。一组 Span 改善，一组退化。](review/g1-span/comparison.gif)

## G1 Arc · 自适应触壁预测、摆腿重规划与逆动力学前馈

[离线交互复盘](review/g1-arc/index.html) · [工程分析](cpp_deploy/ARC.md) · [训练与复现](tools/ARC.md) · [640 场评分](review/g1-arc/scores.csv) · [逐事件记录](review/g1-arc/events.json) · [试验协议与门槛](review/g1-arc/summary.json)

**触壁前足尖抬高了，整场跨沟仍有退化。** 主试验 Arc 通过 4/10，Relay 通过 3/10。扩展到六种链路，Arc 通过 27/60，Relay 通过 28/60。Arc 少跌倒 3 场，无碰通过也少了 2 场。保留默认 Base。本轮仅有软件在环证据，尚未做实机辨识或部署。

| 方案 | 主试验 | 理想 | 感知退化 | 执行抖动 | 动态执行器 | 动态加排队 | 合计通过 | 跌倒 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Relay 旁路记录 | 3 | 7 | 5 | 4 | 6 | 3 | 28/60 | 30 |
| Predict 旧短窗 | 4 | 7 | 6 | 5 | 5 | 3 | 30/60 | 28 |
| Joint 旧短窗加补偿 | 3 | 7 | 4 | 3 | 5 | 5 | 27/60 | 28 |
| Cue 长窗小幅修正 | 3 | 7 | 7 | 4 | 5 | 3 | 29/60 | 26 |
| Fixed 固定窗重规划 | 4 | 7 | 6 | 2 | 3 | 3 | 25/60 | 30 |
| Swing 自适应窗重规划 | 4 | 6 | 7 | 4 | 4 | 2 | 27/60 | 29 |
| Powered 固定窗加前馈 | 3 | 5 | 6 | 4 | 6 | 2 | 26/60 | 27 |
| **Arc 自适应窗加前馈** | **4** | **6** | **6** | **2** | **6** | **3** | **27/60** | **27** |

每个链路列统计 5 条新双沟路线和 2 个策略种子的通过场数，分母均为 10。每种方案另有 8 场历史回归和 12 场平地、台阶对照。640 场已全部原生复跑，核对 1,795,090 个物理步和 24 个历史对照。不同阶段使用的路线不同。

- [自适应预测](review/g1-arc/fit.json)在 30 条新 Relay 轨迹上命中 56/130 个事件，短事件命中 11/21，命中后收包提前量中位数为 88 ms。固定窗短事件命中 10/21，在共同命中的 49 个事件上时间误差更小。
- [摆腿重规划](review/g1-arc/toe.json)在 39 次首警命中时，将相对 Relay 的足尖抬高量中位数从小幅修正的 0.115 mm 提到 1.031 mm，加前馈后为 1.360 mm。结合[沟沿截面](review/g1-arc/edge.json)看，35 对可测位置的净空改善中位数只有 0.279 mm。
- [逆动力学台架](review/g1-arc/inverse.json)的 30 组跟踪误差均下降，平均从 13.89 降至 5.54 mrad。全身闭环中，给 Swing 加前馈使 6 场转为通过，另 6 场失去通过。[主机计时](review/g1-arc/bench.json)仍存在超过 2 ms 的长尾。
- [失联接管](review/g1-arc/recovery.json)的独立试验中，主动接管到 5 秒时 16/24 场暂稳。若在 3 秒时切回阻尼，同一批 16 场均在约半秒内失稳。
- 同一批路线上的补充试验中，[仅首次响应](review/g1-arc/first.json)和[跟踪整个足底最低点](review/g1-arc/sole.json)分别通过 29/60、28/60。下一步应直接约束足底经过沟沿时的净空，使用新路线复验。

![G1 Arc 同一动态执行器条件下的两组对照，依次展示改善与退化](review/g1-arc/comparison.gif)

三路依次为 Relay、Swing、Arc。时间条分别标出预警发送、位置修正送达、前馈送达和实际触壁。两例按结果事后选择，完整分布见上表。[回放清单](review/g1-arc/demo.json)

## G1 Foresight · 提前预测触壁与执行器时延补偿

[交互复盘](review/g1-foresight/index.html) · [物理响应和失败分析](cpp_deploy/FORESIGHT.md) · [492 场评分](review/g1-foresight/scores.csv) · [逐事件时间线](review/g1-foresight/events.json) · [训练与复跑](tools/FORESIGHT.md)

**提前预测和时延补偿联合使用时，30 个新双沟条件通过 20 场，Relay 通过 18 场。加上事件残差后回到 18 场。** 在传输抖动下，联合方案只通过 4/10，低于 Relay 的 6/10。保留原默认 Base。以下均为软件在环结果，无实机数据。

| 方案 | 主试验通过 | 主试验跌倒 | 理想通过 | 感知退化通过 | 动态执行器通过 | 传输抖动通过 | 动态加排队通过 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Relay 旁路记录 | 6/10 | 4 | 6/10 | 6/10 | 6/10 | 6/10 | 3/10 |
| Cadence 碰后修正 | 6/10 | 4 | 6/10 | 6/10 | 6/10 | 5/10 | 4/10 |
| Predict 预测抬脚 | 6/10 | 4 | 6/10 | 6/10 | 6/10 | 6/10 | 4/10 |
| Lead 仅时延补偿 | 6/10 | 4 | 6/10 | 6/10 | 8/10 | 5/10 | 5/10 |
| Joint 预测加补偿 | 7/10 | 3 | 6/10 | 7/10 | 6/10 | 4/10 | 4/10 |
| Foresight 再加残差 | 5/10 | 5 | 6/10 | 7/10 | 6/10 | 5/10 | 4/10 |

主试验传感与执行各延迟 8 ms。主试验、理想、感知退化三组合计 30 个条件，使用同五条路线和两个策略种子。全部 492 场已独立重跑，核对 1,406,741 个物理步与 20 条历史对照。

- [触壁预警](review/g1-foresight/fit.json)在 30 条新 Relay 轨迹中命中 24/106 个事件，命中提前量中位数为 31 ms。21 次短碰撞命中 3 次。[短事件训练对照](review/g1-foresight/short.json)未能在校准和留出两组同时改善。
- [足尖几何复核](review/g1-foresight/toe.json)发现首个预警命中的 36 对轨迹中，触壁前 2 ms 足尖仅抬高 0.013 mm（中位数）。[提前抬脚](review/g1-foresight/rise.json)将其提高至 0.020 mm，仍全部在相近时刻触壁。
- [16 ms 关节残差预测](review/g1-foresight/drive.json)将留出位置误差降低 10.97%，但两次主试验由通过变为跌倒。[收包反馈](review/g1-foresight/link.json)减小了时延估计误差，尚未稳定提升通过率。
- [驱动侧独立超时保护](review/g1-foresight/watch.json)将接收线程阻塞时的累计超龄从 528 ms 降至 0，锁存阻尼后 800 ms 内仍有 21/24 场失稳。

![Relay、预测抬脚和完整 Foresight 的两组对照](review/g1-foresight/comparison.gif)

动图事后选取 272 mm 感知退化 s1 和 206 mm 理想链路 s2，分别展示改善和退化。[选择依据与逐帧核验](review/g1-foresight/demo.json)

## G1 Cadence · 触壁后先卸载，再预瞄

[交互复盘](review/g1-cadence/index.html) · [控制与失效分析](cpp_deploy/CADENCE.md) · [492 场明细](review/g1-cadence/scores.csv) · [90 对时序追踪](review/g1-cadence/trace.json) · [复现与打包](tools/CADENCE.md)

**分时控制把主试验中阻抗调节与预瞄的执行重叠从 1,188 ms 降至 0，但仍跌倒 9 场。** 在五条新双沟路线中，Cadence 相对 Pivot 救回 1 场、丢掉 1 场，少 1 场无碰通过。只记录报警的 Relay 通过 13 场，跌倒 5 场。实验未达到[预设筛选条件](review/g1-cadence/summary.json)，保留原默认 Base。

| 方案 | 主试验通过 | 无碰通过 | 跌倒 | 感知退化通过 | 动态执行器通过 | 时延回放通过 | 双重压力通过 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Relay 只记录报警 | 13/20 | 1 | 5 | 5/10 | 3/10 | 3/10 | 3/10 |
| 仅三步预瞄 | 11/20 | 1 | 7 | 5/10 | 3/10 | 5/10 | 4/10 |
| Pivot 同时修正 | 11/20 | 2 | 9 | 6/10 | 5/10 | 3/10 | 5/10 |
| Stagger 仅分时 | 10/20 | 2 | 9 | 5/10 | 4/10 | 4/10 | 4/10 |
| Filtered 仅增加二级筛选 | 11/20 | 2 | 9 | 6/10 | 5/10 | 3/10 | 5/10 |
| Cadence 分时加筛选 | 11/20 | 1 | 9 | 6/10 | 4/10 | 4/10 | 4/10 |

在 30 条新路线 Relay 轨迹上，[二级触壁识别](review/g1-cadence/fit.json)将误报从 44 降至 35 次，事件命中也从 44 降至 39 次。[逐事件时间分析](review/g1-cadence/budget.json)发现，传感与执行各延迟 8 ms 时，14 次不超过 10 ms 的短碰撞都无法在同一次接触内完成采样、发送和送达。理想链路的另外 10 次有时间响应，只有 1 次原始分数达标。

[执行器试验](review/g1-cadence/drive.json)使用假设的加速热过程。[接收端试验](review/g1-cadence/watch.json)独立回放 12 条 WSL 日志，接收线程一同卡顿时仍会出现超龄动作。全部属于软件在环研究。492 场已独立重跑，核对 1,387,172 个物理步与 30 条历史对照。

![同一组控制器在 242 mm 与 274 mm 双沟上的一次改善和一次退化](review/g1-cadence/comparison.gif)

两段均为事后选取的理想链路、种子 1。第一段只有 Pivot 跌倒，第二段只有 Pivot 通过。[回放选择与逐帧核验](review/g1-cadence/demo.json)

## G1 Pivot · 高频触壁辨识、自适应阻抗和三步平衡预瞄

[离线复盘页面](review/g1-pivot/index.html) · [工程分析](cpp_deploy/PIVOT.md) · [350 场明细](review/g1-pivot/scores.csv) · [并发计时](review/g1-pivot/live.json) · [复跑与归档](tools/PIVOT.md)

**单独启用三步平衡预瞄多通过 1 场、少跌倒 1 场。联合控制未能保持这一收益。**
本轮冻结上轮策略和高频分类器权重，在 5 条新双沟路线上接入 500 Hz 足端反馈。7 组共 350 场全部独立复跑，核对 1,010,184 个物理步，16 条历史对照一致。全部结果限于软件在环，未通过筛选，默认保留 Base。

| 控制方式 | 主试验通过 | 其中无碰通过 | 主试验跌倒 | 感知退化通过 | 旧工况通过 |
|---|---:|---:|---:|---:|---:|
| Relay 只记录报警 | 12/20 | 4 | 7 | 5/10 | 4/8 |
| 仅阻抗 | 12/20 | 3 | 6 | 5/10 | 4/8 |
| 仅三步预瞄 | **13/20** | 4 | **6** | 5/10 | 4/8 |
| Pivot 联合 | 12/20 | 2 | 7 | **6/10** | **5/8** |
| 联合，20 ms 门控 | 13/20 | 4 | 7 | 4/10 | 3/8 |
| Relay 回灌时延 | 10/20 | 2 | 7 | 3/10 | 3/8 |
| Pivot 回灌时延 | 10/20 | 2 | 9 | 5/10 | 2/8 |

12 对首碰姿态历史一致的主试验中，碰后 300 ms 内力矩请求超限累计由 194 降至 172 ms，恢复由 11 降至 9 场。[连续两拍确认](review/g1-pivot/confirm.json)改善了理想及组合链路的合计成绩，在感知退化时少通过 2 场。

另用独立推理线程跑了 12 场 WSL 仿真。按仿真时钟没有动作年龄达到 60 ms，按[本机单调时钟](review/g1-pivot/live.csv.gz)有 23 步达到，集中在同一场。主机调度和传感、执行链路需分别验证。

[![Relay、仅阻抗和 Pivot 的三路同步回放，含一次改善和一次退化](review/g1-pivot/comparison.gif)](cpp_deploy/PIVOT.md)

## G1 Rebound · 触壁后的 300 毫秒

[离线交互复盘](review/g1-rebound/index.html) · [工程分析](cpp_deploy/REBOUND.md) · [384 场明细](review/g1-rebound/scores.csv) · [筛选结果](review/g1-rebound/summary.json) · [复跑与打包](tools/REBOUND.md)

**单独启用平衡恢复多通过 1 场，卸载与平衡联合启用后没有净收益。** 加入较快的实测推理时延序列后，联合策略比同一时序的 Relay 少通过 2 场。保留默认 Base，Rebound 仅供软件在环研究，尚无目标真机数据。

本轮另选 5 条新双沟路线，每条路线配两种链路和两个种子。8 组共 384 场独立复跑，核对了 922,660 个物理步。跨阶段路线不同，表中每组都用本轮同一批工况比较。

| 策略 | 主试验通过 | 其中无碰通过 | 跌倒 | 停机 | 感知退化通过 | 旧失效工况通过 |
|---|---:|---:|---:|---:|---:|---:|
| Relay 同步 | 10/20 | 2 | 9 | 0 | 5/10 | 1/6 |
| 仅主动卸载 | 10/20 | 2 | 9 | 0 | 6/10 | 3/6 |
| 仅平衡恢复 | **11/20** | 2 | 9 | 0 | 6/10 | 2/6 |
| Rebound 联合 | 10/20 | 1 | 9 | 0 | 6/10 | 3/6 |
| Relay 轻载时序 | 10/20 | 0 | 8 | 0 | 3/10 | 2/6 |
| Rebound 轻载时序 | 8/20 | 0 | 9 | 0 | 3/10 | 3/6 |
| Relay 压力时序 | 4/20 | 1 | 5 | 10 | 1/10 | 0/6 |
| Rebound 压力时序 | 4/20 | 1 | 5 | 10 | 1/10 | 0/6 |

[离线高频辨识](review/g1-rebound/fast.json)在同一批 52 次触壁中检出 27 次，50 Hz 采样检出 19 次。高频模型尚未进入闭环。[接收端复跑](review/g1-rebound/receiver.json)消除了 27 个动作年龄达到 60 ms 的执行步，同时增加 2 场停机。两项追加试验均单列。

[![Relay、Rebound 和带时延的 Rebound 同步回放，含一次改善和一次退化](review/g1-rebound/comparison.gif)](cpp_deploy/REBOUND.md)

## G1 Relay · 接触切换、跨沟风险控制、力矩约束与实时调度

[离线交互复盘](review/g1-relay/index.html) · [工程分析](cpp_deploy/RELAY.md) · [288 场明细](review/g1-relay/scores.csv) · [筛选结果](review/g1-relay/summary.json) · [时延原始记录](review/g1-relay/timing.csv) · [复跑与打包](tools/RELAY.md)

**旧失效工况的通过数从 Horizon 的 1/6 提高到 Relay 的 5/6，新路线的无碰通过却从 3/20 降到 1/20。**
同一批五条新双沟路线下做了六组配对试验。288 场全部独立复跑，核对了 751,878 个物理步。保留默认 Base，Relay 仅供软件在环研究，尚无目标真机数据。

| 策略 | 主试验通过 | 其中无碰通过 | 跌倒 | 感知退化通过 | 旧失效工况通过 |
|---|---:|---:|---:|---:|---:|
| Lead 历史对照 | **8/20** | 1/20 | **10/20** | 3/10 | 4/6 |
| Horizon 历史对照 | 6/20 | **3/20** | 12/20 | **5/10** | 1/6 |
| Switch 接触切换 | 5/20 | 2/20 | 13/20 | **5/10** | 1/6 |
| Protect 优先保留抬脚 | 7/20 | 1/20 | 12/20 | 3/10 | **5/6** |
| Guard 首拍力矩约束 | 6/20 | **3/20** | 12/20 | **5/10** | 1/6 |
| Relay 三项全开 | 7/20 | 1/20 | 12/20 | 3/10 | **5/6** |

单开 Guard 与 Horizon 的 36 场双沟日志一致。Relay 主试验全程累计 1,530 ms 的力矩请求超限都在首次碰壁当拍或之后。
独立的 [C++ 调度回放](review/g1-relay/relay_realtime.json) 用 42 条新轨迹测时，宿主负载下按需推理超过 20 ms 共 10/2,654 次，3 个窗口锁存停机。调度回放未接入上述闭环评分。

[![Lead、Horizon 和 Relay 同步仿真回放，展示一次改善和一次退化](review/g1-relay/comparison.gif)](cpp_deploy/RELAY.md)

两段动图按[已公开的选例规则](review/g1-relay/demo.json)从 30 组新双沟对照中事后选取，通过的策略均有触壁。下载完整目录后打开 `review/g1-relay/index.html`，即可切换策略、筛选工况并查看触壁前后的力矩请求。各阶段使用不同留出路线，请在同一张表内比较。

## G1 Horizon · 落脚不确定性、残差动力学与约束 MPC

[离线交互复盘](review/g1-horizon/index.html) · [工程分析](cpp_deploy/HORIZON.md) · [720 场明细](review/g1-horizon/scores.csv) · [单拍撤销](review/g1-horizon/pulse.json) · [力矩需求](review/g1-horizon/effort.json) · [复现方法](tools/HORIZON.md)

**落脚前的短期响应可以预测，接触后垂直响应的方向仍不可靠。** 在 40 个新双沟窗口里各撤销一次单足修正，
前 80 ms 的足底高度变化预测平均绝对误差为 0.277 mm，预测零变化时为 0.697 mm。
从任一分支首次承重、碰壁或触底起，预测误差升至 0.639 mm，超过零变化参照的 0.557 mm。

| 同一批五条新双沟路线 | 主试验通过 | 无碰通过 | 跌倒 | 感知退化通过 |
|---|---:|---:|---:|---:|
| Base 原策略 | 5/20 | 1/20 | 13/20 | 6/10 |
| Lead 上一轮对照 | **10/20** | **2/20** | **8/20** | 6/10 |
| Risk 不确定性收缩 | 7/20 | 1/20 | 12/20 | 6/10 |
| Resid 残差补偿 | **10/20** | **2/20** | 10/20 | 6/10 |
| MPC 约束预测控制 | 8/20 | 0/20 | 11/20 | **7/10** |
| RiskResid | 7/20 | **2/20** | 12/20 | 6/10 |
| RiskMPC | 7/20 | 0/20 | 12/20 | 5/10 |
| DynMPC | 8/20 | 0/20 | 11/20 | **7/10** |
| Horizon 三项全开 | 7/20 | 0/20 | 12/20 | 5/10 |

本轮固定了双沟、楼梯和平地三类场景，逐个切换三个因素。旧路线回归和新增路线分开计分，以下各阶段的路线也不同。
七个新组合均未通过[预先设定的筛选](review/g1-horizon/decision.json)。保留现有策略，仅供软件在环研究，尚无目标设备验证。

![同一条双沟路线的三路同步回放，分别展示 Horizon 和 Lead 独自通过的两场](review/g1-horizon/comparison.gif)

动图按[公开规则](review/g1-horizon/demo.json)事后选例，两个通过样例都有触壁。GitHub 直接显示动图，下载完整复盘目录后打开 `index.html` 可切换策略并筛选改善和退化。

## G1 Lead · 预测落脚与执行器响应补偿

[离线交互复盘](review/g1-lead/index.html) · [工程分析](cpp_deploy/LEAD.md) · [400 场明细](review/g1-lead/scores.csv) · [单拍撤销试验](review/g1-lead/pulse.csv) · [执行器敏感性](review/g1-lead/lag.json) · [复现方法](tools/LEAD.md)

**较强的落脚修正出现在承重前更早的时刻。** 新增首次承重预测网络和基于关节历史的响应补偿。在新双沟主试验中，取前后修正至少 10 mrad 且具备有效承重标签的窗口，距承重的时间中位数由 Fusion 的 72 ms 增至 Lead 的 106 ms。各组使用自身闭环轨迹。

| 同一批五条新双沟路线 | 主试验通过 | 无碰通过 | 跌倒 | 感知退化通过 |
|---|---:|---:|---:|---:|
| Base 原策略 | 6/20 | **2/20** | 13/20 | 4/10 |
| Fusion 多帧估计 | 6/20 | 0/20 | 12/20 | **6/10** |
| Plan 预测落脚 | 7/20 | 0/20 | 12/20 | 3/10 |
| Servo 单独补偿 | **8/20** | 1/20 | **11/20** | 5/10 |
| Lead 预测与补偿 | **8/20** | 0/20 | **11/20** | 3/10 |

**继续保留 Base。** 联合方案在噪声和遮挡下退化，且主试验未实现无碰通过。400 场仿真与 80 场附加时序试验均已独立复跑。所有参数来自仿真，尚未用目标 G1 校准。下方各历史阶段的留出路线不同，跨阶段比较请使用同一张表。

[![Fusion、Plan 与 Lead 同种子同步回放，分别展示改善与退步](review/g1-lead/comparison.gif)](cpp_deploy/LEAD.md)

本地复盘可在克隆仓库后打开 `review/g1-lead/index.html`，按种子和工况查看分场成绩、触壁时间和撤掉一拍修正后的响应。

## G1 Fusion · 多帧沟沿估计与闭环验证

**沟沿定位更准，机器人仍会跌倒。** 在同一批 692 次单脚修正上，按采集时刻对齐最近 80 毫秒的扫描，沟沿平均绝对误差从 43.64 mm 降至 24.97 mm。固定选岸后，越界的几何目标从 81 个降至 15 个。把估计接入 C++ 闭环后，结果如下。

| 五条新双沟 × 两个种子 × 两种链路 | 通过 | 其中无碰通过 | 跌倒 |
|---|---:|---:|---:|
| 原策略 Base | 7/20 | 0/20 | 10/20 |
| 单帧 Step | 8/20 | 0/20 | 10/20 |
| 多帧 Fusion | 8/20 | 1/20 | 12/20 |

**保留原默认策略。** 本轮冻结已有权重与动作增益，六个模型共跑 240 场并全部复现，另做了 40 场采样时序试验。下图展示一组改善和一组退步，两次通过均有擦壁。所有结果来自仿真，尚无目标 G1 的实测数据。下方 Step 发布版使用另一批路线。

[![同种子同步回放，左侧 Step，右侧 Fusion](review/g1-fusion/comparison.gif)](cpp_deploy/FUSION.md)

[工程结论](cpp_deploy/FUSION.md) · [复现步骤](tools/FUSION.md) · [240 场明细](review/g1-fusion/scores.csv) · [扫描延时](review/g1-fusion/delay.json) · [单次动作响应](review/g1-fusion/pulse.csv) · [验收判定](review/g1-fusion/decision.json)

## G1 Step · 步态预测与落点修正

[**下载展示页**](https://github.com/121400-cheng/supermimic-g1-wbc/releases/download/g1-step-v1/G1-Step-Showcase.zip) · [90 场交互复盘](https://github.com/121400-cheng/supermimic-g1-wbc/releases/download/g1-step-v1/G1-Step-Replay.html) · [六模型与训练断点](https://github.com/121400-cheng/supermimic-g1-wbc/releases/tag/g1-step-v1) · [工程报告](cpp_deploy/STEP.md) · [试验明细](review/g1-step/scores.csv)

[![G1 双沟三组闭环对照，第一段消除擦壁，第二段落点组跌倒](docs/media/comparison.gif)](docs/media/comparison.mp4)

**新路线中，抬脚提高了通过率，也增加了擦壁。** 对照使用同一批路线、速度、传感设置和种子。每种策略有两个种子，共进行 330 场原生闭环复测，另有 48 场感知退化试验。以下三行只统计五条新双沟路线，每条各跑两种链路和两个种子。

| 策略 | 通过 | 其中无碰通过 | 跌倒 |
|---|---:|---:|---:|
| 原策略 | 9/20 | **6/20** | 10/20 |
| 相位抬脚 | **15/20** | 0/20 | **3/20** |
| 抬脚与落点修正 | 11/20 | 2/20 | 7/20 |

100 ms 后承重判断在新双沟有效窗口内达到 **95.82%**。两种候选各有 42 场非沟试验，轨迹与对应原策略逐场一致。双沟无碰表现仍未达标，保留原默认策略。以上为软件在环结果，尚无目标 G1 实机验证。

**观看与使用**　展示包解压后打开 `index.html`。从 GitHub Desktop 克隆后也可直接打开 `docs/step.html`。支持选择种子、运动路线、感知扰动并定位首次触壁。

[16 秒视频](docs/media/comparison.mp4) · [早期 38 秒演示](docs/media/g1.mp4) · [模型包 LFS 备份](releases/g1-step-v1/G1-Step.zip) · [SHA-256](releases/g1-step-v1/G1-Step.zip.sha256) · [噪声压力试验](review/g1-step/noise.json) · [验收结论](review/g1-step/decision.json)

<details>
<summary>查看前期训练、系统辨识与部署验证</summary>

> **G1 跨沟分支与多任务保持**　[四次训练、530 场配对评估和 56 场传感器压力试验](cpp_deploy/STRIDE.md) · [逐场记录](review/g1-stride/scores.csv) · [分支核验](review/g1-stride/switches.json) · [验收结论](review/g1-stride/decision.json)。训练后 42 场平地和楼梯轨迹均与基础对照一致。旧双沟无碰通过从基础对照的 6/48 降到 0/48，保留原部署策略。本机 `runs/g1_stride/` 包含六模型归档和三列对照视频。

> **G1 双沟落脚与扫描对齐**　[八组训练与 390 场配对复核](cpp_deploy/FOOTHOLD.md) · [首触壁时序](cpp_deploy/FOOTHOLD_PHASE.md) · [逐场成绩](review/g1-foothold/scores.csv) · [扫描核验](review/g1-foothold/parity.json)。在修正地形上，额外落脚奖励将双沟通过从 9/48 提到 23/48，其中 4 场无碰，8 cm 楼梯通过从 7/12 降到 3/12。保留默认策略。八模型包和正反例视频在本机 `runs/g1_foothold/`。

> **G1 执行器扰动训练**　[四组 PPO 训练与 312 场复核](cpp_deploy/ADAPTATION.md) · [公开台架六轴联动辨识](cpp_deploy/COUPLED.md) · [逐场成绩](review/g1-adaptation/scores.csv) · [双沟触壁定位](review/g1-adaptation/wall.csv)。扰动训练将 8 cm 直梯通过数从等预算对照的 7/32 提至 13/32，双沟仍有触壁。离线模型包和对照视频保存在本机 `runs/g1_adaptation/`。原默认策略不变。

> **G1 系统辨识与执行器迁移**　[99 份台架记录、物理模型与两轮网络对照](cpp_deploy/SERVO_LAB.md) · [扫频实测曲线](review/g1-servo-transfer/comparison.png) · [C++ 执行器压力测试](cpp_deploy/SERVO_STRESS.md)。离线响应模型和 CSV 预测入口已归档，行走控制器仍使用原策略。

> **G1 仿真与部署时序对齐**　[2 ms 训练、物理对照与实测等待回放](cpp_deploy/ALIGNMENT.md) · [360 场原始日志复核](review/g1-alignment/scores.csv) · [96 组同工况对照](review/g1-waits/pairs.csv)。本机 `runs/g1_alignment/demo/` 有同一策略同步通过和延迟跌倒的对比视频。保留原默认策略，尚无目标 G1 实机验证。

> **五级直梯专项训练**　[双种子训练、时延分解与复现](cpp_deploy/ASCENT.md) · [逐场交互对照](review/g1-ascent/index.html) · [公开台架数据独立校正](cpp_deploy/ANCHOR_HISTORY.md)。离线页面可在本地打开，训练权重保存在 `runs/g1_ascent/`，原默认策略未更换。

> **G1 训练成果展示**　[38 秒仿真视频、五段 GIF 和三套策略的离线使用说明](cpp_deploy/SHOWCASE.md) · [台阶专项](cpp_deploy/STAIRS.md) · [SDK2 内存闭环复核](cpp_deploy/SDK2_LOOP.md)。在生成展示包的本机打开 `runs/g1_showcase/demo/index.html`，即可按章节播放。

> **没有真机时的部署验证**　早期验证见 [公开 G1 真机数据拟合、千场仿真、短训练与 SDK2 离线验证](cpp_deploy/NEXT.md)。另有[第二轮控制对照](cpp_deploy/PROGRESS.md)和[软件在环手册](cpp_deploy/VALIDATION.md)。第三方台架数据与目标机器的标定需分开看。双沟和上楼仍有失败，保留默认模型及 `results/` 历史产物。尚未进行实机部署。

</details>

> **Single-GPU reproduction and algorithmic extension of CoRL 2026 *SuperMimic: Scaling Humanoid Whole-Body Control with One Differentiable World Model* (`arXiv:2610.28480`) on Unitree G1 (29-DoF): implementing the unreleased §4.5 RL Velocity Interface, resolving the paper's §6 Open Question via dual-buffer shared-decoder co-adaptation, extending to a novel 4D `[vx, vy, wz, h_pelvis]` Crouch-Locomotion WBC interface for low-clearance obstacle traversal, and validating 50Hz ONNX deployment under 520N external impulse pushes & black-ice slip.**

---

## 🎬 Closed-Loop Demonstrations (2×2 Showcase Matrix)

| **Demo A: Omnidirectional RL Velocity (Sec. 6 Co-Trained)**<br>*Stand → `1.2 m/s` Run → **Zero-Ref `+0.35 m/s` Crab-Walk** → Spin → Stop* | **Demo B: Single-Model Acrobatic Tracking + 32-Step WM Ghost**<br>*`fallAndGetUp3` Floor Recovery → `jumps1` Dynamic Jumps & Landing* |
| :---: | :---: |
| ![Omnidirectional RL Velocity Control](results/gifs/omnidirectional_velocity_control.gif) | ![Acrobatic Multi-Skill Whole-Body Tracking](results/gifs/acrobatic_5skill_wm_ghost.gif) |
| 📁 HD Video: [omnidirectional_velocity_control.mp4](results/gifs/omnidirectional_velocity_control.mp4) | 📁 HD Video: [acrobatic_5skill_wm_ghost.mp4](results/gifs/acrobatic_5skill_wm_ghost.mp4) |
| **Demo C: 4D `[vx, vy, wz, h_pelvis]` Low-Clearance Gate Traversal**<br>*Approach `0.76m` → **`0.48m` Duck-Walk Under `1.05m` Solid Beam** → Crouch Crab-Walk* | **Demo D: Pure-ONNX 500Hz C-MuJoCo Push & Black-Ice Stress**<br>*`260 N` Lateral Pelvis Shove → `μ=0.14` Black-Ice Crab-Walk → `260 N` Rear Shove* |
| ![4D Duck-Walk Under Low Gate](results/gifs/loco4d_duck_walk_gate.gif) | ![Pure ONNX Sim-to-Sim Push and Ice Stress Test](results/gifs/sim2sim_push_ice_recovery.gif) |
| 📁 HD Video: [loco4d_duck_walk_gate.mp4](results/gifs/loco4d_duck_walk_gate.mp4) | 📁 HD Video: [sim2sim_push_ice_recovery.mp4](results/gifs/sim2sim_push_ice_recovery.mp4) |

> **Visualizing the Differentiable World Model**: The solid robot is simulated in **MuJoCo Warp** (`200 Hz` physics / `50 Hz` control). The **translucent blue-purple ghost (`32-Step World-Model Ghost`)** is rolled out purely inside the learned neural dynamics model $f_\omega$ in closed loop with the policy for `32` steps (`0.64 s`) without simulator resets between horizons—staying tightly aligned even through floor push-ups and aerial jumps.

---

## 一、 核心研究贡献与工程扩展 (Highlights)

1. **消费级单卡（8GB VRAM）UTD 等价缩放与多技能摊销**：
   - 严格对齐原论文表 A.5 的 `Update-to-Data Ratio = 0.4`（`num_envs = 512, wm.batch_size = 512, replay_ratio = 32`），在单张 **RTX 5060 (8GB)** 上 39 分钟完成单个可微世界模型对 **LAFAN1 五类全身技能**（`walk1`, `run1`, `dance1`, `jumps1`, `fallAndGetUp3`，共 `16.3 min`）的联合训练。
   - 全部 5 类技能在 1,000 帧（20s）确定性闭环测试中 **100% 存活零跌倒**，14 刚体局部平均位置误差 **`2.86 ~ 5.71 cm`**，世界模型 8 步归一化误差稳定于 **`0.0083`**（与原论文图 3c 的 `0.007 ~ 0.011` 一致）。
2. **源码级缺陷诊断与补全未开源的 §4.5 真·RL 速度接口**：
   - 诊断发现上游开源仓库默认 `velocity` 分支仅实现蒸馏基线（Distillation），且因**缺失 10 帧本体历史步态相位输入**与 **`±0.5 m/s` 过强指令噪声引发回归稀释（Regression Dilution）**，导致 `+0.50 m/s` 前进响应退化至 `+0.11 m/s`。
   - 完整实现论文 **表 A.4（10 帧本体历史条件化速度编码器）+ 表 A.6（航向系解耦可微速度奖励与软跌倒终止）+ 附录 G（50%/50% 双源指令采样与潜空间条件对齐）**，全链路支持 `torch.compile` (Triton) 与 `CUDA Graphs` 静态图捕获。
3. **实验解答原论文 §6 开放问题（Concurrent Shared-Decoder Co-Training）**：
   - 针对原论文 §6 Limitations 中提出的开放问题（*“Whether concurrent training helps once the velocity-tracking reward also updates the decoder is untested”*），设计 **50% 五技能模仿 + 50% 全向速度 RL 双缓冲区并发协同微调（编码器 `lr=1.5e-4`，共享解码器 `lr=4e-5 ~ 5e-5`）**。
   - 在 `walk1 + run1` **零横向移动参考数据**下，借助世界模型一阶解析梯度**自主涌现纯侧向螃蟹步态**（`+0.25 m/s` 侧移测试从冻结解码器的 `+0.010 m/s` 跃升至 **`+0.314 m/s`**），前向走/跑稳态 MAE 压至 **`< 2.6 cm/s`**，且原 5 类高动态动作保持 **100% 存活零遗忘**。
4. **WBC 部署级架构解耦与 ONNX 实时性闭环**：
   - 非对称特权学习：世界模型与 Critic 显式接收 33 维物理域随机化上下文 $\boldsymbol{\xi}$（地面摩擦系数、躯干质心偏移、关节编码器零偏），部署侧策略仅依赖 10 帧带噪本体观测并输出低刚度 PD 位置设定点（力矩代理）。
   - 导出内嵌完整控制元数据与 `Term-Major -> Frame-Major` 历史重排算子的独立 ONNX 模型（`933 -> 29`），PyTorch/ONNXRuntime 最大误差 **`1.91e-6`**，CPU 单步推理耗时 **`0.47 ms`**（仅占 50 Hz / `20 ms` 控制周期预算的 **`2.35%`**）。

---

## 二、 实验结果与定量消融 (Quantitative Results)

### 1. 可微世界模型开环多步推演误差剖析

在 `walk1_subject1` 的 12 段直走与 12 段转弯片段上，从相同初始物理状态喂入完全一致的动作序列，对比 MuJoCo Warp 与世界模型 `Dynamics` 开环自回归预测的 14 刚体位置误差：

| 运动片段类型 | 1 步误差 (`0.02 s`) | 8 步误差（训练窗口边界 `0.16 s`） | 32 步误差（想象视界边界 `0.64 s`） |
| :--- | :---: | :---: | :---: |
| **直走 (Straight)** | `0.15 cm` | `0.47 cm` | `4.67 cm` |
| **转弯 (Turning)** | `0.13 cm` | `0.38 cm` | `3.90 cm` |

![World Model Open-Loop Prediction Error](results/prediction.png)

* **机理分析**：`MaxCoord` 表示预测根局部系下的 84 维刚体线速度与角速度增量，经半隐式积分与罗德里格斯旋转更新位姿并做根系重锚定，使多步自回归误差呈平滑二次累积（$O(t^2)$）而非指数发散，保证了 `H = 32` 步一阶解析梯度 BPTT 的数值稳定性。

---

### 2. 三阶下游速度控制消融对比（Distillation vs Frozen-Decoder RL vs Co-Trained RL）

在 5 秒闭环阶跃响应测试中，统计最后 1 秒稳态实际速度均值与稳态 MAE：

| 阶跃测试指令 | 1. 蒸馏基线 (Distillation) | 2. §4.5 真·RL（冻结 Decoder） | **3. §6 双接口协同微调 Decoder（Ours）** |
| :--- | :---: | :---: | :---: |
| **原地站立 `(0, 0, 0)`** | `+0.056 m/s` *(持续踏碎步)* | `+0.0016 m/s` *(MAE `0.002`)* | **`+0.0013 m/s`** *(MAE **`0.0013`**)* |
| **常规前进 `+0.50 m/s`** | `+0.110 m/s` *(回归稀释)* | `+0.313 m/s` *(MAE `0.187`)* | **`+0.519 m/s`** *(MAE **`0.0230`**)* |
| **快速奔跑 `+1.20 m/s`** | — | `+0.986 m/s` *(MAE `0.215`)* | **`+1.213 m/s`** *(MAE **`0.0254`**)* |
| **纯左侧移 `+0.25 m/s`** *(零参考数据)* | `+0.030 m/s` *(伴随前窜)* | `+0.010 m/s` *(流形受限)* | **`+0.314 m/s`** *(MAE **`0.0641`**，涌现螃蟹步)* |
| **原地左转 `+0.50 rad/s`** | `+0.260 rad/s` | `+0.421 rad/s` *(MAE `0.099`)* | **`+0.567 rad/s`** *(MAE **`0.0785`**)* |
| **前进急停 `+0.50 → 0 m/s`** | `+0.040 m/s` | `+0.012 m/s` *(MAE `0.012`)* | **`-0.024 m/s`** *(MAE **`0.0235`**)* |

![Three-Stage Velocity Control Ablation](results/velocity-3way-ablation.png)

---

### 3. 五类高动态全身动作追踪与协同微调零遗忘验证

对 5 条不同接触动力学模式的 LAFAN1 动作分别执行 1,000 帧（20 秒）确定性闭环评估：

| 动作片段 | 物理与控制难点 | 5 技能基座回报 / 局部误差 | **§6 协同微调后回报 / 局部误差** | 是否跌倒 |
| :--- | :--- | :---: | :---: | :---: |
| **`walk1_subject1`** | 行走、转身、倒退切换 | `0.9653` / `2.86 cm` | `0.9252` / `3.10 cm` | **0 跌倒** |
| **`run1_subject5`** | 高速奔跑与急停变向 | `0.8370` / `5.21 cm` | `0.8175` / `5.11 cm` | **0 跌倒** |
| **`dance1_subject1`** | 大幅度上肢协调与旋转 | `0.9144` / `2.93 cm` | **`0.9222`** / `3.07 cm` | **0 跌倒** |
| **`jumps1_subject1`** | 连续腾空抛体与落地冲击 | `0.8527` / `3.33 cm` | `0.8434` / `3.71 cm` | **0 跌倒** |
| **`fallAndGetUp3_subject1`** | **倒地翻滚、躯干/四肢撑地起身** | `0.7841` / `5.71 cm` | **`0.8077` / `5.19 cm`** | **0 跌倒** |

![5-Skill Motion Tracking Preservation](results/five-skills-eval.png)

![Five-Motion Training Curves](results/multi-motion-training.png)

---

### 4. 部署级 ONNX 导出与零 PyTorch 跨引擎 Sim-to-Sim 极限抗扰测试

- **导出模型**：`results/onnx/policy_velocity_rl_g1.onnx`（`20.73 MB`，内嵌关节顺序、PD 刚度阻尼、动作缩放系数 $\alpha = 0.25\tau_{\max}/K_p$ 与观测历史长度元数据）
- **输入 / 输出维度**：`933` 维（Term-Major 10 帧本体历史 `930` 维 + 3 维速度指令 `[vx, vy, wz]`）→ `29` 维关节位置设定点 $q^{\text{sp}} = \alpha a_t + q^0$
- **数值对齐与实时性**：`max |PyTorch - ONNXRuntime| = 1.91e-6`，CPU 单步推理耗时 **`0.47 ms`**（仅占 50 Hz 控制周期 `20.0 ms` 的 **`2.35%`**）

#### 跨物理求解器（`200Hz` GPU MuJoCo Warp → `500Hz` CPU C-MuJoCo Newton Solver）零训练推力抗扰实测

在不导入 `torch` 与训练框架的纯 `mujoco + onnxruntime` 独立闭环中（同时开启全部 4 通道实时 IMU / 编码器均匀传感器噪声），直接检验 *SuperMimic* **“训练期零随机外力推搡（Zero Push Perturbations）”** 策略的跨引擎泛化与抗冲击边界：

| 测试项目 | 实测量化结果 (`results/sim2sim/sim2sim_report.json`) | 物理与控制机理结论 |
| :--- | :--- | :--- |
| **执行器序号映射陷阱消融** | 未做元数据重排：**`0.94 s` 剧烈倾覆（`71.3°`）**；按 ONNX `joint_names` 重排：**`100%` 稳态存活（最大倾角 `7.0°`）** | 验证了策略关节序与底层电机 XML 通道序解耦校验的工程必要性 |
| **四向骨盆 `0.20 s` 脉冲推力极限** *(整机 `33.3 kg`)* | **前向 `+Fx`: `520 N` (`104 N·s`)** ｜ **右侧 `-Fy`: `480 N` (`96 N·s`)**<br>**左侧 `+Fy`: `400 N` (`80 N·s`)** ｜ **后向 `-Fx`: `360 N` (`72 N·s`)** | 训练期虽无随机 Push，但 §6 涌现的侧向步态原语与回放池边缘恢复分布赋予了极强的跨步卸力能力（可承受 `2.16 ~ 3.12 m/s` 瞬时速度突变） |
| **超域黑冰极低摩擦外推** *(训练域 $\mu \in [0.30, 1.20]$)* | `μ = 0.25 / 0.18` 稳健行走；**`μ = 0.12`（低于训练下界 `2.5×`）仍 `100%` 存活（`+0.475 m/s`，倾角 `9.8°`）**；直至 `μ = 0.08` 才打滑失稳 | 10 帧本体历史隐式感知足端打滑角速率与关节跟踪残差，配合低刚度 PD 顺应性实现超域防滑 |

| **Sim-to-Sim 10s 连续抗扰实录（260N 侧推跨步恢复 → `μ=0.14` 黑冰螃蟹步 → 260N 后推稳立）** |
| :---: |
| ![Pure ONNX Sim-to-Sim Push and Ice Stress Test](results/gifs/sim2sim_push_ice_recovery.gif) |
| 📁 HD Video: [sim2sim_push_ice_recovery.mp4](results/gifs/sim2sim_push_ice_recovery.mp4) |

![Sim-to-Sim Stress Benchmark](results/sim2sim/sim2sim_stress_benchmark.png)

---

### 5. 破坏性机理微消融（H=32 BPTT 悬崖雅可比剖析与共享解码器潜流形漂移验证）

为验证 *SuperMimic* 底层优化与我们 §6 协同微调方案的必要性，设计两组同初值破坏性微消融实验（`results/ablations/destructive_ablations.json`）：

1. **`H = 32` 步 BPTT 悬崖梯度冲击与 `Muon + 双重裁剪` 分工机理**：
   - 启用连续可微软跌倒终止（`soft_terminated` Sigmoid）时，跌倒边界处的生存折扣项 $\prod (1 - p_{\text{term}}) \gamma^H V_\psi(s_H)$ 会在 `32` 步反向传播中注入高达 **`27.40`** 的原始梯度范数（超出全局裁剪阈值 `1.0` 达 **`27×`**），且单权重梯度极值达 **`1.21`**（超出逐元素裁剪阈值 `0.10` 达 **`12×`**）。
   - 隐藏层虽受 `Muon` 牛顿-舒尔茨正交化投影保护，但未参与 `Muon` 的线性输出层一旦移除 `1.0 / 0.1` 双重梯度裁剪，异常尖峰会直接冲击关节位置设定点并引发 MuJoCo 接触求解器线搜索饱和告警（`linesearch iterations limit reached`）；反之若将终止信号退化为不可导硬布尔截断（`detach`），姿态倾覆预警梯度瞬间归零，收敛回报显著受限。
2. **解答 §6 为何“双缓冲区 + 低解码器学习率”缺一不可（潜流形漂移与灾难性遗忘）**：
   - 若不设 50% 五技能回放锚点、直接以常规学习率（`dec_lr = 5e-4`）单跑速度 RL 放开共享解码器，仅需 **450 步（约 75 秒）** 就会发生剧烈的**潜流形漂移（Latent Manifold Drift）**：
     - 全身 5 项技能 14 刚体追踪误差全面恶化 **`2.4× ~ 2.9×`**（`walk1`: `2.86 → 7.16 cm`, `dance1`: `2.93 → 7.24 cm`, `jumps1`: `3.33 → 9.69 cm`）；
     - 高动态技能直接崩溃跌倒（`run1` 在第 `356` 帧摔倒，归一化回报从 `0.837` 暴跌至 **`0.210`**；`fallAndGetUp3` 在第 `457` 帧撑起失败摔倒，回报从 `0.784` 暴跌至 **`0.303`**）。
   - 对照之下，我们的 **50% 模仿锚点 + `dec_lr = 4e-5` 差异化微调** 在解锁 `+0.314 m/s` 零参考数据螃蟹步的同时，实现了 **5/5 技能零跌倒、零遗忘**。

![Destructive Micro-Ablations](results/ablations/destructive_ablations.png)

---

### 6. 原论文之外的全新任务接口扩展：4D 全向速度 + 连续骨盆高度控制 `[vx, vy, wz, h_pelvis]`

在论文仅有的 3D 速度控制之外，进一步验证共享运动先验架构的**零样本任务接口可扩展性**：通过外科手术式热启动（将第 4 维高度通道输入列零初始化插入已训练 3D 编码器）+ 1,500 步双缓冲协同训练（仅耗时约 **6 分钟**），构建支持 **`h_pelvis ∈ [0.46 m, 0.78 m]` 连续无级深蹲与全向移动解耦**的 4D 全身控制器（导出 `results/onnx/policy_loco4d_g1.onnx`，`934 -> 29`）：

| 4D 控制模式与实体限高门测试 (`results/loco4d/loco4d_report.json`) | 目标指令 `[vx, vy, wz, h_cmd]` | 实测稳态表现与物理通关结果 |
| :--- | :---: | :--- |
| **原地极深蹲 (Deep Squat)** | `[0.00, 0.00, 0.00, 0.48 m]` | 实际骨盆高度 **`0.478 m`**（稳态高度误差仅 **`0.21 cm`**） |
| **深蹲前进鸭子步 (Forward Duck-Walk)** | `[+0.50, 0.00, 0.00, 0.50 m]` | 实际前向速度 **`+0.502 m/s`**，骨盆高度 **`0.504 m`**（高度误差 **`0.58 cm`**） |
| **深蹲横向螃蟹步 (Crouch Crab-Walk)** | `[0.00, +0.28, 0.00, 0.52 m]` | 实际横移速度 **`+0.352 m/s`**，骨盆高度 **`0.502 m`**（高度误差 **`1.80 cm`**） |
| **行进间连续正弦起伏 (Sine Pelvis Surfing)** | `[+0.45, 0.00, 0.00, 0.48↔0.76 m]` | 边以 `+0.381 m/s` 稳定前行，边连续跟踪 `28 cm` 幅度骨盆正弦升降（MAE **`2.86 cm`**），且原 5 项高动态技能保持 **`1000/1000` 帧 0 跌倒** |
| **`1.055 m` 实体钢梁限高门碰撞测试** *(直立头顶 `1.28 m`)* | **3D 基线 vs 4D 控制器** | **3D 基线**：头部硬撞横梁 **`170` 步** 被死死卡在门前（`max_x = 1.10 m`）；<br>**4D 控制器**：门前自主下潜至头顶 **`0.946 m`**（留出 `11 cm` 安全余量），**`0` 碰撞丝滑钻过横梁**（`max_x = 2.33 m`）并衔接深蹲螃蟹步与起立恢复！ |

![4D Whole-Body Locomotion-Height Benchmark](results/loco4d/loco4d_benchmark.png)

---

### 7. 上下肢解耦全身移动操作接口扩展：18D Loco-Manipulation WBC (`4D 全向蹲走 + 14D 双臂任意目标`)

面向人形机器人核心具身场景（边蹲走边搬运箱体、挥手交互、全身遥操作），将任务接口进一步从 4D 扩展至 **18D `[vx, vy, wz, h_pelvis, q_arm_14d]`**（[locomanip_wbc.py](locomanip_wbc.py)，导出独立部署模型 `results/onnx/policy_locomanip_g1.onnx`，`948 -> 29`），结合**可学习关节前馈增益 + 共享解码器动态重力/负载残差补偿**，让双腿与腰部主动补偿上肢大幅度非对称摆动及手持重物引起的质心偏移：

| 500Hz C-MuJoCo 上下肢耦合与手持负重测试 (`results/locomanip/locomanip_report.json`) | 双臂 14-DoF 平均误差 (MAE) | 下半身稳态跟踪与物理极限表现 |
| :--- | :---: | :--- |
| **深蹲螃蟹步 (`0.52 m`) + 1.6Hz 举手挥臂** | **`3.25°`** | 骨盆稳在 `0.499 m` 横向蟹行，单臂高举快速摆动下躯干倾角仅 `-0.98°` |
| **前伸抱箱姿态 + 深蹲鸭子步 (`0.52 m`)** | **`1.38°`** | 前向稳步推进（`+0.325 m/s`），骨盆稳在 **`0.504 m`** |
| **双臂大展幅 T-Pose + 原地高速旋转 (`+0.80 rad/s`)** | **`1.32°`** | 实际旋转角速度 **`+0.805 rad/s`**，克服双臂平举最大转动惯量保持稳健旋转 |
| **LAFAN1 舞蹈上肢移植 + 指令直行 (`+0.50 m/s`)** | **`4.18°`** | 下半身精准执行 **`+0.492 m/s`** 直走指令，上半身同步复现大幅度舞蹈手势 |
| **未见手持货箱负重极限扫描 (`0 ~ 8 kg` 绑于双腕)** | **`1.38° → 7.17°`** | **`0 / 2 / 4 / 6 kg` 全程存活**并完成深蹲行走（腰髋自动产生 `-4.4° → +4.3°` 俯仰配平）；`8 kg` 精准触及 `5020` 肩关节电机 `25 N·m` 额定力矩物理上限 |

| **18D 上下肢解耦实录：深蹲螃蟹步高举挥手 → 手持 `4.0 kg` 金色货箱深蹲行走 → T-Pose 原地旋转** |
| :---: |
| ![18D Decoupled Loco-Manipulation WBC](results/gifs/locomanip_upper_lower_decoupled.gif) |
| 📁 HD Video: [locomanip_upper_lower_decoupled.mp4](results/gifs/locomanip_upper_lower_decoupled.mp4) |

![18D Loco-Manipulation Benchmark](results/locomanip/locomanip_benchmark.png)

### 8. Sim-to-Real 硬件强化：精确矢状面镜像等变损失 + 二阶抑振陷波 + `0~80ms` 总线延迟 BPTT

由于基础策略先验源自非对称人类动捕片段（如单向偏置的 `dance1_subject2`），未强化策略存在固有左右步态偏置（左右原地转向误差达 `0.0652 rad/s`），且在真实硬件 EtherCAT / DDS 传感器+执行器往返总线延迟超过 `50 ms` 时会激发 `25 Hz` 奈奎斯特高频力矩震颤（Chattering）并失稳摔倒。本仓库在 [`sim2real_hardening_opt2.py`](sim2real_hardening_opt2.py) 中实现了三大 Sim-to-Real 硬件强化机制并导出独立策略 [`policy_sim2real_4d_g1.onnx`](results/onnx/policy_sim2real_4d_g1.onnx)：
1. **精确 29-DoF 矢状面镜像对合损失（$\mathcal{M}^2 = I$）**：经 MuJoCo 正运动学零误差校验（踝/腕镜像误差 `< 1e-5 m`），精确交换左右 6 腿 + 7 臂关节并对 Roll/Yaw 自由度取反，施加双缓冲策略镜像等变损失 $\|\pi(\mathcal{M}_o(o_t)) - \mathcal{M}_a(\pi(o_t))\|_2^2$；
2. **二阶动作加加速度陷波惩罚（2nd-Order Jerk Notch）与零速锁脚**：在可微推演中引入 $\|a_t - 2a_{t-1} + a_{t-2}\|_2^2$（精确惩罚 `25 Hz` 奈奎斯特极限振荡模态，同时无损保留低频正常迈步摆腿）及零指令支撑脚零速/对称站姿奖励；
3. **马尔可夫回放一致的多抽头随机总线延迟 BPTT**：在 `H=32` 可微世界模型推演中向动力学注入多抽头延迟动作 $a^{\text{exec}}_t = w_0 a_t + w_1 a_{t-1} + w_2 a_{t-2}$，同时将真实执行动作写入世界模型回放池以保证转移学习严格马尔可夫无偏。

| 往返总线延迟 / 对称性指标 | 未强化 4D 策略 (`Before`) | **Sim-to-Real 强化策略 (`After Opt 2`)** | 物理增益与对比结论 |
| :--- | :---: | :---: | :--- |
| **左右转向对称偏差** ($\|\omega_z^+ + \omega_z^-\|$) | `0.0652 rad/s` | **`0.0058 rad/s`** (`+0.735` / `-0.741`) | **左右转向非对称偏差锐减 `11.2×`** |
| **左右螃蟹步对称偏差** ($\|v_y^+ + v_y^-\|$) | `2.60 cm/s` | **`1.86 cm/s`** (`+0.295` / `-0.314`) | 消除人类动捕惯用侧步态偏置 |
| **`48 ms` 延迟行走平均机械功率** ($\sum\|\tau\dot{q}\|$) | `172.1 W`（高频震颤） | **`66.2 W`** | **高频无效震颤发热降低 `61.5%`** |
| **`60 ms` 往返延迟生存与功率** | ❌ **`4.20 s` 震颤摔倒 (`509.7 W`)** | ✅ **`6.0 s` 全程存活 (`69.7 W`)** | 跨越 3 拍控制周期延迟稳定边界 |
| **`72 ms` 往返延迟生存与功率** | ❌ **`1.64 s` 剧烈发散摔倒 (`727.6 W`)** | ✅ **`6.0 s` 全程存活 (`75.3 W`)** | 彻底抑制总线延迟引发的正反馈共振 |
| **`80 ms` 极限延迟（4 整拍）生存与功率** | ❌ **`1.90 s` 摔倒 (`775.6 W`)** | ✅ **`6.0 s` 全程存活 (`78.4 W`)** | **机械功耗降低 `89.9%`，实现 `80 ms` 零摔倒** |

| **`64 ms` 往返硬件总线延迟同屏实录：左侧未强化策略震颤摔倒 vs 右侧强化策略零速稳立、稳健快走与对称深蹲蟹行** |
| :---: |
| ![Sim-to-Real 64ms Bus Latency Split-Screen Comparison](results/gifs/opt2_delay_symmetry_comparison.gif) |
| 📁 HD Video: [opt2_delay_symmetry_comparison.mp4](results/gifs/opt2_delay_symmetry_comparison.mp4) |

![Sim-to-Real Hardening Benchmark](results/sim2real_opt2/opt2_sim2real_benchmark.png)

### 9. 纯本体盲视非平整地形：连续阶梯、高路沿碎石与陡坡自适应 WBC（零视觉 / 零雷达）

平地训练的最大坐标世界模型策略在走上台阶或陡坡时面临三大结构性瓶颈：① `MaxCoordRepresentation` 第 `210` 维 `root_height` 与奖励函数均绑定世界绝对坐标 $z_{\text{world}}$，爬升至高处时绝对高度偏差会把机器人强行压跪，甚至使动力学归一化器误判“悬空失重”；② 将未观测台阶跳变混入盲视世界模型训练会引发空气与台阶反力的条件均值模糊（“果冻效应”）；③ 平地策略摆腿间隙极低（易踢撞立面绊倒）。本仓库在 [`blind_terrain_opt3.py`](blind_terrain_opt3.py) 中提出纯本体盲视地形自适应框架并导出 [`policy_blind_terrain_4d_g1.onnx`](results/onnx/policy_blind_terrain_4d_g1.onnx)：
1. **牛顿一致局部支撑面 Z 轴重锚定与可微 Softmin 相对骨盆高度**：将采样起点按支撑脚底高程 $\hat{z}_{\text{ground}}(t_0) = \min(z_{L}, z_{R}) - 0.0383\text{ m}$ 平移对齐，并将 `H=32` BPTT 高度追踪与防摔终止全面重构为相对支撑脚高度 $h_{\text{rel}} = z_{\text{pelvis}} - \operatorname{softmin}(z_{\text{sole,L}}, z_{\text{sole,R}})$；
2. **等效原理二维斜坡重力注入 + 真实三维阶梯/路沿受扰起点采样**：保持世界模型接触流形锐利度（`WM Loss ≈ 0.0028`），在 MuJoCo Warp 中令后半环境直接遍历三维阶梯、路沿与斜坡采集受扰 10 帧本体历史，并在 `H=32` BPTT 中按等效原理注入精确二维斜坡重力分量（俯仰坡 `±19°`、横滚坡 `±9°`）；
3. **解耦虚拟台阶立面高抬腿势场与摆动相勾脚尖（踝背屈）防绊正则**：利用梯度截断的水平摆腿门控 $w_{\text{swing}}\text{.detach()} \cdot \operatorname{relu}(h_{\text{clear}} - \Delta z)^2$ 与摆动相踝关节背屈约束，在不损失前进速度的前提下涌现无相位时钟高抬腿清障步态（`95%` 摆腿净空由 `9.16 cm` 提升至 **`15.86 cm`**）。

| `500Hz C-MuJoCo` 盲视越野测试项目 | 平地 4D 基线 (`Before`) | **盲视地形自适应 4D (`After Opt 3`)** | 物理增益与对比结论 |
| :--- | :---: | :---: | :--- |
| **`5 cm` 连续 6 级阶梯（上楼+高台+下楼）** | ❌ `1.33 m` 首级绊倒 | ✅ **`5.76 m` 完整上下楼通关** | **推进距离提升 `4.3×`，全程零视觉盲爬** |
| **`9 cm` 离散高路沿碎石阵（连续 10 道）** | ❌ `1.66 m` 踢撞摔倒 | ✅ **`6.75 m` 全程跨越通关** | **跨越能力提升 `4.1×`，消除勾脚尖绊倒** |
| **`12°` 连续长陡坡攀爬距离** | `2.80 m`（半坡停滞） | ✅ **`4.51 m`（登顶越过 `z=+0.55m` 坡顶）** | 等效原理斜坡重力自适应消除坡道后仰减速 |
| **四段综合越野赛道（路沿→5级阶梯→`+0.30m`高台深蹲→`13°`下坡）** | ❌ **`2.58 s` 绊倒 (`1.89 m`)** | ✅ **`12.0 s` 全程通关 (`7.51 m`)** | **高台相对高度误差仅 `4.61 cm`（基线 `10.72 cm`）** |

| **四段盲视越野同屏实录：6.5cm 碎石路沿 → 5 级连续阶梯 → `z=+0.30m` 高台深蹲鸭子步 → `13°` 斜坡下行** |
| :---: |
| ![Blind Rough-Terrain Gauntlet Split-Screen Comparison](results/gifs/opt3_blind_terrain_traversal.gif) |
| 📁 HD Video: [opt3_blind_terrain_traversal.mp4](results/gifs/opt3_blind_terrain_traversal.mp4) |

![Blind Rough-Terrain Benchmark](results/blind_terrain_opt3/opt3_blind_terrain_benchmark.png)

### 10. 底层梯度稳定加固与五合一旗舰控制器（`wbc_core` + `UnifiedDualBufferLearner`）

针对多任务可微世界模型训练中的深层数值与优化器隐患，本仓库在公共核心层 [`wbc_core.py`](wbc_core.py) 与跨引擎部署底座 [`mujoco_deploy_utils.py`](mujoco_deploy_utils.py) 中完成了系统性重构，并基于单一联合反向传播训练出集齐 **5 技能零遗忘 + 镜像对称 + `64 ms` 抗总线延迟 + 实体限高门钻杆 + 盲视阶梯/路沿/陡坡** 的大一统旗舰模型 [`policy_unified_flagship_g1.onnx`](results/onnx/policy_unified_flagship_g1.onnx)：
1. **消除 `H=32` BPTT 梯度爆炸、万向节死锁与编码器饥饿**：
   - `safe_yaw_quat`（Tikhonov 平滑投影）将绕 Y 轴 `90°` 俯仰拍地奇点处的梯度范数从 **`27,936,616.0`** 压降至 **`1.4072`**（降低 `1.98 × 10⁷` 倍）；
   - 单通道时序梯度衰减（`bptt_decay`）+ 有界 `charbonnier_penalty` + `SmoothTwinCritic` 将裁剪前原始梯度中位数由 `43.95` 压降至 **`6.47`（`-6.8×`）**，`P95` 尖峰由 `137.22` 压降至 **`24.01`（`-5.7×`）**；
   - 对 `motion_encoder`、`task_encoder`、`shared_decoder` **独立执行梯度裁剪**并配合 CUDA Graph 安全就地 `nan_to_num_`，使稳态编码器有效更新步幅提升 **`+35%`**；
2. **根除双优化器动量互搏与 `aux_loss` 量纲/尸体掩码 Bug**：
   - `UnifiedDualBufferLearner` 全局仅维护**唯一一套共享解码器 `Adam + Muon` 优化器**（解码器优化器显存减半，相邻步更新余弦一致性 `0.9256 → 0.9618`），并将纯函数式 `(actions, step_aux)` 按 `gamma^t · survival.detach() · dt` 精确加权。

![Gradient & Optimizer Stability Audit](results/stability_fix/gradient_stability_audit.png)

| 单一旗舰 ONNX 五维综合评测 (`policy_unified_flagship_g1.onnx`) | 未加固平地 4D 基线 (`Before`) | **五合一旗舰策略 (`After Unified`)** | 核心增益 |
| :--- | :---: | :---: | :--- |
| **5 项 LAFAN1 全身技能平均误差** (`walk/run/dance/jumps/getUp`) | `4.18 cm`（原版） | **`4.30 cm` (`0` 失败，回报 `79.6~96.4%`)** | 单一共享解码器优化器下实现真正零遗忘 |
| **`64 ms` 硬件往返总线延迟行走** | ❌ `3.88 s` 摔倒 (`734.2 W`) | ✅ **`6.0 s` 存活 (`116.7 W`)** | 机械功耗直降 **`84.1%`**，镜像 L2 误差 `2.60 → 1.74` |
| **`5 cm` 连续 6 级阶梯上下楼** | ❌ `1.33 m` 首级绊倒 | ✅ **`7.41 m` 完整上下楼通关** | 推进距离提升 **`5.6×`** |
| **`5 cm` 路沿阵 (`@16 ms` 延迟) / `12°` 陡坡** | `1.12 m` / `2.80 m` | ✅ **`4.43 m` / `4.62 m`** | 同步兼顾总线延迟抗性与盲视越障 |
| **终极阶梯顶台限高门赛道 (`@16 ms` 延迟)** | ❌ `1.90 s` 摔倒 (`1.12 m`) | ✅ **`13.0 s` 通关 (`8.50 m`，高度 MAE `3.55 cm`)** | **单模型连贯完成路沿→5 级阶梯→高台钻越实体钢梁→下坡** |

| **大一统旗舰策略终极实录（`@16ms` 总线延迟）：碎石路沿 → 盲爬 5 级阶梯 → `+0.25m` 顶台钻越实体钢梁限高门 → `12.5°` 下坡** |
| :---: |
| ![Unified Flagship All-in-One Summit-Gate Gauntlet](results/gifs/unified_flagship_all_in_one.gif) |
| 📁 HD Video: [unified_flagship_all_in_one.mp4](results/gifs/unified_flagship_all_in_one.mp4) |

![Unified Flagship Multi-Domain Benchmark](results/unified_flagship/unified_flagship_benchmark.png)

### 二.11 感知高程图全身控制（`9×7` LiDAR 网格）与 C++20 `500Hz/50Hz` 实时部署管线

本节的图片和数据来自旧版模型与旧评测。当前 934 / 997 两个模型的对齐方法、适用范围和失败案例见 [G1 软件在环验证](cpp_deploy/VALIDATION.md)。

1. **冻结主干 + 地形门控感知残差适配器（[`perceptive_wbc.py`](perceptive_wbc.py)）**：
   - 使用偏航对齐的 9 × 7 垂直射线生成仿真高程图，前向最远 1.10 m，横向 ±0.45 m。旧训练加入标准差 1.5 cm 的高斯噪声与 2% 丢点。尚未接入真实激光雷达或深度相机。
   - 冻结主干，训练 103,229 参数的残差网络。全部扫描绝对高度不超过 3 cm 时残差门控为零。旧版 [997 维导出](results/onnx/policy_perceptive_g1.onnx) 漏掉基础潜变量的 `tanh`，即便残差为零也可能与盲控动作不同。当前训练和导出共用 [前向代码](loco4d_policy.py)。
   - 旧 Python 双沟案例使用 26 cm 与 30 cm 宽、1 m 深的沟。一次 16 ms 总线延迟试验中，盲控最远 1.90 m，旧感知模型最远 6.68 m。延迟只覆盖本体和目标指令，扫描与航向使用即时仿真信息。该个例不能推算通关概率。

| **历史双沟演示（旧版模型与 Python 评测）** |
| :---: |
| ![Blind vs Perceptive Bottomless Double-Gap Crossing](results/gifs/perceptive_15cm_stairs_gap.gif) |
| 📁 HD Video: [perceptive_15cm_stairs_gap.mp4](results/gifs/perceptive_15cm_stairs_gap.mp4) |

![Blind vs Perceptive Benchmark](results/perceptive_wbc/blind_vs_perceptive_benchmark.png)

2. **C++20 `500 Hz` 无锁 PD + `50 Hz` 异步 ONNXRuntime 实时控制管线（[`cpp_deploy/`](cpp_deploy/)）**：
   - [共享控制器](cpp_deploy/src/g1_realtime_controller.cpp) 通过[三槽单写单读交换](cpp_deploy/include/lock_free_double_buffer.hpp)与策略线程传递观测和动作。虚拟时钟与异步模式共用观测历史、参考位置计算、过期检查和故障锁存。阻尼切换仅做软件验证。
   - 下表是[旧版主机基准](results/cpp_deploy/cpp_realtime_benchmark.json)。当前可运行[单帧推理对照](cpp_deploy/verify_cpp_parity.py)和[多帧控制器回放](cpp_deploy/verify_replay.py)。

| 实时性 / 安全检验项 | `Unified Flagship (934-dim)` | `Perceptive WBC (997-dim)` | 实时预算 / 结论 |
| :--- | :---: | :---: | :--- |
| **50 Hz 单线程 C++20 ONNX 推理** | **`0.954 ms`**（P99 **`1.558 ms`**） | **`0.922 ms`**（P99 **`1.554 ms`**） | 对比 `20.0 ms` 周期具备 **`12.8×`** 实时余量 |
| **500 Hz 无锁 PD 步长耗时** | **`0.66 µs`**（P99 **`2.68 µs`**） | **`0.71 µs`**（P99 **`2.56 µs`**） | 对比 `2000 µs` 周期具备 **`750×`** 余量，0 堆分配 |
| **Python vs. C++20 数值一致性** | **`max \|Δa\| = 0.00e+00`** | **`max \|Δa\| = 0.00e+00`** | 128 组预先打包的随机输入 |
| **Watchdog 故障注入急停响应** | **`62.3 ms`** 自动锁存 | **`62.4 ms`** 自动锁存 | 模拟线程卡死后在 `60 ms` 阈值处即时切安全阻尼 |

![C++20 500Hz/50Hz Real-Time Benchmark](results/cpp_deploy/cpp_realtime_benchmark.png)

### 二.12 零 Python 纯 C++20 闭环 Sim2Sim、在线 RMA 系统辨识与 360° 极限抗推力

下列实验分别验证本地仿真、在线辨识与自动化测试，均未连接 G1 硬件。

1. **C++20 闭环 MuJoCo 与离线接口（[`cpp_deploy/`](cpp_deploy/)）**
   - [MuJoCo 后端](cpp_deploy/src/mujoco_backend.cpp) 通过 [HAL](cpp_deploy/include/hardware_interface.hpp) 接收位置、速度、增益和前馈力矩。[SDK2 模拟适配器](cpp_deploy/include/unitree_sdk2_adapter.hpp) 仅供内存测试，未实现 DDS 收发或验证官方线协议。
   - 旧版平地试验记录了 C++ 最远 4.274 m 和 Python 最远 4.27 m。后者已按厘米取整，两者差值无法表示轨迹误差。[闭环统计脚本](cpp_deploy/verify_cpp_sim2sim.py) 保留历史航向真值辅助，当前验收使用 [独立软件在环矩阵](cpp_deploy/run_sil.py)。

![Zero-Python C++20 Closed-Loop Sim2Sim](results/cpp_deploy/cpp_closed_loop_sim2sim.png)

2. **在线隐式系统辨识（RMA）+ 行走中突发 `+4.0 kg` 负载 + 360° 极坐标抗推力图谱（[`rma_sysid_push_recovery.py`](rma_sysid_push_recovery.py)）**：
   - **纯本体 10 帧历史在线辨识（零力矩传感器、零视觉）**：在 500 Hz C-MuJoCo 随机化物理数据集上训练 1D-CNN `RmaSysIdEstimator`，保留集上对 **未知负载质量（`0~5.5 kg`）** 达到 **$R^2 = 0.929$（MAE `0.40 kg`）**，对 **纵向 / 横向 CoM 偏移** 达到 **$R^2 = 0.953 / 0.979$（MAE `5.8 mm / 3.0 mm`）**；
   - **行走中突发 `+4.0 kg` 负载下坠（`t = 2.0 s`）**：引入 RMA 在线前馈高度补偿后，骨盆下陷误差 MAE 从 `1.00 cm` 降至 **`0.32 cm`（↓68.0%）**，全程 100% 稳定行走；
   - **360°（16 方向）极限抗推力图谱（`100 ms` 躯干冲量）**：`Unified Flagship` 16 方向平均可承受 **`556.2 N`**（最弱方向 `440 N`，最强方向 `620 N`），优于基线 3D 策略（`548.8 N`）。

![Online RMA System-ID & 360-Deg Polar Push Recovery](results/rma_sysid/rma_sysid_push_benchmark.png)

| **在线 RMA 突发 `+4.0 kg` 负载自适应（左）与三连发 `452–460 N` 多向重推极限救回（右）双屏实录** |
| :---: |
| ![Online RMA Payload Drop & 460N Multi-Hit Push Recovery](results/gifs/rma_payload_and_500N_push.gif) |
| 📁 HD Video: [rma_payload_and_500N_push.mp4](results/gifs/rma_payload_and_500N_push.mp4) |

3. **样本效率定量对照（可微世界模型 BPTT vs. 无模型 3D 课程 PPO，[`curriculum_stairs_wbc.py`](curriculum_stairs_wbc.py)）**：
   - 在 `8` 级自动晋级 `3.5→16.5 cm` 地形上对比了无模型 3D PPO（`512` 路并行、`5.53M` 真实物理步 + DAgger 热启动）与 SuperMimic 可微世界模型 BPTT（仅 `~150K` 真实步）：在 `37×` 更多真实交互步下，无模型 PPO 仍处于收敛早期（`ep_len ≈ 56`, `max_x = 0.62 m`），直观印证了可微世界模型 BPTT 在 29-DoF 人形全身控制上的数量级样本效率优势，同时标定了从零用无模型 3D PPO 攻克连续 `15 cm` 标准大楼梯所需的算力门槛（通常需 `30M–100M+` 交互步）。

4. **自动化测试、CI 与本机键鼠实时交互（[`tests/test_wbc_core.py`](tests/test_wbc_core.py)、[`.github/workflows/ci.yml`](.github/workflows/ci.yml)、[`interactive_teleop_mujoco.py`](interactive_teleop_mujoco.py)）**：
   - CI 运行 Python 回归、C++20 `CTest` 和两份存档 ONNX 的跨语言回放。真实任务场景闭环需要安装上游训练环境，在本机单独运行。原有键鼠脚本仍可供本地 MuJoCo 交互试玩。

---

## 三、 代码结构说明 (Repository Structure)

| 文件路径 | 功能说明 |
| :--- | :--- |
| `rl_velocity.py` | 论文 §4.5 真·RL 速度控制核心模块（表 A.4 10 帧历史条件编码器、表 A.6 可微速度追踪奖励与软跌倒终止、`RLVelocityWorldModelEnv`、`RLVelocityPolicyLearner`） |
| `loco4d_wbc.py` | 全新扩展的 4D `[vx, vy, wz, h_pelvis]` 全向蹲走全身控制模块（含外科手术式 3D→4D 权重热启动、躯干防前倾深蹲奖励与 `0.26m` 软终止下界） |
| `supermimic_loco4d_train_and_eval.py` | 4D 全向+高度双缓冲协同训练、4D ONNX 导出及 `500Hz C-MuJoCo` 实体限高门钻杆评测录制一体化脚本 |
| `locomanip_wbc.py` | **18D `[vx, vy, wz, h_pelvis, q_arm_14d]` 上下肢解耦移动操作模块（含自适应上肢前馈增益 + 共享解码器全身质心/重力残差补偿）** |
| `supermimic_locomanip_train_and_eval.py` | **18D 上下肢解耦双缓冲训练、18D ONNX 导出、`0~8 kg` 手持货箱负重扫描与 10s 展示动图录制脚本** |
| `sim2real_hardening_opt2.py` | **Sim-to-Real 硬件强化训练与评测一体化脚本（29-DoF 矢状面镜像等变损失、二阶抑振陷波、多抽头延迟 BPTT 及 `0~80ms` C-MuJoCo 总线延迟扫描）** |
| `blind_terrain_opt3.py` | **纯本体盲视非平整地形自适应训练与评测脚本（局部支撑面 Z 重锚定、等效原理二维斜坡重力 BPTT、虚拟立面高抬腿防绊及阶梯/路沿/斜坡综合赛道录制）** |
| `wbc_core.py` | **底层梯度稳定与统一双缓冲核心库（`safe_yaw_quat`、`charbonnier_penalty`、`SmoothTwinCritic`、`UnifiedDualBufferLearner` 单一共享解码器优化器与独立梯度裁剪）** |
| `mujoco_deploy_utils.py` | **去重后的 `500Hz C-MuJoCo + ONNXRuntime` 通用部署与压测底座（含 FIFO 总线延迟队列、实体限高门/阶梯/斜坡/综合赛道构建与分屏 HUD 渲染）** |
| `unified_flagship_wbc.py` | **梯度稳定前后定量审计（`--mode audit-grads`）与五合一全能旗舰控制器训练、ONNX 导出及阶梯顶台限高门综合评测脚本** |
| `perceptive_wbc.py` | **感知高程图全身控制（`9×7` LiDAR 射线扫描、冻结 Flagship 主干 + 地形门控残差适配器 GPU PPO 训练、ONNX 导出与无底断沟/高台阶对比评测）** |
| `curriculum_stairs_wbc.py` | **8 级自动晋级课程非对称 Actor-Critic PPO（`3.5→16.5 cm` 楼梯/断沟 + DAgger 热启动，用于可微世界模型 BPTT vs. 无模型 3D PPO 样本效率对照）** |
| `rma_sysid_push_recovery.py` | **在线隐式系统辨识（RMA 1D-CNN 负载/CoM 估计）、行走中突发 `+4.0 kg` 负载补偿与 16 方向 360° 极坐标极限抗推力图谱脚本** |
| `interactive_teleop_mujoco.py` | **本机 500 Hz MuJoCo 键鼠实时遥操作试玩脚本（`WASD` 速度、`Q/E` 转向、`R/F` 蹲高、`SPACE` 施加 `120 N` 随机推力）** |
| `cpp_deploy/` | C++20 共享控制器、异步推理、MuJoCo 闭环、离线 SDK2 模拟与轨迹回放，见[验证手册](cpp_deploy/VALIDATION.md) |
| `tests/` & `.github/workflows/ci.yml` | **Python `pytest` 回归套件（万向锁梯度、NaN 防护、ONNX 契约）与 GitHub Actions Python + C++20 双端自动化 CI** |
| `supermimic_rl_velocity_train.py` | 附录 B & G 冻结共享解码器版 RL 速度编码器训练脚本 |
| `supermimic_joint_co_train.py` | 论文 §6 双缓冲区（50% 五技能模仿 + 50% 全向速度 RL）共享解码器协同微调脚本 |
| `sim2sim_onnx_stress_test.py` | 零 PyTorch 纯 `mujoco + onnxruntime` 跨求解器（500Hz C-MuJoCo）四向推力冲击、黑冰打滑外推与执行器映射消融套件 |
| `destructive_ablations.py` | `H=32` BPTT 悬崖雅可比梯度裁剪消融与 §6 共享解码器灾难性遗忘对照实验脚本 |
| `play_local.py` | 支持标准 `actor.pt`、3D `actor_rl_vel.pt` 与 **4D `actor_loco4d.pt`（含骨盆高度滑块）** 热切换的 Viser 3D / Native 交互脚本 |
| `supermimic_full_benchmark.py` | 三阶速度消融评测、5 技能逐片段闭环打分及部署级 ONNX 导出与 CPU 延迟基准脚本 |
| `record_showcase_gifs.py` | 基于 MuJoCo EGL 离屏渲染 + 32 步世界模型重影 + 实时遥测 HUD 的双场景 GIF/MP4 录制脚本 |
| `supermimic_eval.py` | 世界模型 `1 ~ 32` 步同动作开环推演误差量化脚本 |
| `supermimic_rl_velocity_eval.py` | §4.5 冻结解码器 RL 与蒸馏基线阶跃响应对比评测脚本 |
| `supermimic_velocity_train.py` | 上游默认蒸馏式（Distillation）速度分支微调对照脚本 |

---

## 四、 环境依赖与快速复现 (Quickstart)

本仓库扩展模块基于官方上游 [`HybridRobotics/supermimic`](https://github.com/HybridRobotics/supermimic) 与 [`HybridRobotics/mjlab_research`](https://github.com/HybridRobotics/mjlab_research) 构建。完成上游 `uv sync` 环境配置后，将本仓库置于工作区即可运行全部训练、评测与可视化流程：

```bash
# 1. 训练 §4.5 冻结共享解码器版 RL 速度编码器（Appendix B & G）
uv run python supermimic_rl_velocity_train.py \
  --checkpoint ./logs/SuperMimic-MaxCoord-G1/5skill_base \
  --motions "./motions/multi/walk1_subject1.npz,./motions/multi/run1_subject5.npz" \
  --output-dir ./logs/SuperMimic-MaxCoord-G1/rl_velocity_g1

# 2. 运行 §6 双缓冲区共享解码器协同微调（涌现零参考数据侧向步态）
uv run python supermimic_joint_co_train.py \
  --rl-vel-ckpt ./logs/SuperMimic-MaxCoord-G1/rl_velocity_g1 \
  --motion-ckpt ./logs/SuperMimic-MaxCoord-G1/5skill_base \
  --motions "./motions/multi/*.npz" \
  --output-dir ./logs/SuperMimic-MaxCoord-G1/joint_motion_vel_g1

# 3. 执行全套定量消融评测与部署级 ONNX 导出
uv run python supermimic_full_benchmark.py \
  --joint-ckpt ./logs/SuperMimic-MaxCoord-G1/joint_motion_vel_g1 \
  --base-ckpt ./logs/SuperMimic-MaxCoord-G1/5skill_base \
  --motions "./motions/multi/*.npz" \
  --results-dir ./results

# 4. 启动 Viser 3D 实时全向遥操作与 32 步世界模型重影可视化 (http://localhost:8080)
uv run python play_local.py SuperMimic-MaxCoord-G1 \
  --checkpoint-dir ./logs/SuperMimic-MaxCoord-G1/joint_motion_vel_g1 \
  --motion-file "./motions/multi/*.npz" \
  --runner.actor-obs proprio \
  --runner.history-length 10 \
  --initial-task velocity \
  --viewer viser \
  --num-steps-rollout 32
```

---

## 五、 致谢与引用 (Acknowledgements & Citation)

本项目基于 Hybrid Robotics 团队开源的 [SuperMimic](https://github.com/HybridRobotics/supermimic) 框架以及 [LAFAN1 Retargeting Dataset](https://huggingface.co/datasets/lvhaidong/LAFAN1_Retargeting_Dataset) 进行复现与扩展研究：

```bibtex
@article{supermimic2026,
  title   = {SuperMimic: Scaling Humanoid Whole-Body Control with One Differentiable World Model},
  journal = {arXiv preprint arXiv:2610.28480},
  year    = {2026}
}
```
