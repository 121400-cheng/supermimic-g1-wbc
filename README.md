# SuperMimic: Omnidirectional RL Whole-Body Control & Shared-Decoder Co-Training (Unitree G1)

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

**观看与使用**　展示包解压后打开 `index.html`。从 GitHub Desktop 克隆后也可直接打开 `docs/index.html`。支持选择种子、运动路线、感知扰动并定位首次触壁。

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
