# G1 第三轮验证 · 公开真机数据、千场仿真与短训练

2026-12-13 · 无自有真机 · 全部离线 · 29 个关节 · 934/997 维策略

**当前决策是保留原模型和默认控制器。** 建议在已知双沟的感知研究中启用 `--masked-scan` 对照，在具备独立参考姿态的仿真中评估 `--fixture-error-mrad`。双沟碰壁、上楼失败和低层接口实测仍是阻塞项。公开记录用于检验算法假设和限定参数范围。不同机器人、固件、控制器或载荷的参数需要在目标设备上重新确认。

[可核对的汇总](../review/g1-next/evidence.json) · [千场逐项结果](../review/g1-next/reproduced-pairs.csv) · [训练后对照](../review/g1-next/learned_final-scores.csv) · [前轮原始判据](PROGRESS.md)

## 1. 没有真机，能从其他机器学到什么

选用 [NVIDIA Anchor-Lab](https://huggingface.co/datasets/nvidia/Anchor-Lab) 的物理台架记录。发布方标注 Apache-2.0，说明了实验室配置依赖和字段单位字典不完整的限制。固定在[数据版本 647edd5](https://huggingface.co/datasets/nvidia/Anchor-Lab/tree/647edd5787cd764cdc041103ad282dc59214d919)，按官方 LFS SHA-256 核验 33 个文件，共约 151.7 MB。原始文件保存在本机 `runs/g1_external/`，不随 Git 分发。

| 可识别的量 | 实际证据和用途 | 缺口 |
|---|---|---|
| 右腿六关节的命令到位置响应 | 六个关节各自按名称拟合。输入只用当前和过去的 `command_q`，输出与 `actual_q` 比较 | 有效响应包含闭环、负载和滤波影响。不能直接写入 MuJoCo 电机时间常数 |
| 估计力矩的数值关系 | `tau_est` 对位置误差、负速度和常数项回归，用于发现通道、符号与数量级异常 | 没有外部力矩传感器真值。回归系数不能视为真实刚度、阻尼或力矩上限 |
| 实际记录的时间间隔 | 15 段多关节记录共 179,970 帧，各段中位间隔约 2 ms，超过 4 ms 的间隔累计 30 个 | 记录的时间差不能分解传感、网络、计算、执行延迟 |
| 未来设备上的零位和漂移 | 可用已知夹具误差对估计器做敏感性分析 | 仅靠目标角减反馈角无法分离重力挠曲、跟踪误差和编码器零位。缺少本机静止参考、双腿负载、基座 IMU 和同步位姿真值 |

### 跨姿态验证

[多关节清单](../tools/anchor_g1.lock.json) 有三种姿态、五种运动。姿态 A/B 中各四段用于训练，A/B 的扫频两段用于选择正则化强度，C 的五段整段留出。预处理检查文件签名、实验唯一性、时间戳严格单调、字段对齐、有限值及位置误差符号。使用实际时间戳向过去查询，任何抽头都不得读取未来值。数值误差一律保留源字段单位，角度和力矩不跨量纲比较。

[拟合工具](../tools/fit_anchor_g1.py) 为每关节拟合两种有效响应。一种在 0–200 ms 的 10 ms 网格上选择纯时间平移并拟合常量偏移。另一种使用同一网格的因果有限冲激响应滤波器（FIR），约束抽头和为 1。训练得到的平移量在 30–80 ms 间，只表示该组试验中对齐位置曲线的有效平移量。

- 姿态 C 的位置 RMSE，直接使用当前命令为 0.05205，时间平移为 0.07296，FIR 为 0.07240。右髋俯仰一项从 0.10933 增至 0.17334，抵消其余五关节的改善。跨姿态常量偏移失效，直接搬用会误导调参。
- 另一条独立回归用同拍的 `command_q − actual_q`、`−dq` 与截距估算 `tau_est`。在 C 上常均值基线 RMSE 为 4.4723，回归为 0.1437。这是同拍关系，若反馈中已含相同控制计算，拟合优度可能很高。没有做力矩真值验证。

[拟合参数及留出结果](../review/g1-next/fit-model.json) · [逐实验逐关节分数](../review/g1-next/fit-scores.csv)

### 独立单关节复验

发现姿态问题后，另外取 [18 段单关节多正弦试验](../tools/anchor_single.lock.json)，六个关节各三种姿态，只评被激励的关节。冻结多关节模型。对每种方法，用该记录最初 1 秒内有完整历史的样本估计一个常量残差，从 1 秒起计分。全程不再更新，总共评估 1,125,142 个目标关节时刻。初段校正使用了实测角，只适用于已有一小段反馈的情形。

| 位置 RMSE，按有效时刻加权 | 未做初段校正 | 用首秒校正 |
|---|---:|---:|
| 当前命令 | 0.05102 | 0.02193 |
| 时间平移 | 0.05173 | **0.01510** |
| FIR | 0.05278 | 0.01837 |

同样校正首秒后，时间平移在 18 段中全部优于当前命令，总体 RMSE 下降约 31.1%。FIR 有 15 段优于平移，但右髋偏航三段误差更大，导致总体表现落后。保留简单模型作为离线参考。六个关节都来自同一公开数据源，独立试验无法证明跨机器人泛化。全程使用首秒校正的收益也不能当作启动前静止零位校准的收益。

[独立评估](../review/g1-next/transfer-summary.json) · [18 段逐项结果](../review/g1-next/transfer-scores.csv) · [独立复验程序](../tools/check_anchor_transfer.py)

### 与本项目仿真的分布差距

[覆盖检查](../tools/check_anchor_coverage.py) 读取第二轮的四条无延迟名义轨迹，按名称映射右腿六关节。假设两边字段单位、轴向定义和目标语义一致，逐关节比较各信号是否超出 15 份台架文件的全局最小至最大范围。感知策略平地的目标角、实际角、位置误差、角速度分别有 9.28%、16.04%、61.41%、14.47% 的关节采样点越界。双沟位置误差的越界比例为 63.09%。这属于边际范围比较，区间内也可能是未覆盖的联合状态。不能解释为真实机器人误差率或失效率。

[范围明细](../review/g1-next/coverage.csv)。下一批数据优先补同一机型的双腿负重行走、起步、转向和阶梯，需同时记录左右关节、PD 目标和增益、足底支撑、IMU、设备与主机时刻以及独立位姿测量。若要研究地形输入，还需要与机身同步的深度图、有效掩码和相机外参。重定向动作适合参考姿态和动作覆盖分析，例如 [THU-MARS/OMG-Data](https://huggingface.co/datasets/THU-MARS/OMG-Data) 的动作是下一帧参考位姿，不宜用其识别底层电机响应。

## 2. 关节零位与状态估计

[新的静止参考估计器](include/sensor_frontend.hpp) 对 29 个反馈角逐关节估计相对于独立参考的偏移。检验采样连续性、静止性、参考差距和方差。仅在本体观测侧修正，保留原始模拟电机位置反馈。模型简化为采样链路偏移。若未来设备伺服也使用有偏编码器，需重新建模。仿真用固定姿态的默认角度叠加独立均匀参考误差。真实站立时设定角不等于实际角，没有夹具或独立标定时不可直接套用。

| 30 秒平地，均含 20 秒陀螺分段校准 | 未修正关节 | 参考误差 ±2 mrad |
|---|---:|---:|
| 已知问题集 | 24/30 | 30/30 |
| 其中种子 907 最大横偏 | 42.7 cm | 12.1 cm |
| 20 个新种子 × 两份模型 | 38/40 | 40/40 |
| 新种子最大横偏 | 28.7 cm | 21.1 cm |
| 新种子平均最大横偏 | 10.6 cm | 9.0 cm |

已知组 15/30 场和新组 19/40 场的横偏仍增加。已知组最差场距 25 cm 门槛仅约 1 mm。短测和长测分别统计，不能把通过场数增加解释成每场都有改善。原种子 907 再加 ±8 mrad 压力通过 6/6，仅为定向复测。[已知问题复核](../review/g1-fixture.csv) · [新种子复核](../review/g1-next/fixture_new-results.csv)

## 3. 千场配对回归

[试验定义](../tools/paired_campaign.py) 固定随机源 20261213，先写计划，随后每个工况用同一策略、场景、速度、种子和传输设置跑对照与候选。延续上一轮任务阈值。虚拟时钟 500 Hz、策略 50 Hz，异步系统调度单独验证。速度、零位误差、遮挡及动力学设定均是人为压力条件。

- **平地** 250 对，6 秒，0.50/0.65/0.80/0.95 m/s。均有编码器偏差、噪声和陀螺分段校准，仅候选有 ±2 mrad 参考修正。两组均 250/250，平均最大横偏从 5.30 降至 4.75 cm，最差横偏从 15.11 增至 23.83 cm。
- **双沟** 250 对，7 秒，0.64/0.74/0.84/0.94 m/s。首沟宽 20/23/25/27/29 cm，第二沟宽再加 4 cm。两组使用同一 997 权重及跨沟辅助，均有 2% 独立缺测、每帧 15% 概率的 3×3 遮挡以及 0/20/40 ms 扫描延迟。对照填 −0.60 m，候选将有效性与高度分开，逐格仅使用 40 ms 内有效历史，过期清零，传输尚未到帧时也补零。有效深坑仍可为 −0.60 m。两组差异包含扫描启动填充值。零延迟子集也从 3/86 提高至 34/86。
- **结果** 双沟任务达标从 12 增至 103，跌倒从 150 降至 79，达标且无壁面或坑底接触从 6 增至 28。总接触场数从 208 增至 213。第 231、495 对由过关变为跌倒，均为 0.94 m/s。保留上述四条原始 CSV。此组刻意制造了密集缺测，不能与上一轮常规双沟的分母混用。
- **判定** 传感器前端改善了这类故障中的恢复能力。仍有 75 场达标同时记录到接触。保留碰壁和跌倒为单独阻塞项，跨沟规划还需考虑支撑相位和低速下的提速预算。

## 4. 感知训练、驱动模型与接口

**训练。** [两组真实 GPU 短训练及复现](PERCEPTION_TRAINING.md) 从同一检查点各进行 64 轮更新，每组 196,608 条转移。改进配方增加因果缺测处理、连续遮挡、延迟、干净输入一致性项和足地支撑惩罚，控制输入保持 997 维。GPU 留出组 128 个环境，退化条件的 3 秒完成数，初始、继续训练、改进配方分别为 50、56、53。改进配方上楼仅完成 1/63。每组只训练一个种子，训练过程中多次出现求解器达到迭代上限的提示。

[独立 C++ 复核](../tools/eval_perception_sil.py) 用三份固定检查点分别重导全精度 ONNX，并在相同输入下复核 PyTorch 前向。每个模型 5 场平地，五条双沟路线各 5 场。统一使用有效性处理、速度和横偏反馈，关闭跨沟提速以观察策略自身表现。GPU 与 CPU 的缺测历史上限均为 40 ms，遮挡分布不同。GPU 有连续 3–7 帧遮挡，CPU 压力设为逐帧独立遮挡。

| 策略 | 平地 | 双沟达标 | 双沟达标且无接触 | 双沟跌倒 |
|---|---:|---:|---:|---:|
| 原始权重 | 5/5 | 6/25 | 1/25 | 19/25 |
| 继续训练 64 轮 | 5/5 | 8/25 | 2/25 | 17/25 |
| 改进配方 64 轮 | 5/5 | 6/25 | 0/25 | 16/25 |

候选走完了 9 场，仍有跟踪超限。不能据此升级默认权重。下一次训练应拆开遮挡、奖励、延迟和一致性约束，在相同求解器设置下增加训练种子，分别检查上楼首阶、摆动脚下探、落脚冲击、横偏及速度。

**执行器。** [驱动压力试验](DRIVE.md) 增加速度降额、死区、额外传动损耗、热负荷代理和综合工况。48 场中平地 24/24，盲控双沟 0/12，感知双沟在 0 和 4 ms 一阶惯性下分别 4/6、6/6。4 ms 有碰壁案例，不能以此选定电机常数。公开台架数据的初步拟合未写入驱动参数。

**SDK2。** [离线接口验证](SDK2_OFFLINE.md) 根据 [Unitree SDK2 的 G1 示例](https://github.com/unitreerobotics/unitree_sdk2/blob/b7fec6020eb93d4c059a6edf19905e12a75a8d3d/example/g1/low_level/g1_ankle_swing_example.cpp) 及[同版生成类](https://github.com/unitreerobotics/unitree_sdk2/tree/b7fec6020eb93d4c059a6edf19905e12a75a8d3d/include/unitree/idl/hg) 核对 PR 模式 29 关节顺序、35 槽映射、模式字段、采样时刻、设备计数及 CRC。本地非零合成样本与官方对象逐字节相同，LowState 为 2,092 字节，LowCmd 为 1,004 字节。只验证了本地对象布局。未启动 DDS，未抓包，未连接硬件，未验证 CDR、时钟同步、固件兼容或物理急停。

## 5. 复核与复现

本机 WSL 完整 Python 回归 100 项通过，含实际 GPU 短训练边界。三个 CTest 目标连续复测 10 次。补充无回波有效性处理后重建，重新运行 1,000 场矩阵及 90 场训练后对照。两次的逐场 CSV 指纹均匹配。脚本 `tools.audit_g1_stage` 比对计划、模型、场景、结果指纹，重算已保留的回归案例并导出精简证据。千场矩阵保留逐场摘要与哈希，完整 CSV 只保留前四对和所有退步案例。校准和训练文件未覆盖旧版本。

### 独立运行数据拟合

在项目根目录，使用 Python 3.11+、NumPy、PyArrow 和 curl。前三条可独立于训练环境运行。示例每次指定新输出目录。数据下载仅访问清单中锁定的 Parquet，不拉取远端代码。第四步的跨试验验证也只需要上述依赖。最后一步需要本机上一轮轨迹。

```bash
python -m tools.fetch_anchor_g1 runs/g1_external/anchor
python -m tools.fetch_anchor_g1 runs/g1_external/single --single
python -m tools.fit_anchor_g1 runs/g1_external/anchor runs/new-stage/fit
python -m tools.check_anchor_transfer runs/g1_external/single runs/new-stage/fit/model.json runs/new-stage/transfer
python -m tools.check_anchor_coverage runs/g1_external/anchor runs/g1_1213/candidate runs/new-stage/coverage.csv
```

### 运行仿真

使用[项目环境说明](VALIDATION.md)中的 Linux 或 WSL 环境。本机的 `runs/g1_1213` 包含上一轮原始证据。若换工作站，可先运行[上一轮批量入口](validate_candidate.sh)并把 `prior` 指向新结果。短训练产生的权重按[训练说明](PERCEPTION_TRAINING.md)获取，下面的 `control` 与 `robust` 指向本机已有文件。

```bash
cd "$(git rev-parse --show-toplevel)"
SM=$HOME/supermimic_ws/supermimic
source "$SM/.venv/bin/activate"
export PYTHONPATH="$PWD:$PYTHONPATH" MUJOCO_GL=egl OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
ckpt="$SM/logs/SuperMimic-MaxCoord-G1"
build=$(mktemp -d)
prior=runs/g1_1213
out=runs/new-stage
control=runs/perceptive_control_1213/actor_perceptive.pt
robust=runs/perceptive_robust_1213/actor_perceptive.pt
bash cpp_deploy/build_sil.sh "$build"
PERCEPTIVE_SMOKE_CHECKPOINT="$ckpt/unified_flagship_g1" python -B -m pytest -q -p no:cacheprovider tests
python -m tools.fixture_holdout --root "$prior" --build-dir "$build" --output-dir "$out/fixture_new" --jobs 6
for label in matrix reproduced; do
  python -m tools.paired_campaign --build-dir "$build" --models-dir "$prior/models" --output-dir "$out/$label" --jobs 8
done
for label in learned learned_final; do
  python -m tools.eval_perception_sil --checkpoint-root "$ckpt" --control "$control" --robust "$robust" --build-dir "$build" --output-dir "$out/$label" --jobs 6
done
python -m tools.audit_g1_stage "$out" runs/new-stage-audit
```

如只需一轮数据，可只运行 `matrix` 和 `learned`，跳过依赖两次结果的审核命令。快速冒烟用 `--pairs 4`。原机完整复核可使用 `python -m tools.audit_g1_stage runs/g1_next runs/another-audit`，目标目录需尚未创建。对固定版本 SDK 的复核另见[校验程序](tests/check_sdk2_reference.py)。所有数据和代码路径相对于当前仓库，WSL 上游依赖、外部模型和 `runs/` 大文件不随源码分发。
