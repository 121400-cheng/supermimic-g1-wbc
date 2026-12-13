# G1 步态相位与双沟落点

**保留原默认策略。** 这轮验证了一个具体问题。用当前可获得的关节历史和地形扫描，可以较准确地预测 100 ms 后哪只脚承重。直接据此调节关节，仍会损失原本能无碰完成的路线。现有证据支持继续做落点定位和动作响应实验，尚不足以替换策略或推断目标 G1 的真机表现。

[离线逐帧对照](../review/g1-step/index.html) · [成绩表](../review/g1-step/scores.csv) · [配对统计](../review/g1-step/summary.json) · [验收结论](../review/g1-step/decision.json) · [冻结方案](../tools/STEP.md) · [上一阶段](STRIDE.md)

## 先看完整任务

每组两个种子，回归组复用旧路线。主留出组有五条新双沟、两条新楼梯和一组平地，每条运行标准与组合扰动两种链路。表中双沟每格依次写通过场数、其中无碰通过场数。无碰要求全程未检测到足部触壁或触底。压力试验在组合扰动上追加传感器噪声、局部遮挡和缺测，单独计分。

| 配置 | 回归双沟 48 场 | 新双沟 20 场 | 新双沟跌倒 | 压力双沟 10 场 | 主试验通过 /110 |
|---|---:|---:|---:|---:|---:|
| 基础对照 `base` | 18 / 6 | 9 / 6 | 10 | 2 / 2 | 62 |
| 相位抬脚 `lift` | 16 / 0 | 15 / 0 | 3 | 4 / 0 | 66 |
| 抬脚加落点修正 `step` | 19 / 2 | 11 / 2 | 7 | 4 / 1 | 65 |

- **抬脚提高了新路线的完成率。** 相比基础对照，新增 7 场通过、失去 1 场，两个种子各净增 5 场和 1 场。20 场均触壁。只对通过的场次统计，整场累计触壁时长的中位数从 0 变成 60 ms。成功样本随模型变化。
- **落点修正的收益有限。** 相比单独抬脚，赢回 2 场无碰通过，额外丢失 4 场通过，没有新增通过。两个种子各丢 2 场，4 场中有 3 场来自宽 257 / 297 mm 的双沟。逐次排除一条路线的所有种子和链路配置后，净损失仍为 1 至 4 场。相比基础对照，净增 2 场来自 S1 增 3 场、S2 减 1 场。无碰通过共少 4 场，全部损失来自 S2。
- **非沟任务保持。** 两个候选组各有 42 场平地和楼梯，逐场轨迹与伺服报告均和同种子的基础对照一致。平地 10/10，楼梯 25/32。12 场附加压力非沟轨迹也与所配对的基线相同，共 3,676 个策略帧没有激活修正。基础策略本身的楼梯失败仍在。
- **局部承重。** 按两脚先后在远岸内侧 3 cm 处各连续承重至少 20 N、持续 40 ms 判断，碰撞前达到第一处平台的次数为 8、3、7，第二处为 6、0、2，分母均为 20。此前曾碰撞的场次无法再获得后续达成记录。[越线与承重明细](../review/g1-step/entries/entries.csv)

[验收程序](../tools/report_step.py)沿用上一轮的保守判断。在平地及楼梯不改变轨迹的前提下，分别要求回归和新双沟通过数不减少、跌倒不增加、回归无碰通过不减少、新双沟无碰通过至少多 1 场。`lift` 对照 `base`，`step` 同时对照 `base` 和 `lift`。两组均未达标。这是针对仿真实验的判断，20 场仅来自五条不同路线，不能把重复采样当成独立的真实设备试验。

## 预测器学到了什么

[轨迹恢复](../tools/step_data.py)使用上轮 208 场原生 MuJoCo 轨迹，每个策略决策都按实际延迟和动作历史重建。53,423 次 ONNX 动作复核最大误差为零，52,282 帧有完整当前和未来时窗。按旧路线分开后，训练有 138 场的 34,233 个有效帧，旧验证有 70 场的 15,233 个有效帧。新的八条路线没有参与训练或校准。平地只变化指令和噪声条件，不算新地形。

[模型](../step_policy.py)输入保持 997 维，输出仍为原顺序的 29 个动作。左右腿共享一个镜像网络，使用十帧历史中的四帧、当前前进指令和中央扫描剖面，每只脚 178 维。训练标签为当前及 100 ms 后的踝关节前向位置、足底高度代理和向上支撑力是否至少 20 N。两个时刻的位置均相对当前骨盆的世界 X 坐标，因此这里只验证了对正前方直沟的迁移。楼梯不监督绝对足底高度。绝对位置、真实沟宽、足底力及未来状态均未接入策略输入。

[训练](../tools/train_step.py)以两组随机种子各跑 36 轮 AdamW，只训练相位和位置预测网络，原策略权重冻结。位置用平滑 L1 损失，承重用二元交叉熵。归一化只看训练数据。窗口从决策前的物理状态开始，包含之后 50 个 2 ms 物理步。有效窗口排除停止、跌落、明显失稳等区间。另保留所有有完整标签的窗口，观察这种筛选的影响。

| 新双沟，四个候选模型自己的轨迹 | 窗口数 | +100 ms 承重准确率 | 保持当前真实承重 | +100 ms 踝位置平均绝对误差 |
|---|---:|---:|---:|---:|
| 完整窗口 | 11,836 | 95.51% | 63.17% | 7.50 mm |
| 有效窗口 | 11,562 | 95.82% | 62.96% | 5.73 mm |

有效窗口中，真实承重状态发生变化时，未来承重判断准确率为 93.67%。沿用当前真实脚位时，前向位置误差为 75.24 mm。脚位误差在实际启用落点修正的 646 个有效足次升至 14.04 mm，其中 12 个足次在修正时实际已承重。连续帧有关联。筛选后的高准确率不能作为跌倒恢复能力的证据。[训练记录](../review/g1-step/fit.json) · [决策级复核](../review/g1-step/replay.json)

## 失效定位

**地形测量。** 在 7×9 扫描中央五行中，至少三点低于 −0.38 m 才将一列视作凹陷。只接受连续一至三列且能观察到远岸支撑的情况。沿前向每 175 mm 一个测点，边界取相邻采样点的中点。对预计低位前摆、当前承重概率较小的脚适度屈膝。落点组还根据预测脚位，向近岸内 70 mm 或远岸内 60 mm 调整目标。髋、膝、踝俯仰附加量之和为零。没有加入地形编号或新的传感器。

[校准](../review/g1-step/calibration.json)只在八条旧回归双沟、固定延迟、两个种子上试验。先比较三级抬脚增益，再固定抬脚比较三级前后修正增益，共 96 场。按无碰通过数、总通过数、较少跌倒、较短的成功场触壁总时长、较小增益依次排序。抬脚选 0.125 rad，落点选 0.065 rad。后者只凭 1 场无碰通过胜出，总通过为 3/16，低于 0.018 rad 的 6/16。该排序对单场结果敏感，后续应先约束可接受的总退化幅度。

**目标偏差。** 对新双沟 `step` 全部 672 个落点修正足次，估计沟沿的平均绝对误差为 48.17 mm，81 个目标坐标未落在选定岸内。仅统计修正新开始或方向反转的 176 个足次，仍有 26 个越界。这里统计的是请求的几何坐标，不能直接推算实际踩空次数。

[离线诊断](../tools/step_targets.py)在相同帧保留既定选岸，使用前进指令对齐最近至多五帧可见沟沿并取平均。误差降至 27.26 mm，越界目标降至 31 个，起始或反转足次中越界降到 4 个。此分析使用已经跑完的闭环轨迹，未改变 ONNX、后续状态或接触。下一阶段应在控制侧加入带时间戳、失效重置和缺测处理的时序估计，再换一批未见路线闭环验证。[目标逐次记录](../review/g1-step/targets.csv) · [按种子和路线汇总](../review/g1-step/targets.json)

**动作响应。** 对 20 对新双沟逐拍确认首次修正前的记录一致。抬脚相对原策略，60 ms 后足底高度差中位数为 +3.00 mm，100 ms 后缩至 +0.62 mm。落点组相对只抬脚，100 ms 后沿首次要求方向的踝位移中位数为 +1.47 mm，20 对中 14 对方向相符。后续修正和基础策略的反馈同时作用，不能将此响应直接作为单个电机的传递函数。下一步应比较预计触地时刻与实际响应峰值的偏差。[时序对照](../review/g1-step/response.json) · [逐对明细](../review/g1-step/response.csv)

**部署一致性。** 330 场主评估合计 914,889 个物理步，全量原生重放逐一核对日志、伺服和控制器输出，78 场基线回归还与上一轮相同。64 场候选留出试验的 19,530 个策略帧中，C++ 与 Python ONNX 动作完全一致，PyTorch 最大绝对误差 3.34×10⁻⁶，关节目标最大误差 1.44×10⁻⁶ rad 以内。候选最大附加量约 0.125 rad。整套策略相邻帧目标变化仍可达 1.782 rad，最大值在未启用修正的 S2 楼梯失败轨迹，附加量约束不等于完整目标的变化率约束。[48 场额外压力测试](../review/g1-step/noise.json)均通过重复运行核对。

没有目标机器人或对应驱动器的同步实测。延迟、回差、摩擦、力矩滞后、估计噪声等是可重复的仿真假设。上一阶段的[公开台架数据](SERVO_LAB.md)可用于比较辨识方法，本轮没有把其他设备的数据当作 G1 足部真值。目标设备带宽、负载变化、地面接触以及深度相机的遮挡模式仍缺少实机校准。

## 展示和复现

[16 秒 MP4](../docs/media/comparison.mp4) · [GIF](../docs/media/comparison.gif) · [选片与核验](../docs/media/manifest.json) · [模型归档](../releases/g1-step-v1/G1-Step.zip) · [SHA-256](../releases/g1-step-v1/G1-Step.zip.sha256)

两个片段均为事后选取的 S2 例子。第一段组合扰动时三组均通过，抬脚组触壁 8 ms，其余两组无碰。第二段标称环境下，基础对照和抬脚组触壁后通过，落点组累计触壁 262 ms，在 4.434 s 因倾角终止。每条轨迹两次记录姿态并核对原始评分，提前终止的轨迹定格。视频用于展示具体行为，组间结论以全量配对表为准。

- 在本机打开 [index.html](../review/g1-step/index.html) 可同步查看 30 组三策略结果，选择种子、路线、扰动，拖动时间或定位最早触壁。页面内含抽样轨迹，不需要联网。
- [GitHub Release](https://github.com/121400-cheng/supermimic-g1-wbc/releases/tag/g1-step-v1) 提供约 144 MB 的模型归档，含六个 ONNX、两套 `phase.pt`、校准、评估记录、离线页面和两种媒体。仓库使用 Git LFS 备份同一份 ZIP，原始场景、训练数据和逐拍日志保留在本机。解压后 `python smoke.py --verify` 校验 42 个文件，用 NumPy 和 ONNX Runtime 运行 `python smoke.py` 验证模型，另装 PyTorch 后执行 `python phase_smoke.py` 核对相位网络和关节修正。已在 Windows 临时目录独立解压核对。
- [断点恢复试验](../review/g1-step/resume.json)使用临时副本，从 S1 第 36 轮恢复到第 37 轮。优化器由 1,620 步到 1,665 步。与同种子从头连续训练 37 轮比较，9 个模型张量、6 组优化器状态、洗牌状态和训练历史逐项一致。归档保留 36 轮受测版本。继续训练需保留完整 `data/` 和匹配的旧记录，另建实验目录，可使用 `tools.train_step --resume --epochs 37`。评估导出程序仅接受协议规定的 36 轮。
- Windows 测试 445 项通过、9 项因缺少 CUDA 仿真环境或编译器跳过，WSL 447 项通过、3 项因 PyArrow 或 Numba 不可用跳过。4 项 CTest 通过。当前导出脚本沿用旧版 TorchScript ONNX 导出方式，有弃用警告。离线页在两种宽度检查了全部 30 个条件组合与成绩汇总。

下面的命令在仓库根目录、原 WSL 虚拟环境和同版本本地 C++ 构建中执行。依赖 `runs/g1_stride`、`runs/g1_foothold` 的原始模型与记录，`C` 指向含 `unified_flagship_g1` 的训练检查点目录。冻结运行时为 MuJoCo 4.0.1、ONNX Runtime 1.32.0。视频使用 EGL 和 Windows 字体。使用新的 `R` 目录保留存档，已有评估只复核时单独运行 `tools.eval_step --root runs/g1_step/eval --verify --full --rerun`。

```bash
set -euo pipefail
export PYTHONPATH="$PWD" MUJOCO_GL=egl OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
C=$HOME/supermimic_ws/supermimic/logs/SuperMimic-MaxCoord-G1
F=runs/g1_foothold
R=runs/g1_step_repeat
V="$R/review"
mkdir -p "$V"
python -B -m tools.step_data --output "$R/data" --jobs 3
python -B -m tools.train_step --root "$R" --review "$V"
python -B -m tools.calibrate_step --root "$R" --review "$V" --checkpoint-root "$C"
python -B -m tools.export_step --root "$R" --checkpoint-root "$C"
models=(--model "base_s1=$F/models/control_s1/perceptive.onnx"
        --model "base_s2=$F/models/control_s2/perceptive.onnx")
for s in s1 s2; do
  models+=(--model "lift_$s=$R/models/lift_$s/perceptive.onnx"
           --model "step_$s=$R/models/step_$s/perceptive.onnx")
done
python -B -m tools.eval_step --root "$R/eval" --jobs 3 "${models[@]}"
python -B -m tools.eval_step --root "$R/eval" --verify --full --rerun --jobs 3 > "$R/audit.json"
python -B -m tools.check_step --root "$R" --checkpoint-root "$C" --out "$V/replay.json"
python -B -m tools.step_noise --root "$R" --output-dir "$R/noise" --evidence "$V/noise.json"
python -B -m tools.stride_approach --eval "$R/eval" --output "$V/entries"
for task in step_targets step_response report_step step_view; do
  python -B -m "tools.$task" --root "$R" --review "$V"
done
python -B -m tools.step_demo --root "$R"
python -B -m tools.archive_step --root "$R" --review "$V"
```
