# G1 跨沟分支和足步训练

**本轮保留了基础对照在平地和楼梯上的完整轨迹。跨沟能力未达到替换策略的条件。** 实验全程采用离线软件在环，将仿真观测送入原生 C++ 控制器和 ONNX Runtime。未连接机器人，未更改默认控制策略。

[逐场成绩](../review/g1-stride/scores.csv) · [同场比较](../review/g1-stride/summary.json) · [验收结论](../review/g1-stride/decision.json) · [工况和评分规则](../tools/STRIDE.md) · [前一轮](FOOTHOLD.md)

## 结果和工程判断

每个配置两个种子，双沟的两列数字分别表示通过场数与其中全程无碰的场数。无碰要求两脚均未检测到触壁或触底。

| 配置 | 旧双沟 48 场 | 新双沟 16 场 | 楼梯通过 /32 | 平地通过 /10 | 全部通过 /106 |
|---|---:|---:|---:|---:|---:|
| 基础对照 `default` | 18 / 6 | 5 / 1 | 26 | 10 | 59 |
| 跨沟专项 `specialist` | 23 / 4 | 4 / 2 | 20 | 10 | 57 |
| 冻结组合 `route` | 18 / 5 | 3 / 0 | 26 | 10 | 57 |
| 只记录新增奖励 `monitor` | 19 / 1 | 3 / 0 | 26 | 10 | 58 |
| 启用新增奖励 `plan` | 13 / 0 | 5 / 1 | 26 | 10 | 54 |

旧双沟的通过场次中，按任一脚触壁每个物理步计 2 ms，双脚同时触壁仅计一次。单场累计触壁时长的中位数在基础对照为 29 ms，等预算组为 114 ms，新增奖励组为 186 ms。不同组通过的路线不完全相同，应同时参考无碰通过数。

- **平地、楼梯保持。** `route` 和 `plan` 分别有 42 场非沟试验，两套模型的 CSV 和伺服报告逐场与同种子基础对照一致。每组 10 场平地全过，32 场楼梯过 26 场。之前的跨沟专项策略仅过 20 场楼梯。新架构保留了参照策略本来就有的失败。
- **跨沟训练未达标。** 相对冻结组合，`plan` 在 16 场新双沟赢回 3 场、失去 1 场，两个种子各净增 1 场。与基础对照比同为 5/16，只有 1 场无碰。旧双沟的 48 场中，冻结组合原本有 5 场无碰通过，新增训练后全部丢失。相对冻结组合少过 5 场，净损失都来自第二个种子。逐次去掉一条回归路线的全部配置，净变化仍为 −6 至 −2 场。
- **等预算对照。** 开启新增奖励后，训练中的无触壁平台达标次数从 117 增至 178，目标区间内的支撑脚准备次数从 136 增至 192。这些是会因提前终止和重置而改变的事件数。旧双沟中，`plan` 比 `monitor` 新增 5 次通过、丢失 11 次通过，两个种子各净减 3 次。新双沟净增 2 场，来自第二个种子。奖励对训练中的局部事件有响应，完整任务表现没有稳定提升。
- **决策口径。** 本轮用[可执行检查](../tools/stride_review.py)分开判断能力保持和跨沟提升。保持检查要求非沟日志一致、留出观测与训练动作一致、压力试验非沟无误切换。跨沟判断要求相对基础对照和等预算组，回归和留出通过数均不降低、跌倒数不增加，回归无碰通过不减少且留出无碰通过至少多 1 场。这是本轮分析采用的保守工程判断，只决定是否支持进一步仿真。只有两个种子，重复使用同一条路线的多组配置并非独立实机样本。

## 为什么把奖励提前到沟沿

[历史 96 场](../review/g1-stride/approach/summary.json)来自上一阶段的 `control` 和 `isolated_contact`。89 场在首次碰撞或结束前能找到有效摆足越线。以同一次跨越中两脚均在远岸内侧 3 cm 获得至少 20 N、连续 40 ms 支撑为达成条件，允许双脚先后达成。

| 第一沟越线时刻 | 样本数 | 摆足高度代理中位数 | 对侧踝距近岸中位数 |
|---|---:|---:|---:|
| 达成 | 24 | 59.4 mm | 70.9 mm |
| 未达成 | 65 | 45.3 mm | 141.5 mm |

在[同一工况内两种结果都出现的 15 组比较](../review/g1-stride/approach/paired.csv)中，达成组越线时摆足高度中位数均更高。对侧踝更靠近岸线只在其中 10 组出现。相关性只用于提出奖励假设。新一轮[逐足明细](../review/g1-stride/entries/entries.csv)显示，回归双沟第一道实现无碰双脚承重的次数从冻结组合的 14/48 降到 9/48，第二道从 6/48 降至 0/48。后一道统计要求此前未碰撞，不能将差额直接归因于第二道落脚。

## 接口和训练

- [共享底座与分支选择](../loco4d_policy.py)先校验底座和归一化参数逐张量相同。输入仍为 997 维，输出为 29 个动作。策略只使用当前收到的 7×9 高度扫描做选择。中央五行中，至少一列有三个点低于 −0.38 m，同时至少另一列有三个点高于 −0.18 m，才启用跨沟分支。选择发生在潜变量和动作残差进入共享解码流程之前，不使用路线 ID、绝对坐标或足底力。未启用该选项的旧模型沿用原路径。
- **缺测约定。** 缺测需通过扫描掩码处理。连续三格错误填成 −0.60 m 可以模拟深沟，单凭高度数组无法区分。已加[缺测反例和梯度测试](../tests/test_stride_training.py)。门控没有时间滞回，超出所测范围的坑洼、下楼和视野遮挡仍有误选风险。
- [足步监督](../stride_training.py)在旧接触奖励上叠加。按 20 ms 端点估计首个向前越过每道沟沿、前进超过 2 cm 且末次物理步上托不足 20 N 的脚。插值估计越线高度，在 2.5–8 cm 间线性给 0–8 分。对侧脚承重至少 20 N 时按踝距近岸 7 cm 的偏差最多加 6 分。每道沟首次越线最多奖一次。首次双脚各自稳定承重再加 24 分。只要本回合检测过触壁，后续新增奖励均失效。`clean_landings` 统计训练中的平台达标次数。完整闭环的 `clean_pass` 还要求全程无沟底或壁面接触并完成路线。离线分析使用 2 ms 记录，训练的越线高度为近似值。
- **训练设置。** `default` 是上一轮第一版 `control`，`specialist` 是修正地形的 `contact`。`route` 直接组合两者。`plan` 和 `monitor` 从同一组合和相同专项价值网络出发，分别使用 21031 和 26497 两个种子，训练感知适配器、探索方差和价值网络，冻结回退分支和底座。每组每个种子 64 轮 × 128 环境 × 24 步、两遍 PPO，共 786,432 个新增策略样本。两组均记录 `plan_reward`，只有 `plan` 把它计入回报。重置时间随轨迹分化，同种子不保证逐帧相同。训练沿用上一轮随机执行器、时延、扫描噪声、局部遮挡和双沟场地。两种训练起点均来自上一轮，`default` 仅是比较用的名称。

## 验证覆盖和剩余问题

1. [424 场主评估](../review/g1-stride/audit.json)与[106 场追加对照](../review/g1-stride/ablation_audit.json)共用冻结矩阵。每模型含 39 场旧工况、7 条新路线各两种配置。新路线事先固定，补做等预算对照时已看到主试验结果。复核逐场对照原始 CSV、伺服报告和 C++ 标准输出，其中四个旧模型共 156 场与上一阶段旧工况的文件哈希相同。使用实际指令速度评分。双沟同时报告普通通过和全程未触壁、未触底的无碰通过。
2. [动作逐帧回放](../review/g1-stride/switches.json)使用 `route` 和 `plan` 的 56 场留出轨迹。重建历史时保留 C++ 上一帧实际输出。14,361 个策略帧中，训练与 C++ 最大动作绝对差 3.34×10⁻⁶ 以内，独立分支预测与组合输出一致。平地和楼梯 6,830 帧无误切换。51 次切换中，固定同一帧的历史与扫描，仅替换分支的最大单关节目标差中位数为 0.0513 rad，最大值 0.0787 rad。实际切换前后相邻两帧的目标差最大 1.362 rad，三次最大值均出现在跌倒前 108 ms 内。两个量都按输出和动作缩放系数折算，未测实际电机行程。需要另查跌倒前的动作变化和限幅。
3. [额外 56 场感知压力试验](../review/g1-stride/noise.json)在七条新路线的组合扰动上叠加 IMU、关节状态和扫描噪声、每格 2% 缺测和每帧 15% 概率的 3×3 遮挡。有掩码时，缺测最多沿用 40 ms 历史，再归零。两种切换策略的 12 场非沟 CSV 与同样退化的基础对照逐一一致，3,010 个非沟策略帧无误触发。新增训练组的双沟通过数在附加退化前后都是 2/8，但一场由成功变为失败，另一场由失败变为成功。压力样本来自同一批场景，单独报告。
4. 未做目标机器关节、足底材料、视场标定和异步主机时延验证。当前建议保留基础参照和诊断工具。下一轮先用同工况检查首沟摆足下落时机和对脚卸载，联合记录压边承重、触壁和离地速度，单独测试新增各项奖励，并在未用于调参的路线复核。

## 展示和复现

16 秒 MP4（本机 `runs/g1_stride/demo/comparison.mp4`） · 动图（本机 `runs/g1_stride/demo/comparison.gif`） · 姿态核验清单（本机 `runs/g1_stride/demo/manifest.json`） · 模型包（本机 `runs/g1_stride/G1-Stride.zip`） · 校验值（本机 `runs/g1_stride/G1-Stride.zip.sha256`）

两章都来自 S1 留出场景的组合扰动。首章 22.4 cm 首沟只有步幅训练组通过，触壁 30 ms。次章 19.8 cm 首沟只有冻结组合通过，步幅训练组在 4.326 s 跌倒。两次成功都伴随触壁。每段姿态重跑两次并核对原评估的 CSV 和伺服报告，终止后画面定格。`runs/` 下的媒体、原始日志和模型留在本机。

归档包含六个全精度 ONNX、四个 PPO 断点、训练统计和两份原生复核。解压后 `python smoke.py --verify` 可校验内容，安装 NumPy 和 ONNX Runtime 后直接运行 `python smoke.py` 可检查六个模型。`monitor_s1/s2` 对应 `ablation` 子目录中的 `plan_s1/s2`。用 `plan_s1` 同一断点另存试跑到第 65 轮，优化器从 512 走到 520 步，76 个冻结张量均未改变，见[续训记录](../review/g1-stride/resume.json)。环境、采样历史和伺服随机流在恢复时重新初始化。

回归检查在 Windows 通过 392 项、跳过 9 项，在 WSL 通过 394 项、跳过 3 项。另有 4 项 CTest 通过。Windows 缺少相应 CUDA 仿真环境及编译器，WSL 缺少部分数据分析依赖，两套环境交叉覆盖。

在原 WSL 环境、项目根目录运行。`C` 指向含 `unified_flagship_g1` 的检查点目录，保留 `runs/g1_foothold` 和 `runs/g1_adaptation` 原始记录、`/tmp/g1_servo_sil` 冻结构建和对应动态库。选择新的输出目录。GPU 训练不保证逐字节重现，复核针对同一批模型。

```bash
set -euo pipefail
export PYTHONPATH="$PWD" MUJOCO_GL=egl OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
F=runs/g1_foothold
R=runs/g1_stride_repeat
V="$R/review"
mkdir -p "$V"
bash tools/train_stride.sh "$C" "$F" "$R"
bash tools/train_stride.sh "$C" "$F" "$R/ablation" monitor
python -B -m tools.export_stride --root "$R" --checkpoint-root "$C"
python -B -m tools.export_stride --root "$R/ablation" --checkpoint-root "$C" --monitor-only

models=()
for s in s1 s2; do
  models+=(--model "default_$s=$F/models/control_$s/perceptive.onnx"
           --model "specialist_$s=$F/isolated/models/contact_$s/perceptive.onnx"
           --model "route_$s=$R/models/route_$s/perceptive.onnx"
           --model "plan_$s=$R/models/plan_$s/perceptive.onnx")
done
python -B -m tools.eval_stride --root "$R/eval" --jobs 3 "${models[@]}"
python -B -m tools.eval_stride --root "$R/eval" --verify --rerun --full --jobs 3 > "$V/audit.json"
python -B -m tools.eval_stride --root "$R/ablation/eval" --jobs 3 \
  --model plan_s1="$R/ablation/models/plan_s1/perceptive.onnx" \
  --model plan_s2="$R/ablation/models/plan_s2/perceptive.onnx"
python -B -m tools.eval_stride --root "$R/ablation/eval" --verify --rerun --jobs 3 > "$V/ablation_audit.json"
python -B -m tools.stride_approach --eval "$R/eval" --output "$V/entries"
python -B -m tools.check_stride --root "$R" --checkpoint-root "$C" --out "$V/switches.json"
python -B -m tools.stride_noise --root "$R/eval" --output-dir "$R/noise" --evidence "$V/noise.json"
python -B -m tools.report_stride --root "$R" --out "$V" --monitor-audit "$V/ablation_audit.json"
python -B -m tools.stride_review --folder "$V"
python -B -m tools.archive_stride --root "$R" --audit "$V/audit.json" --monitor-audit "$V/ablation_audit.json"
```

已有轻量记录的本机运行 `python -B -m tools.stride_review` 可重建结论。加 `--require-gain` 时，如未通过全部对照则返回退出码 2。复现本轮原始成片用 `python -B -m tools.stride_demo --output runs/g1_stride/demo_repeat`，需要原评估、字体和编码器。成片固定了工况和预期结果，重训后需重新核对选片。
