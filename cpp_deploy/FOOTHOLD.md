# 双沟落脚与扫描对齐

**修正地形后的落脚奖励组通过了 23/48 场双沟，其中只有 4 场全程无碰。** 同地形对照分别为 9/48 和 0/48。第一版对照的无碰通过为 6/48，楼梯也更好。保留默认控制策略，修正后的场地与接触检查可独立复用。

[逐场评分](../review/g1-foothold/scores.csv) · [分组和配对统计](../review/g1-foothold/summary.json) · [扫描和支撑核验](../review/g1-foothold/parity.json) · [场景与判据](../tools/FOOTHOLD.md) · [前一阶段](ADAPTATION.md)

## 扫描和接触核验

1. **让有效深沟和缺测可区分。** 旧双沟训练场没有沟底，向下射线落在开口时无返回，因果扫描沿用历史或初值。固定 16 个水平姿态的 1,008 条射线中，跨首沟的 112 条旧版全部缺测。两种新配置均保留了 112 条深沟观测，仍允许后续人为加噪、延迟和缺测。
2. **消除边界和邻道的观测误差。** 先用 C++ 部署仿真记录初始参照策略的完整姿态和洁净扫描，再将相同姿态放到 GPU 训练场，以 50 Hz 对齐 63 条射线。首沟宽 18 和 26 cm 两条轨迹共 489 帧、30,807 条射线。第一版有 19 条偏差超过 1 mm，其中 7 条在首岸边界缺测，另外的偏差与偏离跑道后扫到邻道有关。第二版改成 4.8 m 列间距、3 m 宽沟面、连续沟底和匹配的进出口，并对首岸加 2 μm 浮点边界补偿。在同两条轨迹中无缺测，最大绝对差 1.18×10⁻⁷ m 以内。结果仅适用于以上姿态的洁净扫描。
3. **跟踪两次动作间的接触。** 每 20 ms 取 10 个积分前的 2 ms 样本，每脚最多 32 个触点。用原生 MuJoCo 在同一训练模型的 1,629 个固定姿态上，将接触传感器和 `mj_contactForce` 独立计算结果比较。修正版有 249 个单脚触壁样本，触壁判定一致，向上法向力误差不超过 5.69×10⁻¹⁴ N。另在 GPU 逐拍核对时序和局部重置。此检查验证数据读取与分类，未测量真实足底力。

八组训练共记录 40,765 个有触壁的控制周期，其中 10,949 个在最后一个物理步已无触壁，占 26.9%。没有记录到触点槽位截断。该比例只表示单采末帧会漏掉多少触壁周期，不能推出策略看到或漏看了多少障碍物。

## 试验设计与归因

[上一轮的触壁时序](FOOTHOLD_PHASE.md)显示，在执行器扰动组的 24 次首触壁前 2 ms，20 次踝部较低，15 次仍有上托。这提示需要同时看抬脚和支撑转换。先比较第一版地形上的两组奖励设置，再根据扫描回放结果补做修正地形的两组训练。后一轮复用了已查看的路线，属于探索性补充。

- **相同训练预算。** 从上一轮 `robust_s1` 和 `robust_s2` 分别初始化 actor 和 critic。两个种子为 10301、14929。每个组合各训练两个模型，每个 64 轮 × 128 环境 × 24 步，PPO 每轮优化两遍。八个模型共 1,572,864 个策略样本。每个模型每步的 128 个环境实际分配为平地 14，4、6、8 cm 直梯分别 13、23、28，双沟 50。新训练保留 2 ms 时序、随机伺服和非沟地形的原策略保持损失。终止和重置随策略而变，相同种子不保证训练轨迹相同。
- **训练地形。** 两版都用 18 或 26 cm 首沟，第二沟再宽 4 cm，中间平台 1.40 m，沟底 −1 m。起点沿前进方向随机偏移 ±24 cm。双沟指令 0.69–0.93 m/s，其他地形 0.44–0.76 m/s。指令本身含地形线索。修正版同时改变间距、边界和沟底几何，不能把差异全部归于单个修正。
- **奖励。** `control` 仍有原来的跨沟、支撑和楼梯奖励，记录新增指标。`contact` 再奖励落脚，每脚在指定平台内侧 3 cm 以上、向上法向力至少 20 N、该脚无触壁，连续 40 ms 后一次性加 10 分。双脚各自达成再加 16 分。另惩罚踝部越过开口时足底高度估计低于 6.5 cm、区间有触壁及触壁持续时间。双脚可先后达成，前面发生过擦碰也能获得支撑奖励。训练按接触法向分类，闭环评分检查实际沟壁和沟底。策略仍是 997 维观测和 29 维动作，额外触点、地形标签与绝对位置仅用于训练监督或统计。
- **同场复核。** 10 个策略含 2 个起点，各跑 13 条路线 × 3 种链路。链路分别为无附加扰动、感知和执行各延迟 8 ms，以及相同延迟叠加回差、摩擦、力矩滞后。每种训练设置合计 78 场，含双沟 48 场、楼梯 24 场、平地 6 场。8 条双沟中 3 条来自上一轮，5 条为新增，有些参数落在训练范围内。`clean_pass` 要求完整通过，且两脚全程未检测到接触沟壁或沟底。`clean` 只表示链路条件。分组表的 `gained` 表示指标从假变真，对跌倒、触壁等指标意味着新增不良事件。

## 结果

| 训练配置 | 全部通过 /78 | 双沟通过 /48 | 无碰通过 /48 | 其中旧路线无碰 /18 | 新路线无碰 /30 | 楼梯通过 /24 | 其中 8 cm /12 | 全场跌倒 /78 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 上轮起点 `base` | 38 | 17 | 1 | 0 | 1 | 15 | 3 | 37 |
| 第一版 `control` | 44 | 18 | 6 | 4 | 2 | 20 | 9 | 31 |
| 第一版 `contact` | 41 | 16 | 5 | 0 | 5 | 19 | 7 | 34 |
| 修正版 `isolated_control` | 33 | 9 | 0 | 0 | 0 | 18 | 7 | 37 |
| 修正版 `isolated_contact` | 43 | 23 | 4 | 1 | 3 | 14 | 3 | 31 |

所有组的平地均为 6/6。按 77、80、83 cm/s 实际指令重算各场的速度与终点门槛，240 场双沟的通过及无碰通过判定均未改变。

**在同一版地形里比较奖励。** 第一版增加奖励后，8 场由失败转为通过，10 场从通过转为失败。两个种子净变化各为 +4、−6。修正版上，19 场转为通过，5 场退步，净变化各为 +11、+3。修正版无碰通过增加 4 场，两种子各增加 2 场。相同对照下，楼梯通过少了 4 场，全部来自 8 cm 直梯。

**单独换地形也会改变结果。** 开启奖励时，修正地形后双沟多通过 7 场。关闭额外奖励时，修正地形后少通过 9 场。两版地形上奖励的净作用相差 16 场，按种子拆开为 +7 和 +9。逐次删除一整条路线的两个种子和三种链路后，这一差值为 +11 至 +17 场。这只是对路线选择的敏感性检查，两个种子和重复路线不足以估计真机通过概率。

**仍需解决的失败。** 修正版加奖励的 23 次通过中有 19 次发生过触壁。该组 48 场中有 44 场触壁，回看首次接触前 80 ms，27 次支撑稀少、8 次间歇承重、9 次持续承重较多。下一次训练应将摆脚落点与承重转换分开检查，记录触壁前最后一次卸载和首次连续支撑，并把无碰通过及 8 cm 楼梯表现同时纳入选模。另留独立路线和新的种子验收。

[第一版首触壁事件](../review/g1-foothold/phase/events.csv) · [修正版首触壁事件](../review/g1-foothold/geometry_phase/events.csv) · [第一版速度复算](../review/g1-foothold-speed.json) · [修正版速度复算](../review/g1-foothold/geometry_speed.json)

## 展示与归档

16 秒 MP4（本机 `runs/g1_foothold/demo/comparison.mp4`） · GIF（本机 `runs/g1_foothold/demo/comparison.gif`） · 回放清单（本机 `runs/g1_foothold/demo/manifest.json`）

视频并排展示第一版 s1 的起点、对照和新增奖励，取自组合扰动下的两条路线。23 cm 首沟时，新增奖励组全程无碰通过。21.5 cm 首沟时，同一策略在 2.124 s 倾倒，累计触壁 276 ms。终止后画面定格。初次评估未保存姿态，每段另行回放两次，两次姿态哈希一致，并核对初次评估的轨迹、伺服日志和评分。两段展示供看动作，不用于估算通过率。

八模型包（本机 `runs/g1_foothold/G1-Foothold-2x2.zip`） · SHA-256（本机 `runs/g1_foothold/G1-Foothold-2x2.zip.sha256`）。`runs/` 下的大文件保存在本机。模型包含独立的 ONNX、元数据、训练断点、时序、伺服、接触统计和评估摘要。`isolated_` 前缀对应 `runs/g1_foothold/isolated` 中同名去掉前缀的训练和评估记录。两个原策略起点、原生仿真器、原始轨迹、场景和视频单独保留。

解压后可用 `python smoke.py --verify` 核对文件。安装 NumPy 和 ONNX Runtime 后，`python smoke.py` 可执行离线样例动作。八个模型均使用 997 维观测、输出 29 个有限动作值，五类样例中 PyTorch 与 ONNX Runtime 最大绝对差不超过 1.35×10⁻⁶。另取 `isolated_contact_s1` 的同一断点从第 64 轮恢复训练到第 65 轮，两个优化器步数从 512 增至 520，新增 3,072 个策略样本，未参与对照。续训需要原训练工程、起点和冻结底座，回合、历史与伺服扰动流会重新初始化。

复核覆盖 [234 场主试验](../review/g1-foothold/audit.json)和 [156 场补充试验](../review/g1-foothold/isolated_audit.json)，共 1,017,373 个物理步。原生 C++ 重新生成的 390 份 CSV 和 390 份伺服报告与首次结果逐字节一致，两起点的 36 场旧工况与上轮匹配。`G1-Foothold.zip` 是补齐地形对照前的六模型中间包，`isolated_phase` 和 `isolated_speed.json` 仅含修正版的前两个模型，完整结果使用 `geometry_phase` 和 `geometry_speed.json`。

完整回归在 Windows 上 352 项通过、9 项跳过，在 WSL 上 354 项通过、3 项跳过，另有 4 项 CTest 通过。两套环境互补，Windows 缺少 GPU 仿真环境和对应编译器，WSL 缺少部分数据分析依赖。

## 从原工程复现

在项目根目录和原 WSL 环境下执行。`C` 指向含 `unified_flagship_g1` 的检查点根目录，`R` 使用新目录。需保留 `runs/g1_adaptation` 中两个训练起点、ONNX、评估和原软件环境。冻结构建可从本机归档（本机 `runs/g1_adaptation/simulator.tar.gz`）恢复，依赖匹配的 MuJoCo 和 ONNX Runtime 动态库。训练需要 GPU，评估使用 CPU，视频另需字体及编码器。首次评估和复核分开运行。

```bash
set -euo pipefail
export PYTHONPATH="$PWD" MUJOCO_GL=egl OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
A=runs/g1_adaptation
R=runs/g1_foothold_repeat
B=/tmp/g1_servo_sil
mkdir -p "$R/review"
python -B -m tools.check_foothold --build-dir "$B" --output "$R/review/parity.json"
bash tools/train_foothold.sh "$C" "$A" "$R"
bash tools/train_foothold.sh "$C" "$A" "$R/isolated" isolated
bash tools/train_foothold.sh "$C" "$A" "$R/isolated" isolated-control
python -B -m tools.export_foothold --checkpoint-root "$C" --root "$R" --source "$A"
python -B -m tools.export_foothold --checkpoint-root "$C" --root "$R/isolated" --source "$A" --isolated
for group in study isolated; do
  models=()
  if [[ "$group" == study ]]; then
    D="$R"
    proof=audit
    for s in s1 s2; do models+=(--model "base_$s=$A/models/robust_$s/perceptive.onnx"); done
  else
    D="$R/isolated"
    proof=isolated_audit
  fi
  for tag in control_s1 contact_s1 control_s2 contact_s2; do
    models+=(--model "$tag=$D/models/$tag/perceptive.onnx")
  done
  python -B -m tools.eval_foothold --build-dir "$B" --output-dir "$D/eval" --jobs 3 "${models[@]}"
  python -B -m tools.eval_foothold --build-dir "$B" --output-dir "$D/eval" --jobs 3 \
    --verify --rerun > "$R/review/$proof.json"
  python -B -m tools.foothold_phase --eval "$D/eval" --output "$D/phase"
  python -B -m tools.foothold_speed_check --root "$D/eval" --output "$D/speed.json"
done
python -B -m tools.report_foothold --root "$R" --out "$R/review"
python -B -m tools.archive_foothold --root "$R" --source "$A" --include-isolated
python -B -m tools.foothold_demo --root "$R" --build-dir "$B"
```

冻结矩阵绑定原评估脚本、运行库、构建、场景和上一轮摘要。替换这些组件后应为对照重新建立基准。GPU 训练按配方复现，不承诺逐字节一致。已核验的 C++ 回放使用同一构建、场景及 ONNX。全程离线，未连接目标 G1 或开展真机部署。
