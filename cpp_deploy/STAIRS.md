# G1 上楼首步和速度专项

**五级直梯在 5 cm 至 8 cm 之间出现明显的完成率下降。** 首轮 5 cm 完成 10/12，8 cm 完成 1/12，12 cm 和 15 cm 都没有双脚先后在第一级以上形成稳定支撑。降低目标姿高对部分 8 cm 场景有效，换起步距离和延迟后优势缩小。保留原默认策略。

## 测量方法

[独立脚本](../tools/stairs.py) 使用原 C++ 模拟器和完整精度的 997 维策略，500 Hz 物理、50 Hz 策略、IMU 航向保持。每座直梯有五级等高踏面，宽 2.8 m，顶部平台长 5 m，不含下楼。持续时间按指令走到平台再前进 0.90 m 外加起步 0.5 s 计算，向上取整到 0.1 s。只评估仿真。

以每只脚向上法向力的加权中心来判断支撑。首次承重要求同脚连续 20 拍达到 20 N，支撑中心越过首级边缘至少 1 cm，踝部推算的足底高度不低于该踏面高度减 3.5 cm，骨盆横向偏移小于 0.90 m。时间取连续区间的起点。更高一级的支撑也算越过较低一级。双脚各自达标即可，允许交替落脚。完成还要求双脚先后在平台承重，结束时两脚踝都到达平台，全程未跌倒、未停车、横向未越界。

因此，脚踝越过边缘、足底短暂擦碰、单脚曾踩上一级都不足以证明登顶。支撑中心由同脚所有接触合成，无法精确定位单个脚趾接触点。CSV 里的坑壁检测仅适用于双沟场景，本实验没有用它推断撞台阶。

## 首轮 60 场

首级距起点 1.05 m，踏深 34 cm，指令姿高 0.73 m，无附加延迟。每个速度各跑初始感知策略、继续训练对照组、感知改进组，均使用固定权重，三者分别完成 8/20、8/20、7/20。速度列为每档 3 个模型的完成数。

| 级高 | 脚踝越边 | 至少单脚承重 | 双脚各自承重 | 完成 | 0.45 m/s | 0.65 m/s | 0.85 m/s | 1.05 m/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 cm | 12 | 12 | 12 | 12 | 3 | 3 | 3 | 3 |
| 5 cm | 12 | 12 | 12 | 10 | 3 | 3 | 3 | 1 |
| 8 cm | 7 | 5 | 4 | 1 | 1 | 0 | 0 | 0 |
| 12 cm | 6 | 2 | 0 | 0 | 0 | 0 | 0 | 0 |
| 15 cm | 4 | 1 | 0 | 0 | 0 | 0 | 0 | 0 |

8 cm 的 12 场中，7 场在首级稳定承重前已经失败，另有 4 场曾形成首级承重却未完成。12 和 15 cm 合计 24 场，仅 3 场成功转移到单脚承重。建议把抬脚越边、落脚接重和另一只脚跟进拆开训练，单独检查各阶段的进度。

## 目标姿高对照

后续只用初始感知权重。在原几何上扫描 8、12、15 cm，命令速度 0.35/0.45/0.55/0.65 m/s，姿高 0.64/0.68/0.71/0.73/0.75/0.78 m。72 场只完成 6 场，均在 8 cm。姿高 0.64 和 0.71 m 各完成 2 场，原 0.73 m 完成 1 场。在同一 0.65 m/s 命令下，0.73 m 未形成首级承重，0.71 m 登顶并走到 5.12 m。

第一组留出改用踏深 31 cm，首级距离 0.85/0.95/1.15/1.25 m，速度 0.45/0.55/0.65 m/s。每格 12 场，延迟均分给本体采样与动作传输。

| 级高、延迟 | 0.73 m 完成 | 0.71 m 完成 | 0.64 m 完成 | 0.64 m 双脚各自首级承重 |
| --- | ---: | ---: | ---: | ---: |
| 8 cm，0 ms | 1 | 1 | 6 | 8 |
| 8 cm，16 ms | 0 | 0 | 0 | 4 |
| 12 cm，0 ms | 0 | 0 | 0 | 6 |
| 12 cm，16 ms | 0 | 0 | 0 | 0 |

[扫描前端实验](../tools/stair_front.py) 另存独立的 ONNX。在 7×9 扫描中，用中间三行第 3 列的最高值作参考，从第 4 至第 9 列逐列取三行最低值。参考高于 −0.15 m 且前方至少一列高出参考超过 4 cm 时，将姿高上限临时设为 0.64 m。全程只读取当前帧。五组构造输入下，派生图和 Python 改命令后运行原图的动作最大绝对差为 0。原权重不变，派生图只作仿真实验。

第二组确认场景改为踏深 35 cm，首级距离 0.90/1.10/1.30 m，速度 0.40/0.50/0.60 m/s，延迟 0/8 ms。每格 18 场。

| 级高 | 固定 0.73 m | 固定 0.64 m | 按扫描降低姿高 |
| --- | ---: | ---: | ---: |
| 5 cm | 14 | 15 | 12 |
| 8 cm | 3 | 4 | 4 |

扫描前端 8 cm 的 4 次成功都集中在距离 1.10 m 的场景，5 cm 反而少成功 2 次。没有证据支持跨几何通用改进。这五批一共运行 384 次，含重复校准点和不同模型的同场对照，不能当成 384 个独立样本。

## 复现

在已有 mjlab、supermimic、MuJoCo、ONNX Runtime 的 WSL 环境中，从项目根目录执行。使用已编译的 `g1_cpp_sim` 和含 `initial/control/robust` 子目录的模型根目录。每批使用新目录，场景复用前核验 SHA-256。

```bash
export PYTHONPATH="$PWD:$PYTHONPATH" MUJOCO_GL=egl OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
b=/tmp/supermimic_next_1213/final
m=runs/g1_next/learned_final
r=$(mktemp -d runs/stairs-XXXXXXXX)
run=(python -B -m tools.stairs --jobs 3 --build-dir "$b")
"${run[@]}" --models-root "$m" --output-dir "$r/development"
"${run[@]}" --models-root "$m" --output-dir "$r/command_sweep" --actors initial \
  --reuse-scenes "$r/development" --heights-cm 8 12 15 --speeds-cm-s 35 45 55 65 --pelvis-cm 64 68 71 73 75 78
"${run[@]}" --models-root "$m" --output-dir "$r/holdout" --actors initial \
  --heights-cm 8 12 --speeds-cm-s 45 55 65 --pelvis-cm 64 71 73 --lag-ms 0 16 --approaches-cm 85 95 115 125 --treads-cm 31
pair=(--actors initial --heights-cm 5 8 --speeds-cm-s 40 50 60 --lag-ms 0 8 --approaches-cm 90 110 130 --treads-cm 35)
"${run[@]}" --models-root "$m" --output-dir "$r/confirmation" "${pair[@]}" --pelvis-cm 64 73
python -B -m tools.stair_front --source "$m/initial/perceptive.onnx" --destination "$r/front/initial/perceptive.onnx"
"${run[@]}" --models-root "$r/front" --output-dir "$r/front_confirmation" "${pair[@]}" --reuse-scenes "$r/confirmation"
python -B -m pytest -q -p no:cacheprovider tests/test_stairs.py
```

本地原始文件位于 `runs/stairs_1213/` 的同名子目录。每份 `summary.json` 保存逐场命令、支撑时间、原始 CSV 和场景哈希。第一批完成后脚本增加了复用已有 MJB 的选项，因此第一批脚本哈希与后续批次不同。编译场景时 MuJoCo 提示空前缀可能影响保存，所有 MJB 均由 C++ 实际载入并仿真。
