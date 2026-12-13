# G1 五级直梯上楼训练与部署仿真

[交互结果](../review/g1-ascent/index.html) · [逐场分数](../review/g1-ascent/scores.csv) · [模型及配对复核](../review/g1-ascent/evidence.json) · [延迟对照](../review/g1-ascent-timing.json) · [台架拟合](ANCHOR_HISTORY.md)

## 结论

**两组承重奖励策略在第 128 轮各通过 20/32 场楼梯，配对直梯对照分别为 15/32 和 16/32。保留原默认策略。** 两份候选在 8 cm 加 16 ms 的结果分别只有 0/8、3/8。与各自的对照比较，平均最大横偏从 17.8 cm 增到 19.2 cm、从 16.6 cm 增到 23.3 cm。两份候选的双沟均为 3/12，达标且无壁面或坑底接触均为 0/12。平地全组均为 4/4。

| 策略 | 64 轮登顶 | 128 轮登顶 | 128 轮跌倒 | 128 轮 8 cm 无延迟 | 128 轮 8 cm 加 16 ms |
|---|---:|---:|---:|---:|---:|
| 直梯对照 S1 | 11/32 | 15/32 | 16/32 | 2/8 | 0/8 |
| 承重奖励 S1 | 20/32 | 20/32 | 11/32 | 6/8 | 0/8 |
| 直梯对照 S2 | 14/32 | 16/32 | 14/32 | 3/8 | 2/8 |
| 承重奖励 S2 | 15/32 | 20/32 | 10/32 | 4/8 | 3/8 |

相同 32 场下，初始策略登顶 12 场，上轮常规、感知增强两份旧权重均为 13 场。第 128 轮，加入承重奖励相对直梯对照在 S1 新增 7 场通过、失去 2 场，在 S2 新增 10 场、失去 6 场。合并两个种子按运行次数计，登顶 31/64 提高至 40/64，跌倒 30/64 降至 21/64。仍有七场原对照未跌倒、新策略跌倒。两个训练种子不足以支持通用性能结论。

双屏回放（本机 `runs/g1_ascent/replay/ascent.gif`）选自第 64 轮 S1 的差异个案。速度 0.47 m/s，首阶距起点 98 cm，阶高 8 cm，总延迟 16 ms。直梯对照在 3.594 秒跌倒，承重奖励组登顶。这是该组在此难度下唯一通过的一场。两次重放均核对原始控制日志哈希，[渲染代码](../tools/ascent_reel.py)使用实际 500 Hz 关节位姿。

本轮 8 个新模型的导出检查中，PyTorch 和 ONNX Runtime 的动作最大绝对差为 1.08 × 10⁻⁶ 以内。独立解压复核了 54 个文件与八份模型的 29 维输出。WSL 共 174 项 Python 测试与 3 项 C++ 测试通过。测试范围为离线仿真和 CPU 推理，没有启用 DDS 或连接硬件。

## 训练中改了什么

- 训练的物理步长从 5 ms 缩短到 2 ms，每 10 个物理步执行一次策略，物理和策略频率与 C++ 一致。求解器迭代上限设为 24，线搜索为 40。沿用 mjlab 配置的质心、编码器和足部摩擦扰动。C++ 使用单独编译的场景，物理引擎后端、时序和扰动仍有差异。
- [直梯生成与承重奖励](../ascent_training.py)在同一地形实体下生成 5 个区域。128 个环境中平地 13 个，4/6/8 cm 五级直梯分别 21/38/39 个，双沟 17 个。两种踏深为 30/36 cm。首阶起点距离在 0.76 至 1.24 m 间随机化，带小幅横偏和初始偏航。训练时前向速度 0.44 至 0.76 m/s，指定姿高 0.73 m，每回合固定指令。训练期双沟宽度为 18/22 或 22/26 cm。
- 对照和承重奖励组都采用 2% 缺测、每拍 2% 概率触发一块持续 3–7 拍的 3×3 遮挡、1.5 cm 噪声、0/20/40 ms 扫描传输延迟和 0/20 ms 动作整拍延迟。两组保留共同的足底接触惩罚与原跟踪奖励。只在承重奖励组加入前脚越阶、双脚跟进、登顶、摆动脚净空和横向偏移项。该对照评估整组新增项，尚未分离各项贡献。
- 训练中按踝位置越过踏边 1 cm、脚底估计高度不低于当前踏面减 3.5 cm、足部竖向净载荷超过 20 N、同踏面连续两次 50 Hz 采样判定接重。每脚只对新到达的最高级计奖，防止同一台阶反复计分。C++ 复测按 500 Hz 连续 20 次的实际支撑力中心判定，要求双脚先后在上平台承重并走完试验。两种承重计数分开解读。
- 底座固定，保留 997 维输入和 29 维原始动作。奖励使用的踏面参数、绝对位置与接触力不进入策略。命令、射线、姿态历史和关节顺序保持原部署接口。训练未模拟真实网络，C++ 的 IMU 航向保持和毫秒级传输需在复测中单独检查。

## 训练、恢复与验证

两种方案各用 6719、8723 两个随机种子。共同从原感知 actor 与 critic 初始化。每组 128 个环境 × 24 步 × 128 轮，PPO 每轮 2 个 epoch，各 4 个小批次，适配器学习率 0.00006。合计 1,572,864 条训练转移。第 64 轮和第 128 轮均保留并评估。比较同一模型在固定工况下的结果，训练轨迹会随策略、重置顺序和 GPU 数值差异分岔。

[断点实现](../ppo_checkpoint.py)用临时文件完成落盘后原子替换，保存双网络、两个 AdamW 状态与学习率、参数顺序、更新数、训练配置及 Python、NumPy、PyTorch CPU/CUDA 随机状态。恢复前检查兼容性。四组都从第 64 轮断点实际续训，输出到新目录。最终优化器各累计 1,024 次更新。启动时会重新创建仿真环境并重置回合，接续训练不保证与不间断运行逐帧一致。

冻结的 [C++ 验证矩阵](../tools/EVAL_ASCENT.md) 每个模型 48 场。台阶踏深 33 cm，级高 5/8 cm，起点 88/98/112/122 cm，速度 0.47/0.63 m/s，总延迟 0/16 ms，后者在本体状态和执行两端各加 8 ms。每个高度与时延组合有 8 个工况。平地 4 场、双沟 12 场，包含缺测和延迟。评估起点和速度仍在训练分布范围内。

初始与上一轮两份权重测 144 场，初始和本轮八份权重测 432 场，重复的初始 48 场均核对原 CSV 哈希。合计 528 个不同的模型与工况组合。额外 80 场单端延迟另计。不能将同样路线、模型检查点和训练种子当成完全独立的样本。

## 延迟拆分与台架数据

取初始和四份第 64 轮权重，固定 8 cm 台阶，复用原矩阵的 80 场，加测单端延迟 80 场。扫描不叠加传输延迟。每格为五份模型在相同八个工况上的结果。

| 本体采样延迟 | 执行延迟 | 双脚先后首级承重 | 登顶通过 | 跌倒 |
|---:|---:|---:|---:|---:|
| 0 ms | 0 ms | 20/40 | 9/40 | 30/40 |
| 8 ms | 0 ms | 14/40 | 5/40 | 35/40 |
| 0 ms | 8 ms | 18/40 | 5/40 | 35/40 |
| 8 ms | 8 ms | 8/40 | 2/40 | 38/40 |

仅增加本体采样延迟时，首级接重下降更多。两种单端延迟对登顶的净影响相同。后续应分别随机化状态历史的新鲜度和动作生效时刻，并固定原始检查点作对照。首步之后的连续支撑和横向漂移也需要分开验证。

另用本地锁定的 Anchor-Lab 数据按姿态和激励频率双重留出。首秒偏差校正后，右腿六关节位置预测 RMSE 从 0.013151 降至 0.009475。该台架模型在 50 Hz 命令保持压力测试中出现单关节回退，未用于设置训练电机参数。没有自有真机，无法由此验证目标机上的负载、通讯延迟和落脚表现。

## 复现

在已有 mjlab、PyTorch、MuJoCo、ONNX Runtime 和项目依赖的 Linux 或 WSL 环境，从仓库根目录执行。`SM` 指原训练环境根目录。`runs/g1_next/learned_final` 沿用[原实验](NEXT.md)产物。复现实验每次使用新目录，冻结后的场景和评分程序不可混用不同版本。

```bash
source "$SM/.venv/bin/activate"
export PYTHONPATH="$PWD:$PYTHONPATH" MUJOCO_GL=egl OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
c="$SM/logs/SuperMimic-MaxCoord-G1"
a=$(mktemp -d runs/ascent-XXXXXXXX)
build=$(mktemp -d)
bash cpp_deploy/build_sil.sh "$build"
python -B -m tools.eval_ascent --build-dir "$build" --models-root runs/g1_next/learned_final \
  --actors initial control robust --output-dir "$a/baseline" --jobs 3
bash tools/train_ascent.sh "$c" "$a" first
bash tools/train_ascent.sh "$c" "$a" extend
CUDA_VISIBLE_DEVICES="" python -B -m tools.export_ascent --checkpoint-root "$c" --root "$a"
python -B -m tools.eval_ascent --build-dir "$build" --models-root "$a/models" \
  --actors initial control_s1 ascent_s1 control_s2 ascent_s2 control_s1_long ascent_s1_long control_s2_long ascent_s2_long \
  --output-dir "$a/test" --reuse-scenes "$a/baseline" --jobs 4
python -B -m tools.ascent_delay --build-dir "$build" --source "$a/test" --models "$a/models" --output "$a/timing"
python -B -m tools.audit_ascent --root "$a" --out "$a/review"
python -B tools/archive_ascent.py --root "$a"
```

本机实际输出位于 `runs/g1_ascent/`，训练和导出按同一组参数分批运行。大文件不随 Git 提交。便携包 `G1-Ascent.zip` 包含八份 ONNX、四份第 128 轮训练器断点和 actor、训练参数、两段更新日志与评估摘要。解压后运行 `python smoke.py --verify` 校验文件，`python smoke.py` 比较 CPU 输出。要继续训练，还需匹配的训练仓库、原始初始化权重和 GPU 环境。
