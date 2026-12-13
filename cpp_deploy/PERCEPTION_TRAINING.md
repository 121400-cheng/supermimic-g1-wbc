# G1 感知策略的配对短训

本实验比较同一感知权重继续训练 64 轮后的两套训练配方。两组采用相同的 997 维策略输入和 29 维输出。足地接触力仅用于训练奖励和仿真诊断。旧 ONNX、原始检查点和部署推理图均保持原样。

## 训练变化

- 两组从同一份 actor、critic 初始化，重新建立优化器。保留冻结的 4D 基座和 10 帧本体历史，沿用 50 Hz 控制、0/20/40 ms 随机动作延迟。两组共用手动重置、终态奖励和超时自举。
- 对照组沿用 1.5 cm 标准差的测高噪声和 2% 独立丢点。丢点填成 −0.60 m，与真实深坑饱和值相同。
- 改进组的 `--robust-perception` 在策略外保留有效性。每格有效测距为有限值且落在 (0, 3.5) m，按 `0.72 − 距离` 转高度并限制在 [−0.60, 0.50] m。有效深坑仍可输出 −0.60 m。独立丢点率为 5%，每个未被遮挡的环境每拍有 8% 概率开始连续 3–7 拍的 3×3 遮挡。遗漏格只沿用过去 40 ms 内的最近有效值，过期或无历史时填 0，不更新有效时间。整帧另加 0/20/40 ms 延迟，首个包到达前输出全零。各缓存按回合独立清空。无有效性标志时无法从已有的 −0.60 m 反推是否发生过缺测。
- 改进组还用冻结初始策略在同一本体状态下读干净扫描，将退化输入下的动作均方偏差以系数 4 加入策略损失。干净扫描不会进入正在执行的策略。
- 每侧脚踝子树与地形的净接触力按 50 Hz 采样。此配置中站立时传感器的竖向值约为每脚 −170 N。定义向上支撑力为 `max(−Fz, 0)`，超过 20 N 计为承重。双脚分别计算后相加，以下数值从单步奖励扣除。

| 观测 | 惩罚 |
| --- | --- |
| 承重时的脚踝水平速度 | 0.60 × 超过 0.15 m/s 的部分，超出部分封顶 1 m/s |
| 水平净力大于 80 N 加 1.2 倍竖向支撑力 | 每脚每拍 1.0 |
| 未承重脚比对侧承重脚低超过 20 cm | 每脚每拍 1.5 |
| 此前承重、离地至少 3 拍后重新承重，且水平速度超过 0.45 m/s、竖向速度绝对值超过 0.85 m/s 或出现上述侧向冲击之一 | 每脚每次 1.2 |

这些是训练用代理指标。脚踝速度包含转动影响，侧向冲击无法单独区分蹭边和摩擦，低脚也可能来自正常下台阶。50 Hz 采样可漏掉短暂碰撞。精确的坑壁和坑底接触需另查 500 Hz 的 C++ 实录。

## 复现

在已安装本地 mjlab、supermimic、PyTorch 和 CUDA 的 WSL 环境中执行。选择空的输出目录，训练会拒绝写入已有实验文件的目录。

```bash
cd "$(git rev-parse --show-toplevel)"
SM=$HOME/supermimic_ws/supermimic
source "$SM/.venv/bin/activate"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MUJOCO_GL=egl
c=$SM/logs/SuperMimic-MaxCoord-G1
mkdir -p runs
out=$(mktemp -d "$PWD/runs/perception-XXXXXXXX")
common=(--mode train --warmstart-ckpt "$c/unified_flagship_g1"
  --init-perceptive "$c/perceptive_g1" --terrain-columns --seed 5837
  --num-envs 128 --rollout-steps 24 --iters 64 --ppo-epochs 2 --save-every 16 --scan-lr 4e-5)
python -B perceptive_wbc.py "${common[@]}" --output-dir "$out/control"
python -B perceptive_wbc.py "${common[@]}" --robust-perception --output-dir "$out/robust"
pair=(--warmstart-ckpt "$c/unified_flagship_g1" --actor "$c/perceptive_g1/actor_perceptive.pt"
  "$out/control/actor_perceptive.pt" "$out/robust/actor_perceptive.pt")
python -B -m tools.evaluate_perception "${pair[@]}" --seed 7291 --output "$out/development.json"
python -B -m tools.evaluate_perception "${pair[@]}" --seed 8301 --strict-solver --output "$out/holdout.json"
python -B -m pytest -q -p no:cacheprovider tests/test_perception_training.py tests/test_rollout_boundary.py
```

## 评价口径

同一评估种子下按环境编号配对。程序核对出生位置、朝向、初始本体历史、地形编号、命令、延迟和 CUDA 随机状态的联合哈希。两组均取第 64 轮，额外保存的中途 actor 只供诊断。训练中各环境跌倒时机不同，后续重置抽样会分岔，训练轨迹不逐拍配对。

每场从静止出发，指令速度在 0.60–0.90 m/s 之间，目标高度 0.73 m，动作延迟 0/20/40 ms。按初始航向计算前进距离，累计到首次跌倒为止。完整生存并前进至少指令距离的 50% 计为完成。干净扫描不叠加人工噪声或扫描延迟。退化扫描叠加 1.5 cm 标准差噪声、8% 丢点、12% 遮挡触发率与 40 ms 整帧延迟，所有模型共用同一因果前处理。每种地形在四列生成器中独占一列，环境数量按配置权重分配。随机踏石与 C++ 固定双沟是不同任务。

## 配对实测

**第 64 轮的改进组在留出退化场景平均多走 6.2 cm，但少完成 3 场。暂不将它设为默认模型。** 相比相同训练预算的对照组，改进组从失败变为完成 2 场，从完成变为失败 5 场，其余 121 场相同。留出干净场景的完成数持平，配对变化各 5 场。

本机 RTX 5060 完成两组各 128 环境 × 24 步 × 64 轮，每组 196,608 条物理转移。每轮 2 个 PPO epoch，每个 epoch 4 次小批量更新。训练统计位于各目录的 `updates.jsonl`。训练组奖励定义不同，表内使用固定的物理评价口径。每个格子对应 128 个 3 秒试验，表中距离单位为米。

| 地形种子及扫描 | 初始完成数 | 对照完成数 | 改进完成数 | 初始平均前进 | 对照平均前进 | 改进平均前进 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 7291 干净 | 44 | 53 | 49 | 1.722 | 1.623 | 1.676 |
| 7291 退化 | 48 | 50 | 49 | 1.695 | 1.593 | 1.685 |
| 8301 干净 | 54 | 52 | 52 | 1.776 | 1.628 | 1.713 |
| 8301 退化 | 50 | 56 | 53 | 1.722 | 1.631 | 1.693 |

留出退化场景按地形和接触细分如下。侧向冲击和悬空下探是脚次除以有效仿真拍数再乘 1000，连续多个采样点都会计入。不稳着地按每次重获承重计数。

| 指标 | 初始 | 对照 | 改进 |
| --- | ---: | ---: | ---: |
| 平地完成 | 13/13 | 13/13 | 13/13 |
| 上楼完成 | 0/63 | 0/63 | 1/63 |
| 下楼完成 | 25/26 | 26/26 | 26/26 |
| 踏石完成 | 12/26 | 17/26 | 13/26 |
| 侧向冲击 / 千拍 | 58.00 | 55.06 | 55.44 |
| 悬空下探 / 千拍 | 7.35 | 6.46 | 8.54 |
| 不稳着地 / 着地 | 919/1043 | 909/1027 | 919/1049 |
| 承重脚平均水平速度 m/s | 0.237 | 0.216 | 0.238 |

本轮只比较训练配方整体，无法分离遮挡、延迟、接触奖励和教师损失的贡献。三个模型都用修正后的扫描前处理，表中没有单独估计前处理带来的收益。训练和开发场景中 Warp 多次提示求解迭代或线搜索达到上限，留出复核把上限从 10/20 提到 24/40，同时更换了地形种子。两个场景集的差异不能单独归因于求解器。每组只跑一个训练种子，多环境共享地形块，短训结果不足以推断长期收敛或实机可靠性。上楼失败集中且不稳着地标记占比很高，下一步应先抽查脚底接触速度与阈值，再针对上楼首步单独训练、按台阶高度分层复测。

本地大文件保存在 `runs/`，不随 Git 提交。两个目录均有 `actor_perceptive.pt`、`critic_perceptive.pt`、第 16、32、48 轮 actor 和 `training_scan.json`。开发报告还记录了改进组第 16、32、48 轮的探索性回放，未纳入主表。

| 文件 | SHA-256 |
| --- | --- |
| 初始 actor | `2fcd2842d09093e304593315397c92e6e8a663e90c50c46bff103e6201fdf3f7` |
| `perceptive_control_1213/actor_perceptive.pt` | `457ea53679b61ed10833d04eab67040dc22ec35dd2b9caf6ecd34a5bdbc7534f` |
| `perceptive_robust_1213/actor_perceptive.pt` | `c5b175a2746d2b0363b808e5604e22b064352275ae464fba996a6d3cb2e38ab1` |
| `perceptive_dev_1213.json` | `d86c30c1240f30dd4191fdd7996daa32991bdb2129bb1061941f41ea936a7cd1` |
| `perceptive_holdout_1213.json` | `1504e5d6b50a70dc58d4a65aba6cf0af20a6e57ec62ef6c624997846b75dd10c` |
