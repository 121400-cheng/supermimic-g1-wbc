# Confluence 复现实验与核验

[研究报告](../cpp_deploy/CONFLUENCE.md) · [离线矩阵](../review/g1-confluence/index.html) · [阶段评分](../review/g1-confluence/scores.csv) · [Bridge 依赖](BRIDGE.md)

## 从仓库复查

在根目录运行。前两条命令仅需 Python 标准库。Linux 回归建议使用 Python 3.13、NumPy、pytest、PyTorch、ONNX 与 C++20 编译器，可选 Node.js 用来核对离线页面的交互。无需为资料复查重新训练。

```bash
python -B -m tools.confluence_review --verify
python -B -m tools.confluence_view --verify
python -B -m tools.confluence_predict --verify
python -B -m tools.confluence_contact --verify
python -B -m tools.confluence_contact_stream --verify
python -B -m tools.confluence_contact_native --verify
python -B -m tools.confluence_drive --verify
python -B -m tools.confluence_drive_shadow --verify
python -B -m tools.confluence_hold --verify
python -B -m pytest -q tests/test_confluence*.py
```

[汇总器](confluence_review.py) 从各分组轨迹摘要重建 CSV 和统计。检查每一次派发与采纳的时钟、评分分解、输入覆盖和跨构建一致性。成对比较使用路线、链路、策略种子和仿真种子。某组内的不同控制方案共享起始状态。大跳变是髋、膝、踝安装前馈单拍变动超过 0.95 N·m 的关节拍数。RMSE 是首次连续收包 160 ms 内相对安装目标的关节角误差，单位 mrad，比较均值时排除任一方窗口不足的样本。

| 记录 | 场数 | 核查目的 |
|---|---:|---|
| [counter](../review/g1-confluence/counter.json) | 392 | Bridge 32 组曾触发的工况和 24 组新种子复测，各 7 个方案。供分析及校准。 |
| [routes](../review/g1-confluence/routes.json) | 336 | 6 个新增几何 × 4 种链路 × 2 个策略种子 × 7 个方案。 |
| [rest](../review/g1-confluence/rest.json) | 291 | 97 个其他满足首次抖动条件的历史工况，各 3 个方案，复用 Bridge 归档中的 Pulse 对照。 |
| [sweep](../review/g1-confluence/sweep.json) | 70 | 5 个已知状态改变的反例 × 2 种接收器 × 7 个首次提前量。 |
| [guard](../review/g1-confluence/guard.json) | 201 | 单独编译的弱支撑条件方案，复跑前三组全部配对。 |

这 1,290 行固定时钟仿真含重复对照。时钟实测、并行一致性复演、接触窗口、执行器台架和接管分支独立计数。保留了判定所需的时钟、首个规划快照的投影、摘要与选定窗口。全长诊断和物理波形需重新生成。交互矩阵内嵌数据，可离线打开。

## 重建仿真

需要 [Bridge 的 Linux 环境与历史资产](BRIDGE.md)，包括本机的 Accord 场景、时序、元数据、Relay 与回退策略。实际使用 WSL Ubuntu、Python 3.13、MuJoCo 4.0.1、ONNX Runtime 1.32.0、NumPy 2.4.2、CMake、Ninja 和 GCC。展示仓库不含完整历史训练目录。以下命令写入评估目录，建议使用独立副本。构建默认使用 `/tmp/g1_confluence`，逐场临时文件使用 `/dev/shm`。参数和编译器变更后需另用新的实验环境，避免混用已锁定的协议。

```bash
set -e
export PYTHON=python PYTHONDONTWRITEBYTECODE=1 MUJOCO_GL=egl
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
bash tools/confluence_rt/build.sh /tmp/g1_confluence/combined
python -B -m tools.eval_confluence smoke
python -B -m tools.eval_confluence counter --jobs 9
python -B -m tools.confluence_predict --fit
python -B -m tools.eval_confluence routes --jobs 6
python -B -m tools.confluence_predict
python -B -m tools.eval_confluence rest --jobs 8
bash tools/confluence_scan/build.sh
python -B -m tools.confluence_sweep --jobs 4
bash tools/confluence_guard/build.sh
python -B -m tools.confluence_guarded --jobs 11
bash tools/confluence_parallel/build.sh
python -B -m tools.confluence_wall
python -B -m tools.confluence_race

python -B -m tools.confluence_review
python -B -m tools.confluence_view
python -B -m tools.confluence_review --verify
```

单独运行两组墙钟计时，减少其他进程的影响。这些实验未使用实时内核或锁定调度，重新运行耗时与采纳结果都可能改变。并行测试先以固定时钟核对 12 条轨迹，再进行真实线程计时。模型训练和预测分为两个入口，`--fit` 仅读取历史反例组，核验允许浮点求解器的微小差异。

分项原始仿真与训练命令见 [双支撑融合](CONFLUENCE_CONTACT.md)、[执行器预卸力](CONFLUENCE_DRIVE.md) 和 [接管退出](confluence_hold/README.md)。默认测试会跳过需整套本地模型的接管重建，已保存的 148 个分支仍会核对。所有控制器变体均在临时构建中生成，未写入生产控制路径。
