# G1 Anchor 训练、复验与打包

[工程结论](../cpp_deploy/ANCHOR.md) · [离线对照](../review/g1-anchor/index.html) · [骨盆与支撑模型](ANCHOR_BODY.md) · [时延估计](ANCHOR_LAG.md) · [接管](anchor_hold/README.md)

## 直接看结果

打开 `review/g1-anchor/index.html` 即可离线复盘。页面内嵌统计与选择逻辑，动图、CSV 和 JSON 随页面放在同一目录。主矩阵支持九个分组、十六组控制方案对照和四种结果筛选。几何图可选择 40 次同脚触壁，在无法重建足底与竖直面交线时保留缺口。

[动图](../review/g1-anchor/comparison.gif)共 156 帧，15.6 秒，按 Tide、Confirm、Anchor 排列。两幕均为 s1、动态执行器与推理排队。首沟 237 mm 时 Confirm 与 Anchor 都通过，265 mm 时只有 Tide 与 Confirm 通过。示例是事后选出的一得一失，完整分布见[逐场记录](../review/g1-anchor/scores.csv)。上方预警标记取自发送侧，纠偏时条按接收包还原，触壁按实际物理接触计。

本地展示包为 `runs/g1_anchor/G1-Anchor-Review.zip`，独立单场复验包为 `runs/g1_anchor/G1-Anchor-SIL.zip`。GitHub Desktop 可提交仓库内的源码、测试、工程说明、README、换行配置和 `review/g1-anchor/`。按现有忽略规则，`runs/` 下的 ZIP 和原始记录留在本机。若需单独分发，可将 ZIP 与相邻的校验文件一起提供。

## 无需仿真环境即可复算新旧路线

[配对分析脚本](compare_anchor_routes.py)只用 Python 标准库，支持直接读取复盘 ZIP 或目录。以下两条命令应输出相同的结果。

```bash
python -B tools/compare_anchor_routes.py review/g1-anchor
python -B tools/compare_anchor_routes.py runs/g1_anchor/G1-Anchor-Review.zip
```

脚本核对两个阶段的摘要关联、每条路线的三类链路和两组策略是否成对出现，拒绝重复或缺失记录。输出包括通过、跌倒和无碰通过数，以及逐次去掉整条路线后的 Lite 相对 Short 通过净增量。此处是对照表复算，实际物理重放另见下节。

## 独立复验一个场景

Linux x86-64 或 WSL，Python 3.11 及以上、CMake 3.20 及以上、Ninja、支持 C++20 的 g++、MuJoCo 4.0.1 和 ONNX Runtime 1.32.0。依赖就绪后无需原仓库、GPU 或网络。请在 Linux 文件系统中解压并选用新的输出目录。

```bash
cd runs/g1_anchor
sha256sum -c G1-Anchor-Review.zip.sha256 G1-Anchor-SIL.zip.sha256
unzip G1-Anchor-SIL.zip -d ~/g1-anchor-sil
cd ~/g1-anchor-sil
python3 run_sil.py --output ~/anchor-results
```

样例最大化 27 项收发及关节变化覆盖，选取过程不看通过或跌倒。首沟 252 mm、偏移 +122 mm、0.79 m/s、s2、实际时延 12 ± 4 ms，覆盖 27/27 项。九种方案中 Short 跌倒，其余通过。两次独立解压和构建均核对九组各五份记录，另检查 876,496 个逐轴前馈采样和 874,669 个有效接收关节位置采样。重建的模拟器可执行文件摘要与主试验不同，控制器共享库摘要相同。更换编译器、CPU 或浮点环境后需重新核验。

## 在原仓库重建整组实验

从仓库根目录激活 Linux 项目环境，需要 [Reach 及其上游依赖](REACH.md)，含未提交的 Foresight、Cadence 与 Reach 历史观测、策略网络、推理时间序列、控制参数和场景。独立包只带单场所需文件。本轮重新拟合姿态与支撑预测头，保留已有 Relay 行走策略和 Tide 高度预测器。实验 C++ 代码在构建目录对 Reach 生成副本，部署库保持原样。

```bash
export PYTHON=python MUJOCO_GL=egl PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B -m tools.anchor_body
bash tools/anchor_rt/build.sh
python -B -m tools.eval_anchor --jobs 11
python -B -m tools.eval_anchor --jobs 11 --verify
python -B -m tools.anchor_edge
python -B -m tools.report_anchor
python -B -m tools.anchor_split
python -B -m tools.anchor_check
python -B -m tools.anchor_trace
python -B -m tools.anchor_stress
python -B -m tools.anchor_lag
```

默认生成 `/tmp/g1_anchor_sil/runner/g1_anchor_sim`。主试验验证 720 场。消融新增 Gate、Lite 共 120 场。`anchor_check` 在 4 条新路线运行 96 场，运行前锁定路线、源码、对照与判据。`anchor_trace` 随后重放 Short、Lite、Confirm 并追加 Gate 的 24 场，逐拍核对首次分歧。追加分析用于解释结果，不改写复验判据。`anchor_stress` 在原五条路线追加 120 场。各试验内部复跑不计为新样本。主矩阵、压力测试和复验有各自的协议文件。若输入或控制源码已变更，应在独立工作副本开展新实验，保留历史报告供比对。

以下命令使用临时输出，避免新计时或新渲染覆盖已归档资料。单独运行计时并记录 CPU 负载。默认渲染字库在 `/mnt/c/Windows/Fonts`，可以用 `--fonts` 指定字库路径。动图目标目录中不能已有同名输出。

```bash
python -B -m tools.anchor_hold --out /tmp/anchor-hold.json
python -B -m tools.anchor_bench --out /tmp/anchor-bench.json
python -B -m tools.anchor_demo --output /tmp/anchor-demo
python -B -m tools.anchor_review
python -B -m tools.archive_anchor
```

`anchor_review` 从仓库中归档的报告重算分组、配对、复验判据和文件摘要。它会拒绝混用不同版本的代码、评分与动图。要构建另一套展示，先在新的复盘目录备齐对应报告和动图，再传入 `--folder` 和 `--output`。

```bash
ANCHOR_HOLD_REPLAY=1 REACH_HOLD_REPLAY=1 python -B -m pytest -q -p no:cacheprovider \
  tests/test_anchor_{body,demo,hold,lag,study}.py tests/test_archive_anchor.py tests/test_compare_anchor_routes.py tests/test_*reach*.py
```

两项环境变量启用需要历史 Linux 场景的接管全量重放。默认测试只校验归档结果和局部控制逻辑。所有物理、时延与负载结论限于本次仿真，尚无目标设备测量。
