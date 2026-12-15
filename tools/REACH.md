# G1 Reach 复现与打包

[工程结论](../cpp_deploy/REACH.md) · [复盘入口](../review/g1-reach/index.html) · [长窗训练](REACH_EARLY.md) · [响应台架](REACH_DRIVE.md) · [接管和计时](reach_hold/README.md)

## 离线复盘

直接打开 `review/g1-reach/index.html`，保留同目录的动图、CSV 和 JSON。主试验可切换全部 9 个分组视图、12 个对照和 4 种筛选。几何页提供 44 个首警物理事件，曲线只连接实际存在的相邻截面。动图从同种链路事后选择一得一失，三路顺序是 Tide、Track、Reach。第一幕 275 mm、s2，第二幕 215 mm、s1。完整成绩以逐场评分为准。

`runs/g1_reach/G1-Reach-Review.zip` 供展示，`runs/g1_reach/G1-Reach-SIL.zip` 供独立复现一场。两个 ZIP 旁各有 SHA-256 校验文件。用 GitHub Desktop 提交时，仓库保留源码、测试、README 和 `review/g1-reach/`。本地 `runs/` 继续使用仓库原有忽略规则。若分享独立包，可单独附加到 Release。

## 单场独立复现

在 Linux 或 WSL 的 Linux 文件系统中解压。依赖为 x86-64、Python 3.11 或以上、CMake 3.20 或以上、Ninja、支持 C++20 的 g++、MuJoCo 4.0.1 和 ONNX Runtime 1.32.0。依赖就绪后无需原仓库、显示或联网。从压缩包目录执行，输出使用尚未创建的路径。

```bash
sha256sum -c G1-Reach-Review.zip.sha256 G1-Reach-SIL.zip.sha256
unzip G1-Reach-SIL.zip -d ~/g1-reach-sil
cd ~/g1-reach-sil
python3 run_sil.py --output ~/reach-results
```

首个满足 17 项收发覆盖条件的样例为首沟 215 mm、偏移 +91 mm、0.81 m/s、s1。选取条件与成绩无关。Relay、Tide、Pose、Early 通过，Track 横向偏移超限，Place、Reach 跌倒。包内两次分别编译正常版本和收发插桩版本，七组共 35 份记录每轮都与原试验逐字节一致。另核验 638,493 个逐轴前馈采样和 637,681 个有效接收关节位置采样。模拟器可执行文件与主试验构建的摘要不同，控制器共享库一致。编译器、浮点环境或 CPU 变化可能影响复现。

主试验的偏置时长与首次收包按非零诊断和实际包序号统计。极小的指令增量可能在 float32 目标上舍入为零。单场独立包还比较了叠加前后的实际关节向量，Tide、Pose、Track 的偏置诊断时长分别为 478、244、472 ms，实改时长为 474、242、470 ms。Reach 的摆腿、支撑腿、腰部实际位置变化分别持续 516、258、258 ms。

## 从原仓库运行完整实验

需要 [Tide 与其上游依赖](TIDE.md)，包括本地未提交的历史轨迹、Tide 追加 Pose 记录、Foresight 和 Cadence 观测、Relay 与 Lead 策略、推理延迟表和盲行模型。先在仓库根目录激活项目 Linux 环境。单场压缩包只提供该样例的依赖。

```bash
export PYTHON=python MUJOCO_GL=egl PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
python -B -m tools.reach_early
bash tools/reach_rt/build.sh
python -B -m tools.eval_reach --jobs 10
python -B -m tools.eval_reach --jobs 10 --verify
python -B -m tools.reach_edge
python -B -m tools.report_reach
```

主矩阵锁定输入和场景。已有运行可以续跑，独立核验在临时目录重新生成 560 场，核对各臂的轨迹、诊断、姿态、伺服与驱动摘要。24 个历史基准核对物理、姿态、伺服与驱动，诊断列因新增预警而改变。评分前核验独立重跑凭据。修改模型后应在单独的试验目录生成新矩阵，已有摘要约束用于防止混合不同输入。

```bash
bash tools/reach_priority/build.sh
python -B -m tools.reach_priority
python -B -m tools.reach_drive
python -B -m tools.reach_hold --out /tmp/reach-hold.json
python -B -m tools.reach_bench --out /tmp/reach-bench.json
python -B -m tools.reach_demo --output /tmp/reach-demo
python -B -m tools.reach_review
python -B -m tools.archive_reach
```

- 追加实验独立编译 `/tmp/g1_reach_priority/runner`。在该构建内拦截 Reach 的前送选择，用 `reserve` 结果键标记。内部原生模式沿用 `reach`。否决时采用的备选轨迹编号加 100，保留控制前的共同物理历史。四条路线的配置与源码在初次运行时写入 `runs/g1_reach/priority/matrix.json`，两轮共用相同参数。每场五份原生摘要见 `priority.json`。临时重跑原始轨迹在校验后释放。
- 独立台架重测会更新 `drive.json` 中的机器负载和时间统计。接管、计时和动图命令使用临时路径便于比较。重新发布时在独立的结果目录生成整套同源文件。动图脚本默认读取 WSL 下的 Windows 字体目录，可用 `--fonts` 指定。
- 离线复盘包生成器按 `scores.csv`、`events.json`、`edge.json`、`priority.json`、`hold.json` 和 `drive.json` 重算汇总、检查来源并验证 GIF 与计时样本。时间统计与压缩库版本会影响 ZIP 的哈希。

## 回归检查

```bash
python -B -m pytest -q -p no:cacheprovider tests/test_*reach*.py tests/test_*tide*.py
REACH_HOLD_REPLAY=1 TIDE_HOLD_REPLAY=1 python -B -m pytest -q -p no:cacheprovider \
  tests/test_reach_hold.py::test_full_replay tests/test_tide_hold.py::test_all_physical_branches
ctest --test-dir /tmp/g1_rebound_sil --output-on-failure
```

最后一条使用已构建的部署库原生测试目录。两个完整物理回放需要本地模型。Reach 只读台架和 Tide 临时可调台架通过同名 GNU 唯一符号暴露 `tide::gains`。先载入只读共享库再在同一进程调用历史拟合函数可能导致写只读内存。测试使用独立的 spawn 进程加载新台架。手工重跑也按上述模块命令分开运行，保留历史来源及其哈希。
