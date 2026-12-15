# G1 Foresight 训练与复现

[实验设计和结论](../cpp_deploy/FORESIGHT.md) · [离线页面](../review/g1-foresight/index.html) · [冻结与筛选结果](../review/g1-foresight/summary.json)

## 快速使用

- 完整解压 `runs/g1_foresight/G1-Foresight-Review.zip`，打开 `index.html`。含 8 组条件、10 种配对、4 种逐场筛选、预警直方图、抬脚几何、时延、停机、三路动图与 14 个附件。也可从仓库根目录用项目 Python 运行 `python3 -B -m tools.foresight_review` 重新打包，保留历史阶段的源文件。
- 完整解压 `runs/g1_foresight/G1-Foresight-SIL.zip` 到 Linux 或 WSL 的 Linux 文件系统，切换到解压目录后运行 `python3 run_sil.py`。追加 `--output ~/foresight-results` 可保存日志，目标目录应尚未创建。依赖 x86-64、Python 3.11+、C++20 g++、CMake 3.20+、Ninja、MuJoCo 4.0.1 和 ONNX Runtime 1.32.0。依赖就绪后不需要原仓库、GPU、PyTorch 或显示器。
- 复现包选取 206 mm、偏移 −81 mm、速度 0.81 m/s、s1、组合扰动。按既定顺序选择首个修正分支实际激活的条件。Relay、Predict、Lead、Joint 通过，Foresight 在第 2,283 拍即 4.566 s 跌倒。PASS 表示五组评分、指令统计和全部 25 份输出可重复，包含跌倒轨迹。原生可执行文件内嵌绝对 RUNPATH，独立编译目录改变时程序哈希有差异。控制库和 25 项输出与主试验一致。
- GitHub Desktop 提交应包含两份 FORESIGHT.md、README、`.gitattributes`、本轮 tools 与 tests、[完整展示目录](../review/g1-foresight/) 及其前置阶段。GitHub README 可直接展示 GIF。交互页面下载后直接打开。`runs/` 保持本地忽略，两个 ZIP 与完整采集数据不随常规提交上传。

## 完整复跑所需输入

沿用 [Cadence 环境](CADENCE.md)。需原始 `runs/g1_cadence/eval` 的 matrix、summary、场景 MJB 和历史诊断，`runs/g1_relay/eval/relay_s1/meta.txt`、Relay 和 Lead 两种子的模型文件、历史时延表、Pivot 时钟记录及各阶段源码。展示包和单场包不能替代全部训练输入。所有命令从仓库根目录执行。保持原环境与源码字节，改变模型、数值库、构建路径或输入后应在独立工作副本重新建档。

### 1. 导出可部署输入并训练

```bash
set -e
export MUJOCO_GL=egl OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
PYTHON=python3 bash tools/foresight_rt/capture.sh
python3 -B -m tools.foresight_capture
python3 -B -m tools.foresight_fit --out /tmp/foresight-fit.json
python3 -B -m tools.foresight_short --out /tmp/foresight-short.json
python3 -B -m tools.foresight_drive --out /tmp/foresight-drive.json
python3 -B -m tools.foresight_ack --out /tmp/foresight-ack.json
```

[采集器](foresight_capture.py)在构建目录内增加记录，核对 246 场的 1,230 项历史文件哈希，并生成 `runs/g1_foresight/capture/index.json` 和每拍 116 列的小端 float32 文件。训练需要项目环境中的 PyTorch 与 NumPy。本轮 Torch 为 2.15.0+cu132。历史预警训练按 131 与 937 两个种子执行。C++ 模型在 [forecast_weights.hpp](foresight_rt/forecast_weights.hpp) 和 [residual_weights.hpp](foresight_rt/residual_weights.hpp)。独立复核优先将新报告写入临时文件，以免改变主矩阵已经绑定的报告。Windows 经 WSL 原生校验可在 fit、drive 和 ack 命令上加 `--wsl`。

### 2. 原生闭环

```bash
PYTHON=python3 bash tools/foresight_rt/build.sh
python3 -B -m tools.eval_foresight --jobs 8
python3 -B -m tools.eval_foresight --jobs 8 --verify
python3 -B -m tools.report_foresight
python3 -B -m tools.foresight_trace
python3 -B -m tools.foresight_toe
```

首次运行先冻结输入，每个控制方案与种子组合保存 41 场，普通模式可跳过已核对的完整组合。已有完整结果时直接执行 `--verify`。核验逐个重新生成 CSV、诊断、姿态、伺服与执行器文件并比对哈希。随后才由评分器根据包序号、发送年龄及逐脚接触重算结果。[trace](foresight_trace.py)核对 246 对轨迹的首次分歧。[toe](foresight_toe.py)从保存的场景和姿态重建足部碰撞几何。

### 3. 补充对照与时钟试验

```bash
python3 -B -m tools.foresight_link
python3 -B -m tools.foresight_rise
python3 -B -m tools.foresight_watch --out /tmp/foresight-watch.json
```

link 和 rise 分别在独立临时源码目录构建 90 场时延预算试验和 60 场起始时刻试验，各再运行一次。前者核对 30 场原始输出，后者读取 toe.json 保持基准时刻一致。两者共享已观察的主矩阵路线，结果不能合并为新留出集。[独立时钟试验](foresight_watch/README.md)另含 24 对停机后物理滚动，宿主唤醒时间会随负载变化。

### 4. 回放和验证

```bash
python3 -B -m tools.foresight_demo --output /tmp/foresight-replay
python3 -B -m tools.foresight_review
python3 -B -m tools.archive_foresight
FORESIGHT_MOTION_REPLAY=1 python3 -B -m pytest -q -p no:cacheprovider tests --tb=short -rs
ctest --test-dir /tmp/g1_rebound_sil --output-on-failure
```

渲染使用 EGL、Pillow、imageio-ffmpeg 和中文字体，WSL 默认从 `/mnt/c/Windows/Fonts` 读取。展示脚本不覆盖已有动图，示例输出到新目录。页面打包继续使用已归档的 comparison.gif 与 demo.json。CTest 指向既有的部署测试构建。WSL 完整测试使用 `PERCEPTIVE_SMOKE_CHECKPOINT` 指向已有的 unified_flagship_g1 目录。

本轮 Windows 763 项通过、28 项依平台或依赖跳过。WSL 包含独立停机重放共 784 项通过、3 项因缺少 PyArrow 或 Numba 加速跳过。CTest 4/4 通过。离线包在 324、390、768、1280 px 下各验证 320 种配对及筛选组合、键盘操作、动图和附件。

## SHA-256

在 `runs/g1_foresight/` 下使用 `sha256sum -c G1-Foresight-Review.zip.sha256` 和 `sha256sum -c G1-Foresight-SIL.zip.sha256` 校验。

| 文件 | SHA-256 |
|---|---|
| eval/matrix.json | `02202174141e49cc82c7c51eb02a6f128d4feab7423b3674d0b8e2e8af6a1721` |
| eval/summary.json | `5041355eeb04ff154d3ede9d1c56b2fc582f2383e779891120d191c975e76a46` |
| G1-Foresight-Review.zip | `219eac2bd1257e7ca04cf4eff222306d5af5be0e135ad5f4b91050ff5a3b028d` |
| G1-Foresight-SIL.zip | `be8502a764e5b285700813f8774a6ffe8d767e7c2de64c71aa19212cd214d481` |
