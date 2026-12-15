# G1 Cadence 复现指南

[工程分析](../cpp_deploy/CADENCE.md) · [离线页面](../review/g1-cadence/index.html) · [评分表](../review/g1-cadence/scores.csv) · [冻结协议](../review/g1-cadence/summary.json)

## 直接查看或独立运行

两个 ZIP 及同名 `.zip.sha256` 文件默认生成在 `runs/g1_cadence/`。可在该目录下用 `sha256sum -c G1-Cadence-Review.zip.sha256` 和 `sha256sum -c G1-Cadence-SIL.zip.sha256` 校验。

| 文件 | 使用方式 | 本次验证 |
|---|---|---|
| G1-Cadence-Review.zip | 完整解压，直接打开 index.html，无需服务和网络 | 7 个分组、10 种配对、4 种逐场过滤。324、390、768、1280 px 四个屏宽各检查 280 种组合 |
| G1-Cadence-SIL.zip | 完整解压到 Linux 文件系统，在该目录运行 `python3 run_sil.py` | 242 mm、偏移 +36 mm、0.81 m/s、s1、组合扰动加动态执行器，4 种策略的 20 份输出及评分复现 |

单场包适用于 Linux 或 WSL x86-64。需 Python 3.11+、支持 C++20 的 g++、CMake 3.20+、Ninja、MuJoCo 4.0.1 和 ONNX Runtime 1.32.0。依赖就绪后不需要原仓库、PyTorch、网络、GPU 或显示器。可用 `python3 run_sil.py --output ~/cadence-242-results` 指定尚未创建的结果目录。该包只覆盖一个工况。Pivot、Filtered 通过，Stagger、Cadence 跌倒。程序输出 PASS 说明同时重现了成功和失败轨迹。

独立目录中重编译的 ELF 可执行文件与原始构建摘要不同。原构建的 RUNPATH 包含绝对目录 `/tmp/g1_cadence_sil/base`，更换目录即可引入差异。独立包按物理 CSV、控制诊断、位姿、伺服记录、执行器记录的 SHA-256 和评分快照判定。跨平台或更换数值库仍可能使仿真轨迹产生差异。

## 从仓库重新生成展示包

从仓库根目录运行。使用项目 Python 环境，保留 [Pivot](../review/g1-pivot/) 原始时钟记录、[历史执行器辨识](../review/g1-servo-identifiability.json)、本轮附件和关联脚本。无需本地 492 场原始轨迹即可重建页面。

```bash
python3 -B -m tools.cadence_review
```

打包会核对训练和原生来源、比较动图哈希、按 CSV 重算筛选条件，核对 90 对时序和 107 个事件的摘要。离线包解压后不依赖仓库。页面链接的 CSV 和 JSON 保留原始精度。动图为两段理想链路的相反案例，1108 × 468，156 帧，10 fps，共 15.6 s。

使用 GitHub Desktop 时保留 `.gitattributes`、README、两份 CADENCE.md、`tools/` 中本轮脚本、模板、原生目录及其前置阶段、`tests/` 和 `review/g1-cadence/` 下全部 10 个文件。页面按相对路径加载动图。GitHub 仓库可直接预览 README 的 GIF，交互页面需下载本地打开或通过静态站点托管。`runs/` 被忽略，两个 ZIP 和原始轨迹不会随普通提交上传。

## 复跑完整研究

遵循 [Pivot 环境与历史数据说明](PIVOT.md)。需要保留 `runs/g1_pivot/eval/` 的原始 summary、matrix、历史场景 MJB，以及五个同步方案的物理 CSV 和诊断记录。另需 `runs/g1_relay/eval/relay_s1/meta.txt`、Relay 和 Lead 两个种子的 `perceptive.onnx`、[共享 CPU 服务时间表](../review/g1-relay/timing.csv)及仓库中的场景资源。缺少这些历史输入时，可直接使用上面的独立单场包。主矩阵与报告以字节摘要关联，保留原目录以便审计。

### 1. 训练、独立激励和接收端试验

```bash
set -e
export MUJOCO_GL=egl OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 -B -m tools.cadence_fit --out /tmp/cadence-fit.json
python3 -B -m tools.cadence_drive --out /tmp/cadence-drive.json
python3 -B -m tools.cadence_watch --out /tmp/cadence-watch.json
PYTHON=python3 bash tools/cadence_rt/build.sh /tmp/g1_cadence_sil
```

- [二级识别](cadence_fit.py)会重新训练并检查已导出的参数。Windows 上验证原生输出时可给 fit 和 drive 命令加 `--wsl`。本轮复核沿用已归档的 `review/g1-cadence/fit.json`，其字节摘要已冻结。
- [执行器激励](cadence_drive.py)同时验证标称模式、负载模型、重置、关节间隔离与非法输入。[接收端](cadence_watch.py)的虚拟回放可重复，实际线程唤醒时间取决于调度，单独写出以免覆盖旧观测。
- 构建在生成目录内复制并改写指定的仿真入口，保持 [原部署入口](../cpp_deploy/src/main_cpp_sim.cpp) 和历史实验不变。控制器库哈希需与上一阶段一致。

### 2. 配对仿真与复核

```bash
python3 -B -m tools.eval_cadence --jobs 8
python3 -B -m tools.eval_cadence --jobs 8 --verify
python3 -B -m tools.report_cadence
python3 -B -m tools.cadence_trace
python3 -B -m tools.cadence_budget
```

首次启动时先封存场景、模型、源码、协议、阈值和时延表。每个方案与种子组合保存 41 场。普通模式可从已写入摘要的组合继续，已有完整结果时可以直接使用 `--verify`。核验模式在临时目录重跑并比较输出，还要匹配 30 条历史对照。成功才生成 `runs/g1_cadence/audit.json`。计分器随后重建各组状态、动作包来源、修正重叠与执行器统计。trace 和 budget 只读分析既有轨迹，不修改策略、阈值或筛选结果。

### 3. 渲染、归档与测试

```bash
python3 -B -m tools.cadence_demo --output /tmp/cadence-replay
python3 -B -m tools.cadence_review
python3 -B -m tools.archive_cadence
python3 -B -m pytest -q -p no:cacheprovider tests -rs
```

渲染需要 EGL、Pillow、imageio-ffmpeg 和中文字体。WSL 默认读取 `/mnt/c/Windows/Fonts`，可通过 `--fonts` 指定目录。渲染脚本拒绝覆盖已有动图，因此示例使用新的输出目录。已有归档时页面打包会继续使用原始动图与 demo.json。全新研究可在独立副本中直接使用默认输出目录生成二者。

本次验证使用 Windows 和 WSL 的项目环境。Windows 的 Python 测试通过 722 项、跳过 22 项。WSL 配置既有模型检查点后通过 737 项、跳过 3 项，跳过原因是 PyArrow 缺失和 Numba 加速不可用。已有 C++ 构建目录中的 CTest 通过 4/4，新增原生测试由 pytest 单独编译执行。

## 本次产物摘要

| 记录 | SHA-256 |
|---|---|
| 原始矩阵 | `832c86e1567619a1417287cd27e7738f4b3d763e727c5eb0ca9981dfdcf3f991` |
| 原始 492 场汇总 | `b12347fa71602cd48f1493e72b68be6ad9089b1be2ed394a7e084876297f5aee` |
| 展示包 | `d3dc11da8409ae8414e2e2d701283045d58fb518d98553cdb4ad3ea7709c59f4` |
| 独立单场包 | `1869bd406d12f82deb0df28fbc4804f530499e51d8f98da779e97afb907378e6` |
