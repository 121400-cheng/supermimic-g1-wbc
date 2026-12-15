# Accord · 操作与复现

[工程结论](../cpp_deploy/ACCORD.md) · [交互复盘](../review/g1-accord/index.html) · [控制器对照](../review/g1-accord/scores.csv) · [试验清单](../review/g1-accord/summary.json)

## 读数与文件位置

- 直接打开 `review/g1-accord/index.html`。选择路线、策略与控制器，可查看首次动作 200 ms 内的膝目标、安装前馈、持包和双脚承重。默认上方读数为全体新路线。变更候选、参照与筛选，核查新增跌倒、丢失通过和轨迹差异。
- 本地 `runs/g1_accord/G1-Accord-Review.zip` 是离线复盘包。解压后打开其中的 `index.html`。报告内含 SHA-256 清单、可读 CSV 与三路 GIF。GitHub Desktop 可直接看到 `review/g1-accord/` 内的展示文件。
- 本地 `runs/g1_accord/G1-Accord-Traces.zip` 含 560 场各 5 个输出以及 `matrix.json`、`summary.json`，共 2,802 项。它是原始遥测存档，不含 ONNX、MJB 或独立可执行程序。两个 ZIP 均带同名 `.sha256`。本地 `runs/` 默认被 Git 忽略。
- 主试验工作区位于 WSL 的 `/tmp/g1_accord`。Windows 端另存 `runs/g1_accord/eval/{matrix,summary}.json`、`scenes.json`、`audit.json`。临时目录可能被清理，请保留本地归档。完整复跑依赖 [Pact 原始数据](PACT.md) 及其历史模型和场景。

## 从本地归档复算

在 Windows 或 Linux 的项目环境中，运行以下命令会逐项核对两个 ZIP、审计、560 场评分和复盘页面。无需解压，不启动仿真。需要仓库中的源码、展示文件与本地摘要。

```bash
python -B -m tools.archive_accord --verify
```

需要重新分析原始记录时，在项目 Linux / WSL 环境的仓库根执行。先核对归档，再解压到新的空目录。本次原始工作区仍存在时直接复用，不要覆盖。

```bash
(cd runs/g1_accord && sha256sum -c G1-Accord-Traces.zip.sha256 G1-Accord-Review.zip.sha256)
# 仅在 /tmp/g1_accord/eval 不存在时恢复
if [ ! -e /tmp/g1_accord/eval ]; then
  python -B -m zipfile -e runs/g1_accord/G1-Accord-Traces.zip /tmp/g1_accord/eval
  python -B -c 'from tools import eval_accord as e; e.prepare()'
fi
```

恢复原始记录后，即可运行分项分析。几何分析需要重建的 MJB。全新复跑时另用空的 WSL 工作区，并在原始输入上按以下顺序构建。主程序启动时会对照先前冻结的矩阵，拒绝将不同版本混入同一结果。

## 全新试验

使用本机已有项目虚拟环境。实际验证环境为 Linux x86-64，Python 3.13、NumPy 2.4.2、MuJoCo 4.0.1、ONNX Runtime 1.32.0、CMake、Ninja 和 C++20。历史 ONNX 和策略保持冻结，新增训练限于收发器参数与风险估计。

```bash
export PYTHON=python PYTHONDONTWRITEBYTECODE=1 MUJOCO_GL=egl
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B -m tools.accord_drive
python -B -m tools.accord_risk
bash tools/accord_rt/build.sh
python -B -m tools.eval_accord --jobs 10
python -B -m tools.eval_accord --jobs 10 --verify
python -B -m tools.accord_contact
python -B -m tools.accord_geometry
python -B -m tools.accord_transition
python -B -m tools.accord_risk_external
python -B -m tools.accord_loss
python -B -m tools.accord_switch
python -B -m tools.accord_timing
python -B -m tools.accord_hold
python -B -m tools.archive_accord
```

[控制器构建](accord_rt/overlay.py)只处理独立构建目录的生成文件。时序使用实装日志的包序号匹配发送行，发出的第 0 行对应序号 1。目标和前馈按拍开始记录，姿态对应积分后的下一行。实际记录用于评分，控制器内部用近似收发时钟进行前瞻计算。时间开销测试单独构建测量版，单核计时随机器负载改变。

[动画](accord_demo.py)从姿态轨迹重新渲染。已有 GIF 和清单可复用，如需重做请指定新目录，核验后再把成对的 `comparison.gif` 与 `demo.json` 放回展示目录。示例使用 Windows 字体挂载目录与 EGL。

```bash
LP_NUM_THREADS=2 python -B -m tools.accord_demo --output /tmp/accord-new-demo
# 首次打包时把审计与矩阵保留到项目 runs 目录
mkdir -p runs/g1_accord/eval
cp -n /tmp/g1_accord/eval/{matrix,summary}.json runs/g1_accord/eval/
cp -n /tmp/g1_accord/{audit,scenes}.json runs/g1_accord/
python -B -m tools.accord_review
ACCORD_HOLD_REPLAY=1 python -B -m pytest -p no:cacheprovider -q -rs tests/test_*accord*.py
```

[复盘构建脚本](accord_review.py)核对四个历史控制器、主试验与风险外验的样本身份，重算通过、失稳、接收误差、几何、切换、台架、计时与接管摘要，拒绝混用改变过的源码和日志。单独的文件或网页变动会改变校验值。离线测试可直接执行 `python -B -m pytest -q tests/test_accord.py`。

分项复验另见 [驱动](ACCORD_DRIVE.md)、[风险](ACCORD_RISK.md)、[接管](accord_hold/README.md)。历史场景中的执行器参数、摩擦和通信均为模拟值。未来接入目标机器人数据时，需要同步记录发送序号、决策时刻、到达与安装时刻、关节目标与实测位置、力矩或电流、IMU 和足底多点载荷，分离总线等待、驱动响应与接触转移的误差。
