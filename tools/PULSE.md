# G1 Pulse · 复现与证据校验

[研究报告](../cpp_deploy/PULSE.md) · [离线复盘](../review/g1-pulse/index.html) · [计分表](../review/g1-pulse/scores.csv) · [执行器](PULSE_DRIVE.md) · [接触](PULSE_CONTACT.md) · [接管](pulse_hold/README.md)

## 快速核验

从仓库根目录运行。页面可直接双击打开，全部曲线内嵌，明细文件链接需要保留同级文件。默认 Git 忽略 `runs/`。使用 GitHub Desktop 时保留仓库中的 `review/g1-pulse/`、测试、工具、工程说明、README 和换行配置。运行以下首条命令即可用仓库文件重建本地 ZIP，第二条命令只读校验已有包。

```bash
python -B -m tools.pulse_review
python -B -m tools.pulse_review --verify
```

只用 Python 标准库即可重算配对、检查前一阶段的 80 组物理记录摘要、确认九宫格中心 12 个重复实验、验证派发和采纳计数、逐文件比对 ZIP 与页面。包和同名 SHA-256 文件位于 `runs/g1_pulse/G1-Pulse-Review.zip` 及其旁边。ZIP 不包含模型、仿真器和全长遥测。

## 仿真环境

本次使用 WSL Ubuntu、Python 3.13、MuJoCo 4.0.1、ONNX Runtime 1.32.0、NumPy 2.4.2、GCC 13、CMake 和 Ninja。需要已安装项目依赖的 Linux 环境。工程沿用 [Accord 数据准备](ACCORD.md) 和 [Pact 数据准备](PACT.md)。使用原有策略模型、时序表、元数据、旧场景和接管状态。没有目标真机数据。完整实验不要与其他版本混用同一输出目录。

- 主试验从 `/tmp/g1_accord/eval/` 读取校验过的 matrix、summary 和 16 个 MJB。原始场景有缺失时按 Accord 说明准备。历史策略和控制器元数据从 `runs/` 读取。
- 轨迹评估复用原来的物理评分和收包逐拍审计。单场原始记录在 `/dev/shm` 中临时生成，核对后只保存物理文件摘要、评分、规划事件和指定片段。完整复算需重新运行仿真。新路线和敏感性实验另存了几何参数和场景 SHA-256。
- 动态接触训练与接管复演需要历史场景及 Pact、Accord 原始轨迹，具体依赖见分项文档。台架头文件必须与 drive.json 记录的校验值一致。
- 冻结试验与追加地形复核使用不同的构建目录。生成器先校验唯一替换点，不覆盖既有控制器。主阶段模型、矩阵和源代码变更会导致校验失败。请在独立的临时环境复跑，不要删除已有实验以绕过校验。

## 完整运行顺序

```bash
export PYTHON=python PYTHONDONTWRITEBYTECODE=1 MUJOCO_GL=egl
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B -m tools.pulse_drive
python -B -m tools.pulse_contact
python -B -m tools.pulse_hold --out review/g1-pulse/hold.json
bash tools/pulse_rt/build.sh
python -B -m tools.eval_pulse --jobs 8
python -B -m tools.pulse_routes
python -B -m tools.pulse_local
bash tools/pulse_guard/build.sh
python -B -m tools.pulse_live
python -B -m tools.pulse_screen
python -B -m tools.pulse_review
python -B -m tools.pulse_review --verify
PULSE_HOLD_REPLAY=1 python -B -m pytest -q tests/test_pulse*.py
```

实测调度请单独运行，避免与批量仿真争用计算资源。实测时间、采纳拍、物理轨迹均可能受宿主负载影响。复跑会更新同名试验输出。页面中的研究解读对应本次冻结结果，变更控制器和试验矩阵后需要同步复核文字结论。

## 结果口径

| 文件 | 样本与检查内容 |
|---|---|
| [async.json](../review/g1-pulse/async.json) | 七臂各 80 场。每臂 50 场旧主测试、26 场回归、4 场无沟 |
| [routes.json](../review/g1-pulse/routes.json) | 四臂各 50 场新路线。每 2 ms 记录一次首个请求后的采纳、拒绝、左右足载荷、安装侧、目标膝角、积分后膝角与膝前馈 |
| [local.json](../review/g1-pulse/local.json) | 事后九组相邻几何 108 场。中心 12 场是重复复演，外围 96 场单列 |
| [screen.json](../review/g1-pulse/screen.json) | 加入二次复核，在原来 6 ms 与 10 ms 逻辑等待上各跑 80 场 |
| [live.json](../review/g1-pulse/live.json) | 3 配置 × 3 场墙钟试验。周期预算 2 ms，单位为 µs，事件中的 wall_ms 单位为 ms |
| [drive.json](../review/g1-pulse/drive.json) | 420 个台架工况，每个工况八组收发方案 |
| [contact.json](../review/g1-pulse/contact.json) | 跨历史路线的离线支撑状态和冲量误差 |
| [hold.json](../review/g1-pulse/hold.json) | 32 主分支、2 历史对照、12 故障对照 |

`planPost` 统计真实投递，`planRead` 统计读取。拒绝原因依次为授权或时序取消、超时或剩余时间不足、规划器未给出可用路径、当前轨迹或地形拒绝。末拍仍未读的单列 `unresolved`。新复核版 `mismatch` 的 1–4 分别指沟沿、高度、关节或重力方向。逻辑回放的求解计时字段为 0，表示没有采样墙钟时间。实测 `solver_us` 只覆盖工作线程求解，`wall_ms` 从提交到读取，含排队和轮询。

计分表中的 `passed`、`fall` 和 `clean_pass` 是独立列，未通过不能直接解释为跌倒。比较跟踪时，只在两边都有连续首段 80 个收包拍时做差。不同策略的起始收包时刻可以不同。通过判据要求同一场景不丢失通过或无碰通过、不新增跌倒或停机，且可配对的首段误差均值不增加。结果仅供候选筛选，未对实机做放行判断。
