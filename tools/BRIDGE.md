# G1 Bridge 复现实验

[工程结论](../cpp_deploy/BRIDGE.md) · [离线复盘](../review/g1-bridge/index.html) · [逐场评分](../review/g1-bridge/scores.csv) · [收包台架](BRIDGE_DRIVE.md) · [支撑预测](BRIDGE_CONTACT.md) · [接管交接](bridge_hold/README.md)

## 用仓库中的文件复核

从项目根目录运行。前两条命令只需 Python 标准库。可在没有训练目录的机器上核对已保留的试验，建议用 Python 3.13。页面使用内嵌数据，可双击打开，查阅原始明细链接需保留相邻目录。

```bash
python -B -m tools.bridge_review --verify
python -B -m tools.bridge_view --verify
python -B -m tools.bridge_hold --verify
python -B -m pytest -q tests/test_bridge*.py
```

完整测试使用 Linux、NumPy、pytest、PyTorch、ONNX 相关依赖和 C++20 编译器。历史场景的可选闭环重建需要本地资产。仅校验时不必重跑训练，也无需接入机器人。

- [汇总器](bridge_review.py) 以场景、链路、策略种子配对。核对试验协议、源文件摘要、每种控制器的样本覆盖、未触发时的轨迹一致性、旧版物理记录、规划时钟和接触窗口计数。核验后逐字节比对 [汇总](../review/g1-bridge/summary.json) 与 CSV。
- `fresh`、`repeat`、`old`、`near`、`conditional` 是五组设计。表内 `additional` 是 42 场追加的条件补偿。以 `backtest_` 开头的 174 场补齐其他条件。汇总中的 `tail_history` 复用已有对照，不增加基准样本。另有 `phase` 的 128 场拆分试验与 `jitter` 的 96 场新种子试验。时钟实测、接触轨迹重演、接收器台架和接管故障注入各自计数。
- `window_rmse` 以 mrad 计，取首次连续安装反馈的 160 ms。空值表示窗口不足，比较均值时仅取双方都完整的配对。通过、无碰通过、跌倒和停机分别统计。每个 `above950` 是单关节单拍发生的大跳变。场次和拍数均有相关性。
- `--verify` 检查留存数据的内部一致性，不会从哈希恢复原始遥测。文件内容发生改变时先定位差异。只有在主动产生新数据时，才去掉汇总和页面命令的 `--verify` 重建导出文件。

## 重建仿真

本次运行环境为 WSL Ubuntu、Python 3.13、MuJoCo 4.0.1、ONNX Runtime 1.32.0、NumPy 2.4.2、GCC 13、CMake、Ninja 和 PyTorch。先按 [Pulse](PULSE.md) 准备同一 Linux 虚拟环境及归档。需要 `/tmp/g1_accord/eval/` 下的场景、矩阵与摘要，`runs/` 下的策略、时序、元数据及 Pact、Accord、Relay、Cadence 等历史实验资产。接触训练和增量台架对原始日志的要求见各分项说明。只克隆 GitHub 上的代码和展示材料无法重建全部实验。

以下命令会更新本地实验文件，请在独立实验副本中执行。构建和协议记录放在 `/tmp/g1_bridge/`，逐场日志使用临时目录和 `/dev/shm`。复用不同代码或编译器产生的协议时，程序会报告版本不一致。启动前确认临时空间足够，可调低并发数。控制器覆盖代码只应用于独立临时构建。

```bash
set -e
export PYTHON=python PYTHONDONTWRITEBYTECODE=1 MUJOCO_GL=egl
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

bash tools/bridge_rt/build.sh
python -B -m tools.eval_bridge smoke
for suite in fresh repeat old near
do
    python -B -m tools.eval_bridge "$suite" --jobs 9
done
bash tools/bridge_tail/build.sh
python -B -m tools.bridge_conditional
python -B -m tools.bridge_backtest
bash tools/bridge_phase/build.sh
python -B -m tools.bridge_phase
python -B -m tools.bridge_jitter

python -B -m tools.bridge_contact_fit
python -B -m tools.bridge_contact
python -B -m tools.bridge_replay --jobs 5

python -B -m tools.bridge_drive
python -B -m tools.bridge_drive_events
python -B -m tools.bridge_relief
python -B -m tools.bridge_hold

python -B -m tools.bridge_wall
python -B -m tools.bridge_review
python -B -m tools.bridge_view
python -B -m tools.bridge_review --verify
python -B -m tools.bridge_view --verify
```

`bridge_wall` 单独运行，尽量避免并行编译和大批量仿真。它测量本机的线程调度、求解和写入耗时。重新测量会生成新的时间戳和摘要，不能要求两次结果字节一致。其余固定时钟试验比较相同模型、构建、种子和场景下的轨迹摘要。接触复演只保留匹配后的窗口指标和校验值，原始缓存完整时可用 `python -B -m tools.bridge_replay --cached` 重算。
