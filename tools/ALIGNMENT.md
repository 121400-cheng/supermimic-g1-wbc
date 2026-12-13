# 2 ms 时序评估

本页只讨论离线 C++ MuJoCo 仿真，所有时延、噪声与执行器参数均为人为压力假设。该试验比较两个训练种子，不代表实机可靠性。物理和指令链路以 500 Hz 更新，策略每 20 ms 推理一次。直梯只用 IMU 航向，平地和双沟沿用 `eval_ascent` 的反馈控制与带掩码的扫描处理。各模型只更换 997 维 ONNX。

## 运行与追加

在仓库根目录激活与此前评估一致的 Linux 或 WSL 仿真环境。首次执行先冻结 6 个场景和每模型 60 场试验，再依次运行模型。已有目录每次只运行一个脚本进程，可在该进程内并行 3 场。

```bash
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}" MUJOCO_GL=egl
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B -m tools.eval_alignment --build-dir /tmp/g1_showcase_build \
  --output-dir runs/g1_alignment/eval --jobs 3 \
  --model baseline_s1=runs/g1_ascent/models/ascent_s1_long/perceptive.onnx \
  --model baseline_s2=runs/g1_ascent/models/ascent_s2_long/perceptive.onnx
python -B -m pytest -q tests/test_eval_alignment.py
```

追加时保持构建目录和输出目录不变，改用新的 `--model control_s1=模型路径` 等参数。保留旧模型文件，脚本会复核已记录的模型、元数据、场景、CSV 和评估代码哈希。同名同哈希跳过，同名变更拒绝。输出 `summary.json` 的 `complete` 表示已记录的每个模型都跑全 60 场。按 `_s1` 或 `_s2` 配对时，`paired` 记录各指标从假到真及从真到假的场次，跌倒一项从假到真表示退化。

## 固定矩阵

- 直梯五级，高 5 或 8 cm，起点 93 或 117 cm，踏面 34 cm，速度 51 或 59 cm/s，骨盆高度目标 73 cm。全部 8 种组合跑 clean、fixed、jitter。每种高度下的 93 cm 配 51 cm/s、117 cm 配 59 cm/s 两条组合另跑其余 5 项，共 44 场。
- 平地 6 秒、0.75 m/s，双沟 7 秒、0.80 m/s，首沟宽 230 mm，起点偏移 +65 mm。两者各跑 8 项。场景、随机种子与命令参数见 `matrix.json`。
- clean 无总线延迟，fixed 给本体采样和执行发送各加 8 ms。以下每组只在 fixed 上单独增加一种扰动。同一几何和速度组合沿用同一随机种子。比较某项压力时只取与 fixed 匹配的试验。

| 组别 | 增加的假设 |
|---|---|
| jitter | 执行链路在 4、6、8、10、12 ms 中均匀采样。迟到与同拍合并的命令计入 rejected |
| burst | 从 1.200 秒起停发 16 ms，共 8 包，接收端保持上一条有效目标 |
| noise | 白噪声标准差分别为重力分量 0.005、角速度 0.02 rad/s、关节角 0.002 rad、关节速度 0.05 rad/s、扫描 0.01 m |
| hold | 扫描采集周期从 20 改为 40 ms，中间保持前帧 |
| motor | 对限幅后力矩增加 4 ms 时间常数的一阶响应 |
| bias | 每关节整局固定偏置均匀分布于 ±0.01 rad，陀螺 z 轴偏置 +0.01 rad/s |

## 诊断与基线

`timing` 每 2 ms 核对时龄和命令序号，报告均值、P95、峰值，单位为 ms。`sensor` 和 `scan` 表示当前可用帧的年龄。`action` 与 `applied` 分别从最新推理输出和已施加动作所用的本体采样时间算起，`send` 从已收到的指令发送时刻算起。后两项排除启动时尚未收到指令的行。CSV 的时间列为积分后时刻，时龄按积分前计算。扫描保持时的峰值是 38 ms，策略实际只在 20 ms 的整数倍采样。推理周期会影响动作年龄，8+8 ms 固定延迟下施加动作的峰值为 34 ms，抖动和丢包时分别达到 38 和 50 ms。

直梯沿用 `stairs.diagnose`，每只脚越过对应边缘并通过足底高度检查，向上载荷至少 20 N 持续 40 ms 才算承重。后续台阶可满足前级阈值。登顶后还需最终后脚越过平台边缘、无跌倒或停机、横偏小于 0.90 m 才算完成。双沟另统计通过且未碰壁、未触坑底的场数。

| 模型 | 双脚达到首阶 | 双脚登顶 | 直梯通过 | 直梯跌倒 | 平地通过 | 双沟通过 | 双沟无碰壁与触底通过 |
|---|---:|---:|---:|---:|---:|---:|---:|
| baseline_s1 | 33/44 | 23/44 | 23/44 | 19/44 | 8/8 | 5/8 | 2/8 |
| baseline_s2 | 32/44 | 21/44 | 20/44 | 19/44 | 8/8 | 1/8 | 0/8 |

合并两个种子的直梯配对试验，clean、fixed、jitter 分别通过 14/16、7/16、6/16。双沟只有一种几何，需分别看种子和扰动条件。单一场景的通过数不能外推为跨地形成功率。
