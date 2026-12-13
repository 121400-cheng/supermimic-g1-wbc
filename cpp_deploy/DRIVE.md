# 执行器压力试验

本页只讨论离线 MuJoCo 仿真。参数均为人为设定的压力条件，未用 G1 电流、温度或测功数据标定。实验用来识别策略对执行器假设的敏感性，不能据此推断实机寿命、温度或通过率。

## 复现

按 [VALIDATION.md](VALIDATION.md) 配好 Linux 环境和全精度 ONNX。在仓库根目录运行下列命令。每次输出到新目录，保留失败轨迹。

```bash
build=$(mktemp -d)
bash cpp_deploy/build_sil.sh "$build"
python -m pytest -q tests/test_drive.py
models=runs/g1_1213/models
out="runs/drive-$(date +%Y%m%d-%H%M%S)"
for tau in 0 4
do
  python -m cpp_deploy.run_drive --build-dir "$build" --models "$models"/*.onnx \
    --output-dir "$out/tau-$tau" --motor-tau-ms "$tau"
done
```

脚本固定虚拟时钟、IMU 航向和种子 11，默认采用 `terrain` 控制器。每种模型和场景总会先跑一场 `nominal`，可用 `--profiles speed thermal` 等组合减少对照项。沿用 [run_sil.py](run_sil.py) 的场景、指令和任务门槛，平地 6 秒、0.75 m/s，双沟 7 秒、0.80 m/s。`summary.json` 记录哈希、任务通过与跌倒、沟边接触文件和驱动计数。脚本检查计数、时长和边界，运动任务失败仍保留为有效试验。

## 执行顺序与口径

原生 `g1_cpp_sim` 可在原参数后追加 `--drive-profile combined --drive-report report.json`。两项独立可选，报告路径须为新文件。省略 profile 时沿用原有限幅与可选 `--motor-tau-ms`，主 CSV 不增加列。

每个 2 ms 周期，在接收端用当前关节状态计算 PD 力矩并按原静态上限 L 限幅。随后按 [drive_stress.hpp](include/drive_stress.hpp) 处理。

| 开关 | 假设 |
|---|---|
| `deadzone` | 目标力矩幅值减 0.005 L，最低为零，保留方向。 |
| `friction` | 只在目标正功时扣除附加传动损耗 `0.015 L tanh(abs(关节角速度)/0.4)`，最低为零。无指令时不引入被动阻力，原模型关节阻尼、摩擦和地面接触参数均保留。 |
| `--motor-tau-ms` | 独立的一阶滤波作用于上述目标，上拍为最终施加值。0 ms 关闭。 |
| `speed` | 滤波后正功时，角速度绝对值在 4 到 16 rad/s 间使上限从 L 线性下降至 0.45 L，区间外取端点。制动方向不受此项影响。 |
| `thermal` | 每关节从零起，以 0.5 秒时间常数更新已施加归一化力矩平方的指数平均。下一拍使用该值，从 0.025 到 0.12 将上限由 L 线性降至 0.55 L，两端封顶。该加速负载指标无温度单位。 |
| `combined` | 同时启用四项假设。速度与热上限取较小者，滤波后仍须满足此上限。滤波时间常数需单独设置。 |

原 CSV 的 `saturated` 和 `peak_ratio` 仍按静态上限统计。独立报告按关节与时刻计数，`joint_ticks` 等于 29 乘实际帧数。`*_active` 表示进入对应区域，`*_clipped` 表示滤波后力矩实际超过对应动态上限。两项可重叠，`dynamic_clipped` 计并集。`deadzone_zeroed` 只数非零目标被死区归零的次数。

## 本地仿真对照

使用 `runs/g1_1213/models` 的两个模型，分别在 0 ms（本机 `runs/g1_drive_1213/summary.json`） 和 4 ms（本机 `runs/g1_drive_motor4_1213/summary.json`） 完成 24 场。8 条 nominal CSV 与已有的 `final_recheck/imu`、`transport/motor4` 同条件轨迹 SHA-256 全部一致。下表为每组 6 种设定中的任务通过数。

| 力矩滤波时间常数 | 盲控平地 | 感知平地 | 盲控双沟 | 感知双沟 |
|---|---:|---:|---:|---:|
| 0 ms | 6/6 | 6/6 | 0/6 | 4/6 |
| 4 ms | 6/6 | 6/6 | 0/6 | 6/6 |

0 ms 感知双沟中，附加传动损耗在 1.984 秒触发倾斜判据，综合条件在 1.980 秒触发高度判据。单独速度衰减有 565 个关节时刻进入降额区，实际截断为零。单独热降额实际截断 350 次，仍通过。4 ms 下这两场失败转为通过，其中附加损耗场仍有双脚接触沟壁的记录。每一格是固定场景的确定性对照，不能推断增加滤波普遍有益。下一步应独立改变入沟相位、速度与沟宽，并将碰壁单独统计。
