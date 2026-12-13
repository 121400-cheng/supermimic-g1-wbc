# 右腿单关节的等效闭环模型

**用现有波形无法可靠分离延迟与回差。** 在 A 上将两者同时固定为零并重新拟合，B 上六关节汇总位置 RMSE 从 0.008549 降至 0.008545，相对变化 −0.045%。保留摩擦项仍有预测价值。原始参数只描述给定姿态、波形和已有闭环下的输入输出关系。详见[辨识对照](../review/g1-servo-identifiability.json)。

## 模型和输入

[预测函数](../tools/servo_physics.py)只接收一个关节的时间戳、命令、首秒实测位置和模型参数。令命令初值为 \(u_0\)，延迟为 \(d\)。按原始纳秒时间戳对命令零阶保持。每个命令在到达时刻 \(t_i+d\) 更新回差状态

\[
s_i=u_i-u_0,\qquad
r_i=\mathrm{clip}(r_{i-1}, s_i-h,s_i+h),\qquad r_0=0 .
\]

\(h\) 是 play 半宽。反向时，命令须越过当前的保持区间才会带动内部目标。位置变化量 \(x\) 和速度 \(v\) 初值均为零。等效模型为

\[
\dot{x}=v,\quad
\dot v+2\zeta\omega v+\omega^2 x+
\omega^2 f\,\mathrm{Sign}(v)\ni \omega^2 K r,\qquad
\hat q=u_0+x+b .
\]

- \(\omega=2\pi f_n\)。`natural_hz` 是无阻尼自然频率，`damping_ratio` 是阻尼比，`gain` 描述相对初始命令的增益。由二阶线性部分推导的 −3 dB 带宽为 \(f_n\sqrt{a+\sqrt{a^2+1}}\)，其中 \(a=1-2\zeta^2\)。`bandwidth_hz` 不含非线性和采样效应。
- \(f\) 是库仑摩擦的等效角度。`Sign(0)` 取区间 [−1, 1]，允许静止黏着。步长为 \(\Delta\) 时，先算 \(z=v+\Delta\omega^2(Kr-x)\)，再将其绝对值减去 \(\Delta\omega^2 f\)，截到非负并保留符号，除以 \(1+2\zeta\omega\Delta+\omega^2\Delta^2\) 得到新速度。最后用新速度更新位置。求解按实际采样和命令到达时刻分段，超过 2.5 ms 的间隔均分为更短的子步。
- \(b\) 只使用 [0.2, 1) s 的实测位置减去模型响应的均值。启动校准期间使用截至当前的样本，1 s 后固定。更早的 200 ms 不作偏置校准。输出保留原始长度和采样时刻，不平滑测量，也不使用后续实测速度、位置或力矩。
- `play_rad` 和 `friction_rad` 字段按弧度约定命名。文中的位置和误差直接沿用源角度单位。等效摩擦不等于电机力矩，延迟也包含采样、动态响应和拟合误差。

## 参数辨识

沿用 [Anchor-Lab 单关节记录](../tools/anchor_single.lock.json) 和 [历史模型的时间窗](../tools/anchor_history.py)。六个关节独立处理。

1. A 的 [1, 30) s、[32.2, 62) s 用于辨识。线性对照令 \(h=f=0\)。非线性候选释放这两项。两者以校准后的位置 RMSE 为目标，多起点有界 Nelder–Mead 优化，每个起点至多 420 次目标函数评估。自然频率 0.4–24 Hz、阻尼比 0.12–4、增益 0.15–1.6、延迟 0–100 ms、回差半宽 0–0.025、等效摩擦 0–0.05。边界是拟合假设。
2. B 的对应两段只比较两组已拟合参数的 RMSE。本轮六关节均选中非线性项。保留两套系数和 B 的两个分数。C 由[独立评估入口](../tools/assess_servos.py)处理，未参与辨识和下列灵敏度对照。
3. [约束检查](../tools/servo_identifiability.py)将指定维度移出搜索空间，保留原有起点并加入全模型解的投影，在 A 上重估其他参数。固定后的解只做诊断，不回写模型。按每个关节在 B 的有效样本数汇总平方误差再开方，共 176,400 点。

| 拟合方式 | B 汇总 RMSE | 相对全模型变化 | 关节变化幅度 ≤ 1% |
| --- | ---: | ---: | ---: |
| 全部自由 | 0.008548995 | 参照 | — |
| 延迟固定为零 | 0.008540087 | −0.104% | 5/6 |
| 回差固定为零 | 0.008547271 | −0.020% | 6/6 |
| 两者固定为零 | 0.008545157 | −0.045% | 6/6 |

仅固定延迟时，右踝俯仰的误差下降 1.431%。1% 是预先设定的描述性比较尺度。部分约束解在 A 的误差也略低，多起点搜索仍存在局部最优。B 已用于选模型，且同一波形的时间样本相关，这些数字不能充当独立泛化证据，也不足以证明硬件没有回差或延迟。进一步辨识需要独立时钟、可控反向幅值和不同负载的测量。

## 离线复核

在仓库根目录运行。数据已下载时无需联网。读取文件用 PyArrow，拟合用 NumPy 和 SciPy，Numba 仅在 CPU 上加速递推。没有 Numba 时使用同一 Python 递推。此次在 Windows 已有环境中，六关节 A/B 基本辨识含读数约 14 秒，约束检查约半分钟。

```python
from tools.servo_physics import fit, predict

model = fit(t_a, u_a, q_a, t_b, u_b, q_b)
prefix = q[t < 1_000_000_000]
selected = predict(t, u, prefix, model)
linear = predict(t, u, prefix, model["linear"])
```

```bash
python -m pytest -q tests/test_servo_physics.py
python -m tools.servo_identifiability --root runs/g1_external/single --output runs/servo_refit_check.json
```

复核脚本只读取经 SHA-256 锁定的 12 份 A/B 文件，输出路径须为新文件。没有控制器接口。
