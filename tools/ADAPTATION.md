# G1 执行器适应性冻结评估

每个模型运行 **48 场主试验和 4 场附加等待回放**。主试验比较两种训练种子下同一工况的结局变化。附加回放检查主机推理等待对动作采纳时序的影响，单独计分。测试数据不用于训练、选模或改变控制参数。

## 运行

从仓库根目录运行，使用检查过 SHA-256 的 `/tmp/g1_servo_sil` 原构建。无需重编译。默认输出为 `runs/g1_adaptation/eval`，同时最多运行三个 CPU 仿真进程。

```bash
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 -B -m tools.eval_adaptation --jobs 3 \
  --model base_s1=runs/g1_alignment/models/timed_s1/perceptive.onnx \
  --model base_s2=runs/g1_alignment/models/timed_s2/perceptive.onnx
python3 -B -m tools.eval_adaptation --jobs 3 \
  --model control_s1=runs/g1_adaptation/models/control_s1/perceptive.onnx \
  --model robust_s1=runs/g1_adaptation/models/robust_s1/perceptive.onnx \
  --model control_s2=runs/g1_adaptation/models/control_s2/perceptive.onnx \
  --model robust_s2=runs/g1_adaptation/models/robust_s2/perceptive.onnx
python3 -B -m pytest -q tests/test_eval_adaptation.py tests/test_servo_stress.py
```

可分批追加 `--model NAME=PATH`。同一输出目录每次只启动一个评估程序。首次运行先生成 8 个 MJB 文件和 `matrix.json`，随后按模型写入临时目录。每个模型的 52 场全部完成后，发布模型目录和更新后的 `summary.json`。同名同哈希的模型直接跳过。已有清单、代码、二进制、场景、模型、元数据、CSV 和执行器报告在追加时复核。所有模型均需通过 997 维 ONNX 接口与控制元数据一致性检查。首次保存的矩阵 SHA-256 为 `c69dbc89e659a9d832a3c3fa2212b1c3bd867c8961cd057e85a8a7f950dda49a`。

## 计分工况

直梯五级，踏深 32 cm，阶高 5 或 8 cm，首级距起点 89 或 121 cm，指令速度为 49 或 61 cm/s。8 种组合都使用 IMU 航向和 73 cm 骨盆目标。平地速度 75 cm/s，时长 6 秒。三条双沟速度均为 80 cm/s，时长 7 秒，首沟宽和整体偏移量分别为 215/+105、245/−55、270/+35 mm。第二沟宽度比首沟多 40 mm，实际判定边界从编译后的几何读取。平地和双沟均使用原有步态反馈和扫描掩码。

下表各有相同的 12 个工况，均以虚拟时钟运行。力矩、回差和阻力的参数为离线敏感性假设，见[执行器压力测试](../cpp_deploy/SERVO_STRESS.md)。

| 主试验 | 本体采样与执行 | 执行端附加假设 |
| --- | --- | --- |
| clean | 各 0 ms | 无 |
| fixed | 各 8 ms | 无 |
| play | 各 8 ms | 回差半宽 2 mrad |
| combined | 各 8 ms | 回差半宽 2 mrad，平滑被动阻力上限为关节力矩上限的 0.25%，力矩时间常数 4 ms |

附加的 `wait` 工况从 fixed 中预取首级距起点 89 cm、速度 61 cm/s 的两种梯高，以及平地和首沟宽 245 mm 的双沟。读取[主机等待记录](../review/g1-waits/delay.txt)，每场从第一项按原顺序取值。只移植观测提交至控制器采纳之间的等待拍数，不移植原主机实验的 20 ms 扫描延迟。所有场次均以 20 ms 周期更新扫描，额外扫描延迟为零。回放期间不启动异步线程。

## 读取报告

- `stats[模型].main` 只计 48 场。其下的分场景统计与 `main` 同级，`stairs` 为 32 场，`flat` 为 4 场，`gap` 为 12 场。另有 `wait`、`stairs_wait`、`flat_wait` 和 `gap_wait`。不同层级的计数不能直接相加。
- `paired.robust_s1_vs_control_s1` 等键只比较同一种子。各指标的 `gained` 和 `lost` 列出从假变真和从真变假的场次编号。对于跌倒、掉落和触壁，新增表示退化。
- 判据复用 [eval_ascent](eval_ascent.py)。登顶需要双脚在平台有足够承重且满足末帧和横偏条件。控制器停机单列。掉落 `drop` 是原仿真器足底低于阈值的标志，可与倾倒或高度失败同拍发生。双沟 `clean_pass` 需要通过并且没有脚部触墙或触坑，`no_contact` 仅描述未发生这两类接触。
- [采纳时序校验](replay_waits.py)逐拍独立计算控制器采纳、命令接收、发送序号与五种时间差。脚本检查每份 `.servo.json` 中的参数、激活计数和上界，按分组累计目标偏移、目标保持、阻力激活、耗散和阻尼旁路。不同场次可能提前跌倒，应结合 `joint_ticks` 解释计数。

## 两套旧模型的基准

| 模型 | 直梯 /32 | 平地 /4 | 双沟 /12 | 双沟无异常接触通过 /12 | 主试验通过 /48 | 跌倒 /48 | 其中掉落 | 附加等待 /4 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| base_s1 | 17 | 4 | 3 | 2 | 24 | 22 | 4 | 3 |
| base_s2 | 20 | 4 | 2 | 0 | 26 | 20 | 5 | 2 |

两套基准都没有触发控制器停机。组合扰动下通过数分别为 7/12 和 4/12。该差异说明结果受训练种子和测试工况影响。样本仅覆盖上述仿真矩阵，无法给出真机通过率。
