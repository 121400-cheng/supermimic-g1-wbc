# 五级直梯冻结评估

`tools.eval_ascent` 只读取事先确定的 997 维 ONNX 及其控制元数据，调用现有 C++ 控制器和 MuJoCo。测试结果用于比较已冻结模型，不能回流到训练、挑选检查点或寻找命令参数。训练与开发阶段须另设场景和种子。固定工况涵盖范围有限，计数不等同于真实机器人通过率。

## 复现与追加

在仓库根目录运行。需要已有 Linux 或 WSL 构建、MuJoCo、ONNX Runtime 和场景依赖。评估不调用训练程序。环境变量限制 CPU 线程并屏蔽 GPU。

```bash
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 -B -m tools.eval_ascent --build-dir /tmp/g1_showcase_build \
  --models-root runs/g1_next/learned_final --actors initial control robust \
  --output-dir runs/g1_ascent/baseline --jobs 3
```

在独立输出目录复用基线的 12 个 MJB。每个模型的路径为 `<models-root>/<actor>/perceptive.onnx`。若只有初始模型就绪，可先单独运行第一条命令，之后对同一目录串行追加。也可在第一条命令中一次列出所有名称。

```bash
python3 -B -m tools.eval_ascent --build-dir /tmp/g1_showcase_build \
  --models-root runs/g1_ascent/models --actors initial \
  --output-dir runs/g1_ascent/test --reuse-scenes runs/g1_ascent/baseline --jobs 3
python3 -B -m tools.eval_ascent --build-dir /tmp/g1_showcase_build \
  --models-root runs/g1_ascent/models --actors control_s1 ascent_s1 \
  --output-dir runs/g1_ascent/test --jobs 3
python3 -B -m pytest -q tests/test_eval_ascent.py tests/test_stairs.py
```

每个输出目录保存一份 `matrix.json`，含场景摘要、二进制与计分程序摘要、库版本、工况和参数。复用时检查冻结协议和每份 MJB。追加时检查已有 CSV、工况完整性和本次指定的同名模型权重，控制元数据须与初始模型完全相同。相同模型会跳过。不同权重使用新名称。禁止两个进程同时写同一个输出目录。

每完成一个模型，程序更新 `summary.json`。其中 `complete` 对应已写入的模型，使用报告前还需核对 `models` 中的名称。每个模型目录保留 `meta.txt` 和逐拍 CSV。单场记录含 CLI、摘要及诊断。首轮基线约占 990 MB，其中场景约 854 MB。

## 固定的 48 场

- 楼梯 32 场。五级直梯，阶高 5 和 8 cm，踏面 33 cm，起点至第一立面的距离为 88、98、112、122 cm，前进命令为 47 和 63 cm/s，骨盆 73 cm。每种高度分别测试 0 和 16 ms 总延迟，后者为状态和执行各延迟 8 ms。每个组合有 8 场。沿用 `tools.stairs` 的等目标距离时长、IMU 航向和原始扫描。
- 平地 4 场，6 秒、0.75 m/s。双沟 12 场，7 秒、0.80 m/s。三条沟道的第一沟宽与整体平移量分别为 225/+85、255/−115、275/+25 mm，第二沟加宽 40 mm。判定边界直接读取编译后的模型。平地与每条沟道都测干净输入、延迟输入和两次缺测。使用相同的 `--feedback --masked-scan`。
- 延迟输入为状态 8 ms、执行 8 ms、扫描 20 ms。缺测输入为状态 4 ms、执行 4 ms、扫描 40 ms，另叠加噪声、随机丢点和局部遮挡，使用种子 72031 和 72043。该项混合了多种扰动，不能单独归因于丢点。

## 如何读结果

楼梯使用 [stairs.diagnose](stairs.py)。两脚各自越过第一阶边界并维持足够负重与高度 40 ms，记为 `both_first`。脚可以落到更高一级，无须同时踩在第一块踏面上。两脚都在平台有效承重记为 `both_summit`。最终登顶 `passed` 还要求全程未跌倒或停机、末帧后脚越过平台起点，且横偏始终小于 0.90 m。

平地与双沟沿用 [run_sil.summarize](../cpp_deploy/run_sil.py)，检查持续时间、速度、横偏和前进距离，双沟另要求最后一秒双踝越过末沟。由 [gap_diagnostics](../cpp_deploy/gap_diagnostics.py) 识别脚部触墙和触坑。仅 `clean_pass` 同时满足通过且未触墙或坑。`no_contact` 单独表示没有上述异常接触，提前跌倒也可能满足。

`stats` 按模型、场景、梯高与延迟或干扰类型统计。横偏单位为米，分别列出单场最大绝对横偏的平均值和最坏值。`paired_vs_initial` 逐个工况列出每项布尔指标从假变真或从真变假的场次 ID。对于跌倒和触墙，假变真表示退化。同一指标的分组之间可能重叠，不能跨层相加。

## 旧权重基线

WSL、MuJoCo 4.0.1、ONNX Runtime 1.32.0，以 3 个 CPU 仿真进程运行 144 场，用时 88.9 秒。再次复核并跳过同名模型用时 6.3 秒。矩阵 SHA-256 为 `39f0bf2952456996e620b06b1d42ba241bac368533b48c48a06644cb38c04899`。

| 旧模型 | 双脚首级 /32 | 5 cm 登顶 /16 | 8 cm 登顶 /16 | 梯上跌倒 /32 | 平地通过 /4 | 双沟通过 /12 | 双沟无异常接触通过 /12 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| initial | 15 | 10 | 2 | 20 | 4 | 3 | 1 |
| control | 18 | 12 | 1 | 19 | 4 | 5 | 0 |
| robust | 18 | 12 | 1 | 19 | 4 | 3 | 0 |

在 8 cm、总延迟 16 ms 的 8 个工况中，三组均未完成登顶。相对 initial，control 在全部 32 场楼梯中新通过 5 场、失去 4 场，robust 新通过 6 场、失去 5 场。两组的净增均为 1 场，实际发生变化的场景不同。
