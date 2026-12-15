# G1 · 六个早期仿真策略与右腿动力学参数

每个阶段只保留一个与历史演示对应的独立 ONNX。按原始展示选取，不能把一个种子的结果当作整组表现。不同阶段复用同一套 29 关节控制元数据。推理所需的权重与参数都已嵌入 ONNX。没有默认上机策略或目标机器人验证。

| 阶段 | 代表模型 | 选择依据 |
|---|---|---|
| [Showcase](../../cpp_deploy/SHOWCASE.md) | [showcase.onnx](showcase.onnx) | `robust`，地形感知训练演示中的扰动续训候选 |
| [Ascent](../../cpp_deploy/ASCENT.md) | [ascent.onnx](ascent.onnx) | `ascent_s1`，第 64 轮的 8 cm 楼梯与 16 ms 延迟回放。第 128 轮另有历史评估 |
| [Alignment](../../cpp_deploy/ALIGNMENT.md) | [alignment.onnx](alignment.onnx) | `timed_s1`，比较当拍采纳与实测等待序列 |
| [Adaptation](../../cpp_deploy/ADAPTATION.md) | [adaptation.onnx](adaptation.onnx) | `robust_s1`，引入执行器扰动的续训分支 |
| [Foothold](../../cpp_deploy/FOOTHOLD.md) | [foothold.onnx](foothold.onnx) | `contact_s1`，初版落脚奖励演示。修正地形后的 2 × 2 结果另列在工程报告中 |
| [Stride](../../cpp_deploy/STRIDE.md) | [stride.onnx](stride.onnx) | `plan_s1`，带跨沟分支与步幅奖励的组合策略 |

## 本地验证

下载本目录，进入该目录后用 Python 3.10 及以上版本执行。离线推理需要 NumPy 和 ONNX Runtime CPU 版。

```bash
python -m pip install numpy onnxruntime
python -B verify.py
```

验证器检查 [SHA256SUMS](SHA256SUMS)、输入输出协议和 [共享控制元数据](meta.txt)，再逐模型运行平地、低台阶、高台阶、沟和历史异常值五种合成输入。[清单](manifest.json) 保存了原始模型摘要与 ONNX ReferenceEvaluator 1.23.2 生成的参考输出。ONNX Runtime CPU 1.32.0 在 30 次检查中最大动作绝对差低于 0.000002，验收阈值为 0.0001。这项核验只覆盖数值一致性。闭环试验见各阶段的工程报告。

输入 `obs` 为 float32 [1, 997]。前 930 项按投影重力、基座角速度、关节位置、关节速度、上拍动作分组，每组各 10 帧。其后是四项命令和 7 × 9 高度扫描。输出 `actions` 为 float32 [1, 29] 的策略动作。之后的 [Fusion](../g1-fusion-v1/) 等模型另有两项沟沿输入，不能混用接口。

## 右腿系统辨识

[sysid](sysid/) 中的六份 JSON 对应髋俯仰、髋侧倾、髋偏航、膝、踝俯仰和踝侧倾。每份只包含实际使用的等效物理参数、历史滤波系数、第二版执行器网络和残差网络的三组参数及归一化尺度。拟合使用公开的 [NVIDIA Anchor-Lab 固定版本](https://huggingface.co/datasets/nvidia/Anchor-Lab/tree/647edd5787cd764cdc041103ad282dc59214d919)，详见[辨识实验](../../cpp_deploy/SERVO_LAB.md)和[历史滤波](../../cpp_deploy/ANCHOR_HISTORY.md)。这里没有外部原始记录、训练曲线或优化器状态。

保留仓库中的 `tools/` 后，可以执行 `python -B verify.py --sysid`。该检查使用合成位置命令和首秒仿真反馈，验证六轴四类预测均为有限值。单轴闭环拟合只用于离线分析，未写入行走策略。
