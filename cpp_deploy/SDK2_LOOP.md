# G1 低层消息的纯内存闭环回归

这个试验检查从控制器到模拟电机的命令在通过 HG 消息后是否改变了机器人的运动。它在同一个进程里运行两套相同的 MuJoCo 模型。没有初始化 DDS、加载通信服务、访问网卡或连接设备。

1. 从第一套模型采样 29 个关节、陀螺仪和模拟 IMU 四元数，填入官方生成的 `LowState_`。按[官方 G1 示例](https://github.com/unitreerobotics/unitree_sdk2/blob/b7fec6020eb93d4c059a6edf19905e12a75a8d3d/example/g1/low_level/g1_ankle_swing_example.cpp)计算 CRC 和关节索引。
2. 由本项目适配器读取消息，验证时间、关节位置与速度、角速度和重力投影。控制器使用同一套 500 Hz 同步逻辑和 50 Hz ONNX 推理。感知策略的地形扫描通过独立模拟输入提供。
3. 将控制器命令编码成官方 `LowCmd_`，用官方 CRC 和成员访问器独立读取，再驱动第一套模型。第二套模型直接接收同一次推理的原始控制器命令。每步比较两套模型的时间和全部 36 个 qpos 的原始字节。

## 复现

在仓库根目录运行。需要 Linux、G++、Python 环境中的 MuJoCo 和 ONNX Runtime wheel、[固定版本的 SDK2 源文件](SDK2_OFFLINE.md)以及下列本地实验产物。脚本校验 SDK2 源文件摘要，仅在独立临时目录编译所需数据类和仿真代码。

```bash
scene=runs/g1_drive_1213/flat_mass1.0_friction1.0.mjb
models=runs/g1_1213/models
meta=runs/g1_1213/candidate
python3 -B cpp_deploy/tests/check_sdk2_reference.py /path/to/unitree_sdk2 \
  --loop "$scene" "$models/blind.onnx" "$meta/blind.txt" \
  --loop "$scene" "$models/perceptive.onnx" "$meta/perceptive.txt"
```

## 本次结果

在 WSL x86-64、MuJoCo 4.0.1、ONNX Runtime 1.32.0 下，两个模型都完成了完整回归。

| 策略输入维数 | 位姿逐字节一致 | 推理次数 | 重力分量最大绝对误差 | 锁存阻尼 |
| ---: | ---: | ---: | ---: | ---: |
| 934 | 533 / 533 | 53 | 5.96 × 10⁻⁸ | 3 / 3 拍 |
| 997 | 533 / 533 | 53 | 5.96 × 10⁻⁸ | 3 / 3 拍 |

前 500 拍包含一次故意损坏后重送的状态和 32 位设备计数器回卷。最后正常采样在 998 ms。测试程序随后保持这份已验证的样本，满 60 ms 时仍正常，62 ms 时切到阻尼。恢复新样本后继续验证两拍的锁存。

这项试验用合成的传感数据和本地对象镜像，覆盖软件里的字段、校验和控制行为。两套模型共享同一次推理，所以位姿一致只证明本场景中的指令转换没有改变模拟电机输出。未验证真实报文、CDR 序列化、网络收发、设备时钟、固件或实体安全行为。
