# Unitree G1 的 HG 消息离线复核

范围限定为 29 自由度、腰部可动、PR 串联关节定义。适配器只接受内存数据。它不会初始化 DDS、选择网卡、切换机器人模式或发送指令。

## 复现

从仓库根目录运行。第一项仅需 Linux 或 WSL、C++20 和标准库。

```bash
g++ -std=c++20 -O2 -Icpp_deploy/include cpp_deploy/tests/test_sdk2_offline.cpp -o /tmp/test_sdk2_offline
/tmp/test_sdk2_offline
```

第二项需要本地保存 [Unitree SDK2 固定版本](https://github.com/unitreerobotics/unitree_sdk2/tree/b7fec6020eb93d4c059a6edf19905e12a75a8d3d) 的源文件。脚本只读该目录，按 SHA-256 校验五个 HG 头文件与一份 G1 示例，从 `G1JointIndex` 独立提取 29 个 PR 关节的顺序，并在临时目录编译原始生成类和 `Crc32Core` 函数。它排除了 DDS 注册和示例控制程序。

```bash
python3 cpp_deploy/tests/check_sdk2_reference.py /path/to/unitree_sdk2
```

本轮 Linux x86-64 两项均通过。交叉验证使用人工构造的非零数据，关节名按逆序传入。两种实现独立填充结构后逐字节相同。

| 本地对象 | 长度 | 本测试样本 CRC |
| --- | ---: | --- |
| [LowState_](https://github.com/unitreerobotics/unitree_sdk2/blob/b7fec6020eb93d4c059a6edf19905e12a75a8d3d/include/unitree/idl/hg/LowState_.hpp) | 2092 字节 | `0x93a5ac6b` |
| [LowCmd_](https://github.com/unitreerobotics/unitree_sdk2/blob/b7fec6020eb93d4c059a6edf19905e12a75a8d3d/include/unitree/idl/hg/LowCmd_.hpp) | 1004 字节 | `0x6e41a7da` |

## 数据约定

- 使用 `UnitreeSdk2Adapter(policy_joint_names)` 构造。按[官方 G1 关节顺序和 CRC 示例](https://github.com/unitreerobotics/unitree_sdk2/blob/b7fec6020eb93d4c059a6edf19905e12a75a8d3d/example/g1/low_level/g1_ankle_swing_example.cpp)映射前 29 槽，其余六个命令槽清零。未知或重复名称会被拒绝。字符串构造器保留给旧的无状态模拟测试。
- `ingest(image, sample_us)` 接收小端本地对象镜像。也可用 `ingest_generated(state, sample_us)` 传入同一 ABI 的官方生成对象。记录器须提供与控制器同域、单调的微秒采样时间。设备 `tick` 只用于检测重复、倒序和 32 位回卷，不假设刻度或时钟同步。重新启动或变更机型后应新建实例。
- `read_state` 输出按策略排列的关节位置、速度、陀螺仪和重力投影。四元数采用[官方 WXYZ 约定](https://github.com/unitreerobotics/unitree_rl_gym/blob/main/deploy/deploy_real/common/rotation_helper.py)。本地检查拒绝非有限输入、四元数模平方偏离 1 超过 0.1、有效关节故障字非零、CRC 错误、AB 模式和机型变化。验证失败时缓存失效。扫描数据需另行提供。
- `write_command` 沿用已验证的 `mode_machine`，将策略前馈量写入 `tau`。通过 `command_image()` 或 `copy_to_generated(cmd)` 读取本地结果。HG 没有独立急停字段。本项目把正阻尼请求表示为启用、零刚度、零目标速度及零前馈，零阻尼请求使用禁用模式。这是本地映射约定。

结果仅验证上述对象布局、字段转换与校验算法。没有真实机器人抓包，未验证 DDS/CDR 传输、固件兼容、机型识别、IMU 安装方向、时延或实体急停效果。机型编号由夹具任意指定，不代表实际设备。
