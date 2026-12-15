# 共享解码器与世界模型

这两个文件对应 [五技能动作跟踪](../../results/gifs/acrobatic_5skill_wm_ghost.mp4) 和 [全向速度控制](../../results/gifs/omnidirectional_velocity_control.mp4) 演示脚本使用的 `joint_motion_vel_g1` 训练目录。发布前已按张量逐项比较。没有优化器、评估日志或原始动作数据。

| 文件 | 作用 |
|---|---|
| [actor_rl_vel.pt](actor_rl_vel.pt) | 共用解码器、速度与动作跟踪的观测归一化及网络权重 |
| [world_model.pt](world_model.pt) | 动力学与仿真上下文参数 |
| [SHA256SUMS](SHA256SUMS) | 两份文件的校验清单 |

需要上游 SuperMimic 训练环境和与动作跟踪兼容的动作片段。在仓库根目录执行 [回放脚本](../../record_showcase_gifs.py) 时将 `--checkpoint` 指向 `releases/g1-joint`。使用 `torch.load(..., weights_only=True, map_location="cpu")` 读取状态字典。单独进行速度推理可使用 [速度控制 ONNX](../../results/onnx/policy_velocity_rl_g1.onnx)。
