# G1 Harbor · 从动作收益预测到驱动响应和闭环验证

**本轮保留默认控制器。** 接收端的单步执行效果已能在本批标称仿真中准确重建。跨步态干预收益与跌倒风险仍缺乏可靠预测。跨后端试验定位到一处可以单步复现的右脚接触差异，需在采用减半策略前解决。

| 方向 | 证据 | 结论 |
|---|---|---|
| [01 动作条件预测](01-action/README.md) | [三折模型](01-action/model.json) · [反例](01-action/counterexamples.csv) | 整个几何留出。2 秒角动量模长变化 MAE 降至 0.00568 kg·m²/s，但 3.2 秒碰壁增量 MAE 为 31.12 拍，超过零变化对照的 19.33 拍。保留离线模型 |
| [02 执行器内部响应](02-drive/README.md) | [参数](02-drive/identified.json) · [首次不同关节](02-drive/first-effects.csv) · [效果预测](02-drive/effect.json) | 29 关节记录反推出回差半宽 2 mrad、低通时间常数 4 ms。262 mm 快速恢复的 40 个不同位置目标全部在回差后变成相同参考值 |
| [03 跨步风险监测](03-risk/README.md) | [18 种筛查](03-risk/screening.csv) · [转换对照](03-risk/events.csv) | 主预警比首次碰壁晚 720 ms。再计 16 ms 假设应用等待，距跌倒标记终局仅 374 ms。非跌倒轨迹误报 3/7。全部筛查未达到拟定条件 |
| [04 跨后端闭环](04-loop/README.md) | [逐窗结果](04-loop/comparison.csv) · [输入互换](04-loop/cross.csv) · [单步定位](04-loop/restart.json) | 4 个 80 ms 窗口。267 mm 减半在右踝俯仰出现约 0.698 rad/s 分歧。固定起点重复 2 ms 仍出现额外候选接触，保留为失败样本 |

## 项目判断

1. **指令能否改变写入量**可以在收包后依据执行器历史判断。用当前收到的两种候选指令、上一参考值、关节状态和上一驱动输出推算 50 个关节拍，忽略回差时有 43 个误判，加入回差后为 0。它们来自三组干预，其中 40 个属于同一段保持，不能作为实机准确率。
2. **改变写入量是否值得**仍未解决。262 mm 减半实际在固定窗内多 48 个受力碰壁采样，模型只预测多 2.35 个。267 mm 减半实际减少 3 个，模型预测增加 25.07 个。模型只使用授权前已获得的重建状态。收包后才知道的驱动结果不作为授权前特征。
3. **闭环一致性**需要在过沟沿的具体状态验证。原生同输入回放逐值复现。对照中保留原 C++ 策略、在途队列、传感器更新和标称执行器，由 CPU Warp 积分。原生与 Warp 同属 MuJoCo 家族，前者还负责混合分支的传感器刷新和接触评分。独立引擎、整条路线混合闭环、异步实时性能、撤权后的安全性和目标 G1 真机均未验收。
4. **下一项优先定位**是第 4442–4444 ms 右脚几何对 34/2 与 35/2 在两后端的接触距离、约束激活和冲量。用当前已验证的同状态重启，同时保留另两种初态作为反例。该问题未解决前，保持现有部署策略。

## 数据与复核

[上一轮对照](../g1-harbor-next/README.md)保留原样。动作模型和风险监测用三种已知历史几何，只有一个有跌倒标记的运动轨迹。执行器和跨后端验证使用其中的 262、267 mm。每拍 2 ms。多次采样和重复基线均不计作新的独立场景。

从仓库根目录运行下列离线复核，不启动物理引擎。Windows 本轮 40 项新测试全部通过。完整 Harbor 组通过 139 项，跳过 7 项。WSL 选取 49 项通过，1 项未开启，已补验 Windows 跳过的 6 项原生测试。覆盖重复，不相加。未重跑旧停机实验的全部 122 条轨迹。Ruff 检查和格式检查均通过。

```powershell
python -B -m tools.harbor_response.action
python -B -m tools.harbor_response.drive
python -B -m tools.harbor_response.effect
python -B -m tools.harbor_response.risk
python -B -m tools.harbor_response.loop
python -B -m tools.harbor_response.cross
python -B -m pytest -q -p no:cacheprovider tests/test_harbor_response_action.py tests/test_harbor_response_drive.py tests/test_harbor_response_risk.py tests/test_harbor_response_loop.py
```

## 原生实验复演

使用[原 Linux 本地资产和模型环境](../g1-harbor-handoff/fork/README.md)及 MuJoCo、MuJoCo-Warp 4.0.1。另建验证副本，保留历史依赖，本轮 `02-drive` 只预置 [protocol.json](02-drive/protocol.json)，`04-loop` 不预置结果。新程序只修改 CMake 构建目录的临时源码。执行前复核 Windows 与 WSL 无并发仿真，逐条串行运行，已有记录不会被覆盖。首次构建因生成脚本的源码匹配失败而停止，已修正匹配并在新目录重新构建。首次混合短窗评分失败见[记录](04-loop/attempt-01.json)。

```bash
set -e
export PYTHON=python PYTHONDONTWRITEBYTECODE=1 MUJOCO_GL=egl
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES=""
bash tools/harbor_response/build.sh
python -B -m tools.harbor_response.collect 262-noop
python -B -m tools.harbor_response.collect 262-fast
python -B -m tools.harbor_response.collect 262-half
python -B -m tools.harbor_response.collect 267-noop
python -B -m tools.harbor_response.collect 267-half
python -B -m tools.harbor_response.collect 262-half --loop
python -B -m tools.harbor_response.collect 267-half --loop
python -B -m tools.harbor_response.cross --collect
python -B -m tools.harbor_response.isolate
```

[采集程序](../../tools/harbor_response/collect.py) · [受控本地积分](../../tools/harbor_response/worker.py) · [回归测试](../../tests/test_harbor_response_loop.py)
