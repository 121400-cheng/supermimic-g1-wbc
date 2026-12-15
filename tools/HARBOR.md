# Harbor 复现实验与核验

[四项结果与结论](../cpp_deploy/HARBOR.md) · [离线对照页](../review/g1-harbor/index.html) · [逐场比较](../review/g1-harbor/plan-scores.csv) · [上游依赖](CONFLUENCE.md)

## 先检查已有数据

从仓库根目录运行。复核使用 Python、NumPy 和 pytest，Linux 下的原生测试还使用 g++ 和项目依赖。可选 Node.js 用于逐项检查页面交互。CI 不需要历史训练目录或重跑 MuJoCo。

```bash
python -B -m pytest -q tests/test_harbor*.py tests/test_confluence*.py
python -B -m tools.harbor_contact_review
python -B -m tools.harbor_time_review
python -B -m tools.harbor_stop --verify
```

[校验器](harbor_review.py) 从保存的投影、日志摘要、输入文件和逐场 SHA-256 重建比较表。测试重新拟合每个留出折并与冻结权重比对，验证编入 C++ 的权重与 JSON 一致，用独立 C++20 程序重算有效投影的最差收益、误差估计和最终动作。各计分文件的原始时钟和散列保留在 [证据目录](../review/g1-harbor/)。

## 全身预测的试验设计

**动作与时序。** 沿用同一 ONNX 策略、传感延迟和 Pulse 接收器。首个请求只比较 6 与 0 ms 的预测提前量。两种动作都在 6 ms 的逻辑准入时刻接受检查。后续请求一律使用 6 ms 提前量。预测先取得滞后 8 ms 的安装回执，再由同一初态生成两条候选轨迹，任何验证用的未来受力、跟踪、通过结果均不传入控制器。

- [C++ 接入](harbor_plan/overlay.py) 仅在独立 hbrisk 构建启用。两条候选均借用 [Confluence 物理投影](confluence_rt/project.inc)，比较回执低端、当前估计延时和高端加持包压力三种情景，每种都有 35 自由度接触切换、执行器实际安装轨迹和 48 ms 全足扫掠。这里的“安装”为仿真接收端施加的指令。
- [风险计算](harbor_plan/risk.hpp) 先保留上一版弱支撑规则，再要求预测支撑占比至少 0.10。将每项代价对两动作的差记为 Δ，即参考减备选。净空不足、捕获偏移、支撑利用率、驱动功、跳变超额和安装误差的权重分别允许 ±10% 变化，同一情景内两动作共用权重。每种延时情景的保守收益为 ΣΔ − 0.10 Σ|Δ|。三个收益的最小值必须大于 0.40，单位为原加权代价。权重范围和阈值均为开发期假设。
- [误差模型](harbor_risk.py) 只学习首次连续收包 160 ms 内目标跟踪 RMSE 的配对差，正值代表切换后变差。历史 201 对中 177 对有有效双解、首次均被采纳且两臂均有目标窗口。特征共 15 项，包括负载、接触占比、倾角、几何与动态投影、包龄范围、持包次数和两条动作之差。训练时 39 个几何各留出一次，其余路线等总权，固定物理尺度，岭回归系数 8，训练目标截至 ±5 mrad，验证残差不截尾。对每一折保留该路线的最大单侧残差，线上在各折预测值加对应残差后取第 32 小值。这个经验上界可能被超过，不能解释成跌倒概率或真实系统的置信保证。
- 开发集比较 2、3、3.25、3.5 和 4 mrad 预算。2 mrad 没有实际干预，3 mrad 在三个分组均有干预且满足原筛查。3.25 mrad 使 97 组中的大跳变增加 3 次。更高预算在历史反例上增加平均误差。预算选择使用过全部历史结果，开发成绩只用于回归。新数据见 [配对输入](../review/g1-harbor/paired.json) 和 [原生控制](../review/g1-harbor/risk.json)。
- 独立检测首请求 tick、回执、输入签名与投影。参考分支的空跑备选原为 3 ms，跨分支只核查共同的 6 ms 参考投影，0 ms 强制组与风险控制组额外核查备选投影。按动作重选后的姿态、伺服、驱动、仿真状态四种物理摘要必须与原生闭环一致。259 mm 动态工况第三次请求在第 1139 拍发出，1140 拍原因码 1 取消，计入拒绝，不视为提前采纳。仅当仿真最后三拍的请求尚在飞行中时，允许一条未读记录。
- [边界复测](harbor_confirm.py) 在看过新六路及换扰动结果后提出，只在过去 4 拍至少持包一次、且没有同时满足过去 16 拍持包超过 8 次和近期持包至少 3 次时允许原风险动作。控制判断不使用路线编号。选 242、246、248、250 mm 四个已知几何，改用 982111 至 982116 六个扰动序列，两份策略。每组实际运行 6 ms、0 ms 和冻结的 hbrisk 三个分支，额外条件按首次请求前的回执整场重选。额外规则只做离线分析。多个几何复用了同一扰动序列，按六个种子分别汇报。

## 重建仿真

使用 [Confluence 的本地环境与历史资产](CONFLUENCE.md)。本次为 WSL Ubuntu、Python 3.13、MuJoCo 4.0.1、ONNX Runtime 1.32.0、NumPy 2.4.2、CMake、Ninja 和 GCC。完整仿真依赖没有随展示仓库提供的 Accord 场景与时序、策略和元数据。建议在隔离副本中重建，各协议将锁定输入和二进制。原构建与复编结果必须具有相同散列才能作为同一批证据。命令会重写相应试验的归档。

```bash
set -e
export PYTHON=python PYTHONDONTWRITEBYTECODE=1 MUJOCO_GL=egl
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
bash tools/confluence_rt/build.sh /tmp/g1_confluence/combined
python -m tools.harbor_forced
python -m tools.harbor_risk
bash tools/harbor_plan/build.sh
python -m tools.harbor_eval paired --jobs 4
python -m tools.harbor_eval risk --jobs 6
python -m tools.harbor_eval replay --jobs 6
python -m tools.harbor_confirm --simulate
python -m tools.harbor_review
python -m tools.harbor_chart
```

其余独立构建的命令、工作目录和故障条件见 [双支撑](HARBOR_CONTACT.md)、[实时性](HARBOR_RT.md) 和 [主动停机](harbor_stop/README.md)。双支撑组与全身预测组的同名 68 组对照须一致。最后运行 `python -m tools.harbor_view` 从两份核验通过的归档生成离线网页。网页不向外部服务发送数据。
