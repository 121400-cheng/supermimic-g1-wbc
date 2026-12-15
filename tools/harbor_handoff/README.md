# 双支撑交接 · 复核与运行

[逐轮报告与反例](../../review/g1-harbor-handoff/README.md) · [时序图](../../review/g1-harbor-handoff/handoff.svg) · [原始 Harbor 接触实验](../HARBOR_CONTACT.md)

## 复核现有证据

在仓库根目录用 Python、NumPy 和 pytest 运行。Linux 原生测试需要 g++ 和 C++20。以下命令不启动模拟器，不覆盖已有结果。校验和导出入口只在文件不存在时创建，同名文件存在时检查内容一致性。

```bash
python -B -m tools.harbor_handoff.review
python -B -m tools.harbor_handoff.probe summary
python -B -m tools.harbor_expiry.review
python -B -m tools.harbor_handoff.export
python -B -m pytest -q tests/test_harbor_handoff.py tests/test_harbor_expiry.py
```

| 阶段 | 关键代码 | 证据与拒绝条件 |
|---|---|---|
| 冻结 | [protocol.py](protocol.py)、[probe.py](probe.py)、[第二轮协议](../harbor_expiry/plan.py) | 绑定父归档、模型、场景、扰动、策略和对照，拒绝重复工况及未经声明的分支 |
| 授权 | [grant.hpp](grant.hpp)、[到期恢复](../harbor_expiry/expiry.hpp) | 预测与控制使用不同的锁存条件。每个计划独立，复位、失权、时钟错位和异常值沿用原保护。新计划开始前清除上一计划状态 |
| 采集 | [run.py](run.py)、[第二轮采集](../harbor_expiry/run.py) | 先检查进程、共享内存、空闲时间和本机锁。任一批已有文件时拒绝重跑。原始日志临时存放，保存逐窗概率、负载标签、增益、实际动作位、时钟与物理摘要 |
| 审计 | [review.py](review.py)、[第二轮审计](../harbor_expiry/review.py) | 核验哈希和分组，逐拍独立重算票数与曲线。拒绝重叠窗口、提前安装、前缀不一致和同轨迹不同分数 |
| 汇总 | [export.py](export.py) | 从归档重建 CSV 和时序图，复用的 10 条基线不重复计数 |

首次许可的比对包括当拍控制器输入、截至前一拍的积分后输出、已批准的辅助值、已发行的请求与读取记录。第二轮还在首次恢复辅助前与持续复核分支比较同一前缀。保存了运行时计算的 SHA-256，归档只保留可独立复核的选定字段，无法单靠这些摘要还原全长状态。观测分支的第 j 个预测对应第 j+4 个积分后标签，目标在 10 ms 后。两个脚各自当前大于 60 N 且最近 7 拍至少 5 拍大于 60 N，才标为稳定双支撑。标签和整场结果只进入评分。

## 有历史缓存时的独立复演

需要 [Harbor 的 WSL 环境与本地历史资产](../HARBOR.md)。原生构建沿用固定的 619 条训练样本和两份预测网络。使用独立的验证副本或新的输出根，保留原始 Harbor 数据。以下为本轮运行顺序。受负载和编译环境影响，计时和二进制哈希可能不同。每个批次都先检查宿主机和 WSL；有其他仿真则等空闲后再运行。不要并行启动各批次。

```bash
export PYTHON=python PYTHONDONTWRITEBYTECODE=1 MUJOCO_GL=egl
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B -m tools.harbor_handoff.protocol
bash tools/harbor_handoff/build.sh
python -B -m tools.harbor_handoff.run failure1
```

按同一批次命令依次将最后一个参数替换为 `failure2`、`boundary`、`hold1` 至 `hold6`。每批两三个配对，内部逐场执行。主试验和补测互不覆盖。

```bash
python -B -m tools.harbor_handoff.review
python -B -m tools.harbor_handoff.probe freeze
python -B -m tools.harbor_handoff.probe jitter
python -B -m tools.harbor_handoff.probe early
python -B -m tools.harbor_handoff.probe summary
python -B -m tools.harbor_expiry.plan
bash tools/harbor_expiry/build.sh
python -B -m tools.harbor_expiry.run old1
```

依次用 `old2` 至 `old5`、`test1` 和 `test2` 替换最后一个参数。再执行上方复核命令。历史活动配对要求原生重放与早先的物理摘要一致。若重建后的前置试验已改变入组条件，停止沿用这个方案，不能把不同基线的分数拼接在一起。

本轮仅测固定时钟下的单次求解与辅助预测计算。10 ms 规划上限和 2 ms 控制周期不变，没有对调度抢占或全链路实时性作保证。外部座托与躯干限位不在本试验内，不能将此前夹具承重结果计入自主稳定性。
