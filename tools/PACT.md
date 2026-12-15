# G1 Pact · 复现与证据说明

[工程结果](../cpp_deploy/PACT.md) · [离线复盘](../review/g1-pact/index.html) · [逐场评分](../review/g1-pact/scores.csv) · [模型和门槛](../review/g1-pact/summary.json)

## 先选择复现范围

1. 直接查看时打开 `review/g1-pact/index.html`。保留同一目录的 GIF、CSV 和 JSON 即可离线使用。页面中的“新路线”分母为 50，切换到单一时延工况后为 10。可按新增跌倒、避免跌倒、新增通过和丢失通过筛选。
2. 只有仓库时可执行下方报告测试。它会重算配对统计、筛选门槛、离线网页并检查明细及渲染结果。未携带大体积原始日志的检出目录无法重新仿真全量实验。
3. 本机 `runs/g1_pact/G1-Pact-SIL.zip` 提供三个 s1 工况，各八个控制器。按包内 README 在 Linux 或 WSL 的新目录解压并运行 `python3 run_sil.py --output ~/pact-results`。该包只验证所选 24 条轨迹，不覆盖整个试验矩阵。
4. 完整重跑还需项目原始 `runs/`、历史模型及环境。主试验仅使用两个冻结策略，未重训运动策略。风险代价使用旧 Strata 轨迹拟合，收发参数通过历史台架试验选择。不得把新路线成绩计入训练集后仍称作本轮留出结果。

## 依赖和顺序

在仓库根目录进入已有的 Linux / WSL 项目虚拟环境。本机验证用 Python 3.13.18、NumPy 2.4.2、MuJoCo 4.0.1 和 ONNX Runtime 1.32.0。原生部分使用 CMake、Ninja 和支持 C++20 的 g++。Python 端需要项目数值库、pytest，动图另需 EGL、字体和编码工具。全量构建依赖 [Strata](STRATA.md) 的历史矩阵、审计、时序、场景和模型，以及更早的接管初态。建议在保留原始记录的独立副本中复验。哈希不一致时，应核查代码、工具链或数据来源。

```bash
export PYTHON=python MUJOCO_GL=egl PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B -m tools.pact_risk
python -B -m tools.pact_drive
bash tools/pact_rt/build.sh
python -B -m tools.eval_pact --jobs 12
python -B -m tools.eval_pact --jobs 12 --verify
python -B -m tools.pact_contact
python -B -m tools.pact_geometry
python -B -m tools.pact_bearing
python -B -m tools.pact_risk_external
python -B -m tools.pact_loss
python -B -m tools.pact_factor
python -B -m tools.pact_interaction
python -B -m tools.pact_release
python -B -m tools.pact_challenge
python -B -m tools.pact_hold
```

[主试验](eval_pact.py) 默认在 `/tmp/g1_pact_sil` 独立编译，在 `runs/g1_pact/eval` 记录矩阵、分组和逐拍文件。可以降低 `--jobs` 以节省内存。常规模式可接续已核验的组，`--verify` 在临时目录重新运行并比对，不会给分母增加样本。各项追加试验分别编译临时变体，要求原有对照的结果和物理日志摘要仍一致，并要求两次重跑匹配。

### 动图与打包

[动图脚本](pact_demo.py) 读取完整姿态，在 MuJoCo 中复演相同物理时钟。示例为事后选取的反例。已有动图和 `demo.json` 时直接使用。如需重做，使用新的输出目录，核验后再替换对应文件。默认字体目录为 `/mnt/c/Windows/Fonts`。

```bash
LP_NUM_THREADS=2 python -B -m tools.pact_demo \
  --match gap227_offset-103_v81_primary s1 \
  --match gap227_offset-103_v81_dynamic s1
python -B -m tools.pact_review
python -B -m tools.archive_pact
python -B -m pytest -q -rs -p no:cacheprovider tests/test_*pact*.py
```

[复盘构建](pact_review.py) 先核验源文件、审计、分母和全部证据文件，再生成 CSV、清单、网页和 `runs/g1_pact/G1-Pact-Review.zip`。独立仿真包由 [归档脚本](archive_pact.py) 生成。两个 ZIP 都有同目录的 SHA-256 文件。`runs/` 默认不进入版本库，GitHub Desktop 中可追踪的展示材料保存在 `review/g1-pact/`。台架微基准等环境相关记录可能改变归档哈希。

### 核验层次

- [主试验测试](../tests/test_pact.py) 对左右腿分别建立 43 阶稠密 KKT 方程，逐步核对 C++ 投影解、摆脚高度增量、骨盆位移和法向反力增量峰值。另验时间戳、安装授权、遮挡窗口、承重判据和离线包的篡改检测。
- [足底几何](pact_geometry.py) 与 [支撑核验](pact_bearing.py) 只读仿真记录。前者用首次共同时间窗，后者含后续计划，两种分母不可混用。
- [收发台架](PACT_DRIVE.md)、[风险拟合](PACT_RISK.md) 和 [接管说明](pact_hold/README.md) 分别列出训练来源、独立重算方法和失效边界。接管的额外物理全重跑用 `PACT_HOLD_REPLAY=1 python -B -m pytest -q tests/test_pact_hold.py`。
- [姿态与动力学分解](pact_factor.py)、[收发交叉试验](pact_interaction.py) 和 [承重切换](pact_release.py) 复用本轮条件。[历史核查](pact_challenge.py)再用相同的切换实现覆盖 26 个回归和 4 个非沟条件，复用主试验基准并抽查重跑。它们用于定位机制，不增加独立路线数。
