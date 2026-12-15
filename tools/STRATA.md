# G1 Strata 复现与验证

[工程报告](../cpp_deploy/STRATA.md) · [交互复盘](../review/g1-strata/index.html) · [风险模型](STRATA_ADAPT.md) · [仿真台架](STRATA_DRIVE.md) · [有源接管](strata_hold/README.md)

## 直接查看或复演

仓库内打开 `review/g1-strata/index.html`，同目录保留动图和数据。外部分发可完整解压本机 `runs/g1_strata/G1-Strata-Review.zip`。页面包含 800 场评分、逐场配对、独立驱动台架、接管与补充实验。页面离线工作，无需服务器。

独立重演使用本机 `runs/g1_strata/G1-Strata-SIL.zip`，无需原仓库或训练记录。依赖 x86-64 Linux、Python 3.11+、CMake 3.20+、Ninja、支持 C++20 的 g++、MuJoCo 4.0.1 和 ONNX Runtime 1.32.0。WSL 请解压到 Linux 文件系统。两个 ZIP 和旁边的 SHA-256 文件保留在本地生成目录。GitHub Desktop 默认不会加入被忽略的 `runs/`。

```bash
cd runs/g1_strata
sha256sum -c G1-Strata-Review.zip.sha256
sha256sum -c G1-Strata-SIL.zip.sha256
work=$(mktemp -d)
unzip -q G1-Strata-SIL.zip -d "$work"
(cd "$work" && python3 run_sil.py --output "$work/results")
```

独立包选取 S1 的 218 和 239 mm 标称回归、255 mm 压力条件，各运行 Landing、Adapt、Phase、Body、Receive、Coupled、Strata。原版与带探针版分别重演 105 份文件，共 210 份与主试验记录逐字节一致，保留了 7 条跌倒轨迹。原控制器动态库哈希一致，重建的仿真可执行程序哈希有差异。该包验证输出及控制授权，不能替代全矩阵。补充试验仅在下方完整工作流中运行。

## 全矩阵与研究分支

在仓库根目录，使用原 Linux 或 WSL 环境。全量复算依赖历史 `runs/` 中的 Relay 双策略、盲行回退策略、Cadence 状态、推理时序、Foresight 至 Tempo 的场景和日志，以及相应的历史评估报告。需要项目原有 Python 依赖、NumPy、pytest、MuJoCo、ONNX Runtime、C++ 工具链。动图另需 Pillow、可用的 EGL 和中文字体。若只有 Git 工作区，优先用上面的离线资料。重做试验应先保留已冻结的历史记录和原始哈希。

```bash
export PYTHON=python MUJOCO_GL=egl PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

# 风险估计与接收器标定。Relay 策略、回退策略和已有预测器保持冻结。
python -B -m tools.strata_adapt
python -B -m tools.strata_drive

# 临时构建目录默认为 /tmp/g1_strata_sil
bash tools/strata_rt/build.sh
python -B -m tools.eval_strata --jobs 12
python -B -m tools.eval_strata --jobs 12 --verify

# 从原生日志重建主对照、风险外验、实际姿态与整足扫掠
python -B -m tools.strata_contact
python -B -m tools.strata_adapt_external
python -B -m tools.strata_geometry

# 以独立临时构建试验到包条件、时间重拟合和变化幅度
python -B -m tools.strata_arrival
python -B -m tools.strata_confirm
python -B -m tools.strata_retime
python -B -m tools.strata_sync
python -B -m tools.strata_slew
python -B -m tools.strata_hold
```

[构建入口](strata_rt/CMakeLists.txt)复用 Tempo 的原生仿真，生成器仅修改临时构建目录。[主矩阵](eval_strata.py)封存模型、源码、工况与二进制摘要，按控制器和种子保存进度。复核模式在临时目录重新运行原生程序，检查轨迹、诊断、位姿、驱动和伺服日志，再生成 `runs/g1_strata/audit.json`。不得把改过参数的输出拼入已冻结矩阵。

| 新路线链路 | 传感 / 执行 / 抖动，ms | 动态执行器 | 推理耗时回放 |
|---|---|---|---|
| primary | 8 / 8 / 0 | 关 | 关 |
| jitter | 8 / 8 / 4 | 关 | 关 |
| dynamic | 8 / 8 / 0 | 开 | 关 |
| both | 8 / 8 / 0 | 开 | 开 |
| stress | 8 / 12 / 4 | 开 | 开 |

发送侧采用 8 ms 执行预算。收包侧通过序号关联当前安装包的相位和轨迹元数据。此处的标称链路仍有原组合场景的其他扰动。实际设备的驱动固件是否提供同等信息尚未确认。

## 动图、报告与测试

动图使用事后选出的两场反例。脚本保护已存在的 GIF 和清单。下方默认保留仓库中已有的动图。若需另行渲染，可用 `--output` 指向新的空目录，字体路径默认为 `/mnt/c/Windows/Fonts`。

```bash
if [ ! -e review/g1-strata/comparison.gif ] && [ ! -e review/g1-strata/demo.json ]; then
  python -B -m tools.strata_demo \
    --match gap229_offset112_v80_primary s1 \
    --match gap255_offset89_v79_dynamic s1
fi
python -B -m tools.strata_review
python -B -m tools.archive_strata
STRATA_HOLD_REPLAY=1 python -B -m pytest -q -p no:cacheprovider tests/test_*strata*.py
```

[展示包生成器](strata_review.py)核对主矩阵与原生复演、关键代码摘要、配对统计、附加试验覆盖和动图来源。若展示包重新生成，独立台架的主机耗时可能导致文件哈希变化。每次分发都要带上该次生成的校验文件。原生复演与离线报告的测试分开，前者需要原始资产，后者可直接读取仓库内的评分与复盘材料。
