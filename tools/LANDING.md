# G1 Landing 复验指南

[研究结论](../cpp_deploy/LANDING.md) · [离线对照](../review/g1-landing/index.html) · [预测训练](LANDING_PRED.md) · [执行器](LANDING_DRIVE.md) · [接管](landing_hold/README.md)

## 直接复盘

用浏览器打开 `review/g1-landing/index.html` 或解压 `runs/g1_landing/G1-Landing-Review.zip` 后双击页面。页面内嵌分组、配对与承重数据，动图和导出文件放在同一目录。支持按参考工况筛选新通过、新失败和新增跌倒，以及按整条路线剔除后复算变化。承重页提供两种对齐方式和三个观察时距。

在 GitHub Desktop 提交时保留源码、测试、工程文档、README、换行配置及 `review/g1-landing/`。独立包和原生逐拍记录在现有忽略目录 `runs/` 下，本地压缩包及其同名校验文件可单独分发。

## 不依赖原仓库的双场复现

面向 x86-64 Linux 或 WSL。环境需要 Python 3.11 及以上、CMake 3.20 及以上、Ninja、支持 C++20 的 g++、MuJoCo 4.0.1、ONNX Runtime 1.32.0。解压到 Linux 文件系统，使用新建输出目录。

```bash
cd runs/g1_landing
sha256sum -c G1-Landing-Review.zip.sha256 G1-Landing-SIL.zip.sha256
unzip G1-Landing-SIL.zip -d ~/g1-landing-sil
cd ~/g1-landing-sil
python3 run_sil.py --output ~/landing-results
```

样本固定为上轮两次跌倒，首沟 226 mm、偏移 −123 mm、策略 s2，以及首沟 244 mm、偏移 +104 mm、策略 s1。两场都使用动态执行器和推理排队。每场比较 Short、Lite、Gate、Rescue、Balance、Landing 六臂。模型和场景有相同字节的部分使用无损差分存储，重建后逐一检查 SHA-256。浮点环境、CPU 和编译器变化可能影响逐字节复现。

## 完整研究环境

需要 [Anchor 上游存档](ANCHOR.md)，包括本机未提交的 Foresight、Cadence、Relay、Lead、Anchor 控制记录、场景、模型及推理时序。独立包仅含上述两个场景的复现材料。在仓库根目录激活项目 Linux 虚拟环境。研究代码在构建目录操作临时生成的 C++ 头文件，保留原部署库和既有方案。

```bash
export PYTHON=python MUJOCO_GL=egl PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B -m tools.landing_pred
bash tools/landing_rt/build.sh
python -B -m tools.eval_landing --jobs 10
python -B -m tools.eval_landing --verify --jobs 12
python -B -m tools.landing_contact
python -B -m tools.landing_choice
python -B -m tools.landing_phase
```

- 主程序位于 `/tmp/g1_landing_sil/anchor/runner/g1_landing_sim`。600 场按臂和策略分批保存，复跑比较整份记录与五种原生日志。40 组跨版本对照另比较物理、姿态、伺服、驱动四种记录，诊断表因新增遥测列单独处理。
- `landing_contact` 从原始收发记录核对包序号，按承重及策略时刻分开对齐。只把同一纠偏包第一次安装计为一次接收。重复保持时长单独累计。计划激活、最大前馈、单关节实际命令和姿态分歧可以发生在不同拍。
- `landing_choice` 复用主矩阵的固定模型，另行编译精简分支。新路线与旧问题回归分开评分。两个回放目录独立，避免模拟器因同名输出拒绝启动。
- `landing_phase` 比较仅首次与仅后续补偿。按实际获准启动的修正计数，未通过确认的预警不消耗次数。第一次切换前的全部姿态必须逐字节相同。
- [版本记录](../review/g1-landing/revision.json)保留初始与修订摘要。最初跨版本统计误计了未运行的 Confirm。修订将 46 改为 40，额外六条从未作为有效样本。原始清单及报告保存在本机 `runs/g1_landing/initial`。主矩阵全量再验证，原生结果和重新生成的动图未变。

下列命令独立测量台架和接管。台架程序会更新机器计时，请在独立工作副本重测。时间值不宜作为逐字节一致的判据。接管与动画示例写入新目录，避免覆盖归档。动画默认使用 `/mnt/c/Windows/Fonts`，可通过 `--fonts` 更改。

```bash
python -B -m tools.landing_drive
python -B -m tools.landing_hold --out /tmp/landing-hold.json
python -B -m tools.landing_recover --out /tmp/landing-reverse.json
python -B -m tools.landing_demo --output /tmp/landing-demo
```

用仓库归档的同一版本报告及完整原始记录执行打包。

```bash
python -B -m tools.landing_review
python -B -m tools.archive_landing
python -B -m pytest -q -p no:cacheprovider tests/test_*landing*.py
LANDING_HOLD_REPLAY=1 python -B -m pytest -q -p no:cacheprovider tests/test_landing_hold.py::test_full_replay
```

最后一条会重新执行 180 场接管仿真，依赖历史盲行网络、场景与策略。原生 C++ 回归可使用先前已构建的 `ctest --test-dir /tmp/g1_rebound_sil --output-on-failure`。新试验更改源码或模型时，保留现有清单，使用独立工作副本，避免旧日志和新控制器混合。
