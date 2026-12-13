# G1 训练成果与仿真回放

在生成展示包的电脑上，双击 `runs/g1_showcase/demo/index.html` 即可按章节播放。也可直接播放 [g1.mp4](../docs/media/g1.mp4)。视频为 1280 × 720、H.264、25 帧/秒、38 秒，带中文字幕，无音频。所有画面都是 MuJoCo 仿真。未连接 G1 或启动 DDS。

## 文件选择

| 用途 | 本机 `runs/g1_showcase/` 下的文件 | 内容 |
|---|---|---|
| 换电脑演示 | `G1-Showcase.zip`，48.4 MB | 完整解压后打开 `index.html`。页面、MP4、封面和 5 个循环 GIF 均可离线使用 |
| 留存本轮训练 | `G1-Training-Kit.zip`，588.1 MB | `demo/`、`models/`、`verified/`、重渲染脚本和说明 |
| 检查文件完整性 | `SHA256SUMS` | 两个 ZIP 的指纹，另有[本次复核记录](../review/g1-showcase.json) |

大文件留在被 Git 忽略的 `runs/` 下。单独复制源码或克隆仓库不会带上这两份压缩包。请把完整包和校验值一起备份。原有 `results/`、训练目录和默认策略均保留。

## 38 秒里能看到什么

| 起点 | 片段 | 复核结果 |
|---|---|---|
| 0 秒 | 平地直行（本机 `runs/g1_showcase/demo/stride.gif`） | 感知增强组，速度指令 0.75 m/s，第 6 秒前向位置 4.44 m |
| 6 秒 | 连续上楼（本机 `runs/g1_showcase/demo/stairs.gif`） | 每级 5 cm，共五级，踏深 34 cm，无附加延迟。双脚先后在平台稳定承重 |
| 12.2 秒 | 连续跨沟（本机 `runs/g1_showcase/demo/crossing.gif`） | 常规训练组，21 cm 与 25 cm 两道沟，扫描延迟 40 ms，有缺测与遮挡。本次达标且脚未碰壁或触底 |
| 19.2 秒 | 三套策略同场（本机 `runs/g1_showcase/demo/training.gif`） | 初始策略、感知增强组首次脚碰壁分别为 3.900 秒、4.076 秒。中间一栏是上一章同一轨迹的另一机位 |
| 26.2 秒 | 扫描缺测对照（本机 `runs/g1_showcase/demo/scan.gif`） | 独立的第 313 对试验。左侧按深坑填充，3.772 秒触发高度跌倒判定后保持末帧。右侧保留 40 ms 内有效值，过期归零，完成 7 秒 |
| 33.2 秒 | 90 场训练后复测 | 每套策略平地 5 场、双沟 25 场。初始、常规、增强组的双沟达标数依次为 6、8、6，达标且无接触数为 1、2、0 |

**展示选用具体个案。** 两组均从同一个起点训练 64 轮，每组采样 196,608 条转移，每组只有一个训练种子。[训练对照](PERCEPTION_TRAINING.md)中的双沟评估关闭了跨沟提速。缺测对照来自[另一组 250 对压力测试](NEXT.md)，启用了同一套跨沟辅助，改变的因素包含首包到达前的填充值。两组分母须分开。台阶也按[独立判据](STAIRS.md)计分。

## 如何使用留存的策略

解压完整包，从解压根目录运行。校验仅需 Python 3.10+。推理需要本地已有的 NumPy 和 ONNX Runtime，默认使用 CPU。

```bash
python models/policy.py --verify
python models/policy.py
python models/policy.py --model control --input observation.npy
```

第二条按相同的合成观测比较三种策略。第三条用于自备的 `float32[1,997]` 观测。输入顺序见[模型说明](../tools/G1_PACKAGE.md)。输出为 29 维原始动作，入口不连接电机。常规训练与感知增强目录各有第 16、32、48、64 轮 actor 和最终 critic，另有初始 actor、三份 ONNX、训练参数、逐轮更新记录和评估结果。原训练未保存优化器和完整随机状态，不能从对应训练步精确续训。

## 轨迹如何复核

1. [回放程序](../tools/showcase_replay.py)核对固定评估集、场景和权重摘要。C++ `--pose-log` 以 500 Hz 记录初态及每步后的 `time + qpos`，每行 37 个小端双精度数。机器人有浮动基座的 3 维位置、4 维四元数和 29 个关节位置。七次重跑生成的控制 CSV 与各自原日志的 SHA-256 一致。原 CSV 未记录全部关节角，新增位姿来自确定性重跑。
2. `verified/index.json` 保存模型、场景、轨迹与原日志的摘要。每份 NPZ 含 `time`、`qpos` 和结构化 `telemetry`。第 0 个位姿是初态，第 k 个位姿对应第 k−1 条遥测。复核程序检查时间、浮动基座、四元数、末端状态、触壁时刻和台阶支撑。
3. [渲染程序](../tools/showcase_render.py)对记录的姿态执行 `mj_forward`，按 25 帧/秒取样并保留末帧。地面标线、灯光、相机和背景只用于显示。每个时间点的姿态都来自物理仿真。GIF 为 864 × 486、每秒 10 帧，每帧 100 ms，循环播放。
4. [发布复核](../tools/audit_showcase.py)对照两个压缩包的全部成员，核对全部 950 帧视频的解码结果和五段 GIF 共 332 帧的时间顺序。将两种输出降采样到 216 × 122，逐帧计算 RGB 平均绝对差，拒绝单帧误差达到 9/255 的版本。该检查用于捕捉明显的错位、损坏和串场。

## 从现有实验重新生成

已有完整包时可按照包内 `README.md` 直接重新渲染。在本项目从原始训练与控制日志重建时，需先具备[两组短训和评估](PERCEPTION_TRAINING.md)、[固定千场与 90 场复测](NEXT.md)、[台阶首轮](STAIRS.md)的本地结果。下列命令在 WSL 仓库根目录执行。请使用项目原训练环境、MuJoCo 4.0.1、可用的 EGL、Pillow、imageio-ffmpeg 及 Windows 的微软雅黑与 Consolas。`SM` 指安装了训练环境的项目目录。

```bash
source "$SM/.venv/bin/activate"
export PYTHONPATH="$PWD:$PYTHONPATH" MUJOCO_GL=egl OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
build=$(mktemp -d)
out=$(mktemp -d runs/g1-showcase-XXXXXXXX)
frames=$(mktemp -d)
bash cpp_deploy/build_sil.sh "$build"
python -m tools.package_g1_models --output-dir "$out/models" \
  --initial-actor "$SM/logs/SuperMimic-MaxCoord-G1/perceptive_g1/actor_perceptive.pt"
python -m tools.showcase_replay --build "$build" --stairs runs/stairs_1213/development --out "$out/verified"
python -m tools.showcase_render "$out/verified" "$frames" --jobs 3
python -m tools.showcase_media "$out/verified" "$frames" "$out/demo"
python -m tools.package_showcase --root "$out"
python -m tools.audit_showcase --root "$out" --save "$out/audit.json"
```

核验本次原有压缩包和源文件，可直接在仓库根运行 `python -B -m tools.package_showcase --check`。重新生成压缩包的时间戳、编码器版本及渲染环境可能改变文件哈希。应同时核对轨迹与逐场结果。展示脚本和字幕绑定此次实验，换一组模型或评估数据后需重新生成分数和说明。

## 接下来优先解决的两件事

- [台阶专项](STAIRS.md)共 384 场，含重复校准。首轮 5 cm 完成 10/12，8 cm 降为 1/12。8 cm 留出组将目标姿高从 0.73 m 降到 0.64 m，零延迟从 1/12 提升到 6/12，加入 16 ms 后均为 0/12。后续训练需分开检查首步承重、另一只脚跟进和登顶，在不同起点与延迟下评估。扫描降姿实验未替换原默认策略。
- [SDK2 内存闭环](SDK2_LOOP.md)已覆盖 934 和 997 两套输入，各比较 533 拍。两路共用同一次推理，经官方消息转换和直接执行的模拟电机位姿逐拍一致。实际传输时序、CDR、目标固件、机身负载与制动仍待实测。
