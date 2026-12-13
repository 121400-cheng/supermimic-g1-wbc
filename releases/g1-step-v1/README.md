# G1 Step v1 · 步态预测与落点修正

- `G1-Step.zip` 含六个 ONNX 模型、两个可恢复的相位网络断点、逐场成绩、交互复盘、MP4 与 GIF。解压后运行 `python smoke.py --verify` 校验内部文件。安装 NumPy、ONNX Runtime 后执行 `python smoke.py` 检查六个模型的输出。
- `G1-Step-Showcase.zip` 仅含展示内容。解压后打开 `index.html`，可切换视频片段、比较三套策略、按时间查看双脚位置，无需 Python。
- 单独下载 `G1-Step-Replay.html` 可以直接在浏览器打开 90 场新路线复盘。

主试验 330 场，另有 48 场感知退化验证。新双沟每组 20 场，原策略、抬脚组、落点组分别通过 9、15、11 场，其中无碰通过 6、0、2 场。保留原默认策略。全部试验均为软件在环，尚无目标机器人实测。

[工程报告](https://github.com/121400-cheng/supermimic-g1-wbc/blob/main/cpp_deploy/STEP.md) · [试验数据](https://github.com/121400-cheng/supermimic-g1-wbc/tree/main/review/g1-step) · [Git LFS 备份](https://github.com/121400-cheng/supermimic-g1-wbc/blob/main/releases/g1-step-v1/G1-Step.zip)

模型包 SHA-256

`584c0f1a3388df43c7ee5e397fd4037f7f434673bebca60a0ddfd0dc1b214b55`
