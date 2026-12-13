"""Compose the verified G1 exhibition reel and five looping GIFs without a live simulator."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from io import BytesIO
from pathlib import Path

import numpy as np

FPS = 25
SIZE = (1280, 720)
BG, BAND, LINE = "#081624", "#102636", "#284556"
WHITE, MUTED, TEAL, AMBER = "#f1f6fc", "#99b6c7", "#51eed5", "#ffbe62"
# Times are in video frames. The clips are a fixed selection, not a general-purpose scorecard.
CHAPTERS = (
    ("stride", "平地直行", 150, (("stride", "flat_robust"),)),
    ("stairs", "连续上五级台阶", 155, (("stairs", "stairs_robust"),)),
    ("crossing", "跨越两道沟", 175, (("crossing", "gap_control"),)),
    ("training", "同一路线，三套策略", 175,
     (("original", "gap_initial"), ("control", "gap_control"), ("robust", "gap_robust"))),
    ("scan", "扫描缺测后，机器人会怎样？", 175, (("missing", "mask_0"), ("retained", "mask_1"))),
    ("scores", "训练后的独立复测", 120, ()),
)
INTRO = (
    ("感知增强 · 64 轮", "平地", "0.75 m/s"),
    ("感知增强 · 64 轮", "每级高 5 cm，踏深 34 cm", "0.65 m/s"),
    ("常规训练 · 64 轮", "沟宽 21 cm 和 25 cm", "0.80 m/s"),
)
PANEL = {
    "original": ("初始策略", "起点"),
    "control": ("常规训练", "64 轮"),
    "robust": ("感知增强", "64 轮"),
    "missing": ("缺测按深坑处理", "填入 −0.60 m"),
    "retained": ("沿用最近的有效高度", "40 ms 后归零"),
}


class Typeface:
    def __init__(self, path):
        self.data = {k: (path / n).read_bytes() for k, n in
                     (("b", "msyhbd.ttc"), ("r", "msyh.ttc"), ("m", "consolab.ttf"))}

    @lru_cache(None)
    def __call__(self, name, size):
        from PIL import ImageFont
        return ImageFont.truetype(BytesIO(self.data[name]), size)


def read_traces(source):
    info = json.loads((source / "index.json").read_bytes())
    if info["physics_hz"] != 500:
        raise ValueError("Unexpected sample rate")
    traces = {}
    for name, row in info["clips"].items():
        path = source / (name + ".npz")
        if hashlib.sha256(path.read_bytes()).hexdigest() != row["trace_sha256"]:
            raise ValueError(f"Modified pose trace {name}")
        with np.load(path, allow_pickle=False) as data:
            q, time, log = data["qpos"], data["time"], data["telemetry"]
        if (len(q) != len(log)+1 or q.shape[1] != 36 or len(log)/500 != row["seconds"]
                or not np.allclose(time, np.arange(len(q))/500, rtol=0, atol=1e-8)
                or not np.allclose(time[1:], log["t"], rtol=0, atol=1e-8)):
            raise ValueError(f"Pose and telemetry not aligned for {name}")
        traces[name] = (row, q)
    for _, _, count, shots in CHAPTERS:
        for label, name in shots:
            s = traces[name][0]
            if count != s["expected_s"] * FPS or (label != "missing" and s["seconds"] != s["expected_s"]):
                raise ValueError("Unexpected clip duration")
            if label == "missing" and (s["prior"]["fall"] != "1" or s["seconds"] != 3.772):
                raise ValueError("Unexpected terminal event")
    return traces


def sample(frame, length):
    """Mirror the renderer, holding only an observed terminal frame on early termination."""
    count = math.ceil((length-1) * FPS / 500)
    image_index = min(frame, count-1)
    tick = length-1 if image_index == count-1 else image_index * (500 // FPS)
    return image_index, tick


def status(meta, tick):
    if tick == round(meta["seconds"] * 500) and meta["prior"].get("fall") == "1":
        return f'{meta["seconds"]:.3f} s 跌倒 · 末帧保持', AMBER
    first = meta["wall_first_s"]
    if first is not None and tick >= round(first * 500):
        return f"首次触壁  {first:.3f} s", AMBER
    return "尚未触壁", TEAL


def compose(font, frames, traces, section, frame):
    from PIL import Image, ImageDraw
    name, title, total, shots = CHAPTERS[section]
    canvas = Image.new("RGB", SIZE, BG)
    draw = ImageDraw.Draw(canvas)
    def txt(x, y, value, size=22, color=WHITE, face="b", anchor="lm"):
        draw.text((x, y), value, fill=color, font=font(face, size), anchor=anchor)
    def rect(x, y, w, h, color):
        draw.rectangle((x, y, x+w-1, y+h-1), fill=color)
    def meter(x, y, w, frac, color=TEAL):
        rect(x, y, w, 4, LINE)
        n = round(w * min(1., max(0., frac)))
        if n:
            rect(x, y, n, 4, color)

    rect(28, 23, 5, 32, TEAL)
    txt(46, 40, "SUPERMIMIC", 26, WHITE, "m")
    txt(204, 40, "G1", 28, TEAL, "m")
    rect(266, 22, 2, 35, LINE)
    txt(298, 40, f"{section+1:02d}", 26, TEAL, "m")
    txt(350, 39, title, 31)
    txt(1250, 40, "MuJoCo   /   仿真回放   1×" if shots else "MuJoCo   /   仿真评估", 21, MUTED, "b", "rm")
    if not shots:
        txt(85, 146, "双沟测试中，常规训练组 25 场通过 8 场", 40)
        txt(86, 209, "两组训练从同一初始策略出发，各更新 64 轮。三套策略在相同的 30 个工况下复测。", 23, MUTED, "r")
        for x, value in ((88, "感知策略"), (398, "平地通过"), (633, "双沟通过"), (960, "双沟通过且无接触")):
            txt(x, 301, value, 21, MUTED)
        for i, (label, passed, clean) in enumerate((("初始策略", 6, 1), ("常规训练", 8, 2), ("感知增强", 6, 0))):
            y = 378 + i * 89
            rect(84, y-43, 1112, 1, LINE)
            txt(88, y, label, 28)
            txt(398, y, "5 / 5", 30, WHITE, "m")
            txt(633, y, f"{passed} / 25", 30, TEAL if i == 1 else WHITE, "m")
            meter(765, y-2, 129, passed/25)
            txt(960, y, f"{clean} / 25", 30, WHITE, "m")
        rect(0, 620, 1280, 100, BAND)
        txt(84, 668, "无接触指脚未碰沟壁或坑底。每组仅一个训练种子，结果尚未经过真机验证。", 22, AMBER)
        return canvas

    for panel, (label, key) in enumerate(shots):
        meta, qpos = traces[key]
        idx, tick = sample(frame, len(qpos))
        pos = qpos[tick]
        with Image.open(frames / label / f"{idx:04d}.jpg") as img:
            w, h = img.size
            if (w, h) != {1: (1280,560), 2: (636,422), 3: (422,414)}[len(shots)]:
                raise ValueError(f"Unexpected render size for {label}")
            left = panel * (w + (7 if len(shots) == 3 else 8))
            canvas.paste(img, (left, 80 if len(shots) == 1 else 136))

        if len(shots) == 1:
            policy, terrain, speed = INTRO[section]
            box = Image.new("RGBA", (1280, 560))
            inside = ImageDraw.Draw(box)
            inside.rounded_rectangle((24, 22, 316, 108), radius=10, fill=(6, 21, 33, 213))
            inside.text((43, 47), policy, font=font("b", 21), fill=TEAL, anchor="lm")
            inside.text((43, 82), terrain, font=font("b", 21), fill=WHITE, anchor="lm")
            canvas.paste(box, (0, 80), box)
            for x, caption, value in ((30, "速度指令", speed), (363, "前向位置", f"{pos[0]:.2f} m"),
                                      (682, "骨盆高度", f"{pos[2]:.2f} m"), (1000, "时间", f"{tick/500:.2f} s")):
                txt(x, 679, caption, 21, MUTED, "r")
                txt(x + 107, 680, value, 28, TEAL if x == 363 else WHITE, "m")
        else:
            rect(left, 80, w, 56, BAND)
            label_cn, kind = PANEL[label]
            txt(left+22, 108, label_cn, 24)
            txt(left+w-21, 108, kind, 21, MUTED, "r", "rm")
            text, color = status(meta, tick)
            txt(left+23, 595, f"{pos[0]:.2f} m", 26, WHITE, "m")
            txt(left+w-20, 594, text, 22, color, "b", "rm")
    if len(shots) > 1:
        rect(0, 637, 1280, 78, BAND)
        note = ("沟宽 21 / 25 cm   ·   扫描延迟 40 ms   ·   同一随机种子   ·   数值为前向位置"
                if name == "training" else "沟宽 23 / 27 cm   ·   同一初始策略与扰动   ·   配对试验 313   ·   数值为前向位置")
        txt(27, 677, note, 21, MUTED)
        txt(1247, 678, f"{tick/500:.2f} s", 28, WHITE, "m", "rm")
    meter(0, 716, 1280, (frame+1)/total)
    return canvas


def make_gif(ff, dest, clip):
    from PIL import Image
    name, start, count = clip
    filters = ("fps=10,scale=864:-2:flags=lanczos,split[a][b];"
               "[a]palettegen=max_colors=224:stats_mode=full[p];"
               "[b][p]paletteuse=dither=bayer:bayer_scale=3")
    subprocess.run([ff, "-nostdin", "-v", "error", "-threads", "2", "-ss", str(start/FPS),
                    "-t", str(count/FPS), "-i", str(dest/"g1.mp4"), "-filter_complex_threads", "2",
                    "-filter_complex", filters, "-loop", "0", str(dest/(name+".gif"))], check=True)
    with Image.open(dest / (name+".gif")) as gif:
        if gif.info.get("loop") != 0 or gif.n_frames != count*10//FPS:
            raise ValueError(f"Bad GIF length or loop flag for {name}")
    print(name, "GIF OK", flush=True)


def main(source, frames, output, font_dir):
    import imageio_ffmpeg as ffmpeg
    font = Typeface(font_dir)
    traces = read_traces(source)
    ff = ffmpeg.get_ffmpeg_exe()
    if output.exists():
        raise FileExistsError(f"Choose a new directory for the presentation: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        dest = Path(tmp)/"demo"
        dest.mkdir()
        cmd = [ff, "-v", "error", "-f", "rawvideo", "-pixel_format", "rgb24", "-s", "1280x720",
               "-r", str(FPS), "-i", "pipe:0", "-an", "-c:v", "libx264", "-pix_fmt", "yuv420p",
               "-preset", "fast", "-crf", "16", "-movflags", "+faststart", "-threads", "5", str(dest/"g1.mp4")]
        clips, count = [], 0
        with subprocess.Popen(cmd, stdin=subprocess.PIPE) as encoder:
            for section, (name, _, length, shots) in enumerate(CHAPTERS):
                if shots:
                    clips.append((name, count, length))
                for i in range(length):
                    img = compose(font, frames, traces, section, i)
                    encoder.stdin.write(img.tobytes())
                    if name == "crossing" and i == 50:
                        img.save(dest/"poster.jpg", quality=96, subsampling=0)
                count += length
                print(name, count, flush=True)
        if encoder.returncode or ffmpeg.count_frames_and_secs(str(dest/"g1.mp4"))[0] != count:
            raise RuntimeError("Incomplete encode")
        with ThreadPoolExecutor(max_workers=2) as pool:
            list(pool.map(lambda c: make_gif(ff, dest, c), clips))
        shutil.copyfile(Path(__file__).with_name("showcase.html"), dest/"index.html")
        dest.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("frames", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--fonts", type=Path, default=Path("C:/Windows/Fonts") if Path("C:/Windows/Fonts").exists()
                        else Path("/mnt/c/Windows/Fonts"))
    args = parser.parse_args()
    main(args.source, args.frames, args.output, args.fonts)
