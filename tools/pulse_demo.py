"""Render paired, hash-verified Pulse trials, including one gain and one regression."""

from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import json
import numpy as np
import imageio_ffmpeg
from PIL import Image, ImageDraw
from tools import eval_pulse as ep
from tools.showcase_render import mj, camera, decorate, set_design, stage
from tools.showcase_media import Typeface

OUT = Path("docs/media/stages")
FPS = 20
W, H = 504, 352
SUITE = "gap246_offset99_v82_"


def shots(model, gaps, tracks, folder, font, label, offset):
    data = mj.MjData(model)
    opts = mj.MjvOption()
    opts.geomgroup[3:] = 0
    opts.sitegroup[:] = 0
    props = stage("gap", gaps)
    colors = ("#efbc75", "#71eaca")
    white = "#f1f9f8"
    total = max(v["ticks"] for v, q in tracks)
    cache = {}
    with mj.Renderer(model, height=H, width=W, max_geom=1600) as renderer:
        for step in range(0, total + 600, 500 // FPS):
            tick = min(step, total)
            img = Image.new("RGB", (1040, 512), "#0f2734")
            draw = ImageDraw.Draw(img)

            def txt(x, y, s, size=17, color=white, weight="r"):
                draw.text((x, y), s, font=font(weight, size), fill=color)

            txt(14, 10, "G1  /  PULSE     双沟对照", 23, white, "b")
            txt(314, 14, label, 18, "#9ce5d9", "b")
            txt(811, 14, "S1    ·    0.82 m/s    ·    SIL", 17, "#c0d6dd")
            for j, (v, q) in enumerate(tracks):
                x = 12 + j * (W + 8)
                i = min(v["ticks"], tick)
                end = i == v["ticks"]
                draw.rectangle((x, 53, x + W - 1, 471), fill="#1c3b49")
                txt(
                    x + 12,
                    58,
                    ("仅等待  6 ms", "联合补偿  6 ms")[j],
                    17,
                    colors[j],
                    "b",
                )
                txt(x + 322, 59, f"前进   {q[i, 0] - q[0, 0]:.2f} m")
                if j not in cache:
                    data.qpos[:] = q[i]
                    mj.mj_forward(model, data)
                    xy = q[max(0, i - 60) : i + 61, :2].mean(0)
                    cam = camera("pair", "", i / 500, *xy)
                    cam.elevation = -14
                    cam.distance = 3.12
                    cam.lookat[2] = 0.635 + 0.52 * min(0.0, q[i, 2] - 0.69)
                    renderer.update_scene(data, camera=cam, scene_option=opts)
                    for flag in (mj.mjtRndFlag.mjRND_SHADOW, mj.mjtRndFlag.mjRND_FOG):
                        renderer.scene.flags[flag] = 1
                    decorate(renderer.scene, props)
                    shot = Image.fromarray(renderer.render())
                    if end:
                        cache[j] = shot
                else:
                    shot = cache[j]
                img.paste(shot, (x, 89))
                txt(x + 13, 446, f"{i / 500:.2f} s   /   骨盆高度  {q[i, 2]:.2f} m", 15)
                if end:
                    txt(
                        x + 317,
                        444,
                        "通过   ·   定格" if v["passed"] else "跌倒   ·   定格",
                        17,
                        colors[j] if v["passed"] else "#ffab9b",
                        "b",
                    )
                draw.rectangle(
                    (x, 470, x + int((W - 1) * i / total), 472), fill=colors[j]
                )
            txt(
                13,
                480,
                "沟宽 246 / 286 mm    ·    同一策略与地形    ·    MuJoCo 500 Hz 物理回放",
                16,
                "#bfdbdf",
            )
            txt(801, 480, "事后选例   /   非实机", 16, "#bfdbdf")
            img.save(folder / f"{offset:04}.png", compress_level=1)
            offset += 1
    return offset


def run():
    report = json.loads((ep.REVIEW / "routes.json").read_bytes())
    cfg = report["protocol"]
    ep.check(ep.RUNNER / "g1_pulse_sim", cfg["native"])
    schedule = ep.ev.pv.old.timings()
    font = Typeface(Path("/mnt/c/Windows/Fonts"))
    proofs = []
    with TemporaryDirectory(dir="/dev/shm") as tmp:
        root = Path(tmp)
        ep.prepare(root)
        frames = root / "frames"
        frames.mkdir()
        length = 0
        for group, name in (
            ("dynamic", "01   动态驱动   /   新增通过"),
            ("jitter", "02   链路抖动   /   新增跌倒"),
        ):
            c = next(v for v in cfg["cases"] if v["case"] == SUITE + group)
            scene = root / (c["course"] + ".mjb")
            if not scene.exists():
                ep.ev.pv.old.relay.prior.step.new_scene(scene, c)
            info = cfg["scenes"][c["course"]]
            ep.check(scene, info["sha256"])
            tracks = []
            for actor in ("defer_s1", "pulse_s1"):
                (root / actor).mkdir(exist_ok=True)
                v = ep.ev.sim.execute(root, root, actor, c, schedule, cfg["scenes"])
                old = next(
                    x
                    for x in report["rows"]
                    if x["case"] == c["case"] and x["actor"] == actor
                )
                ep.require(
                    all(v[h] == old[h] for h in ep.PHYSICAL), "unmatched trajectory"
                )
                q = np.fromfile(root / v["pose"], "<f8").reshape(-1, 37)[:, 1:]
                tracks.append((v, q))
                proofs.append(
                    {
                        k: v[k]
                        for k in (
                            "case",
                            "actor",
                            "ticks",
                            "passed",
                            "fall",
                            *ep.PHYSICAL,
                        )
                    }
                )
            model = mj.MjModel.from_binary_path(str(scene))
            set_design(model)
            model.vis.quality.shadowsize = 1024
            model.vis.global_.offwidth = max(W, model.vis.global_.offwidth)
            model.vis.global_.offheight = max(H, model.vis.global_.offheight)
            length = shots(model, info["gaps_m"], tracks, frames, font, name, length)
            print(group, length, flush=True)
        ff = [
            imageio_ffmpeg.get_ffmpeg_exe(),
            "-loglevel",
            "error",
            "-threads",
            "3",
            "-framerate",
            str(FPS),
            "-i",
            str(frames / "%04d.png"),
        ]
        subprocess.run(
            ff
            + [
                "-c:v",
                "libx264",
                "-crf",
                "20",
                "-movflags",
                "+faststart",
                "-pix_fmt",
                "yuv420p",
                str(root / "pulse.mp4"),
            ],
            check=True,
        )
        filters = "fps=10,scale=884:-2:flags=lanczos,split[a][b];[a]palettegen=max_colors=192[p];[b][p]paletteuse=dither=bayer:bayer_scale=5"
        subprocess.run(
            ff
            + [
                "-filter_complex_threads",
                "2",
                "-filter_complex",
                filters,
                "-loop",
                "0",
                str(root / "pulse.gif"),
            ],
            check=True,
        )
        OUT.mkdir(exist_ok=True, parents=True)
        for f in ("pulse.mp4", "pulse.gif"):
            (OUT / f).write_bytes((root / f).read_bytes())
        ep.write_json(
            OUT / "pulse.json",
            dict(
                fps=FPS,
                frames=length,
                episodes=proofs,
                media={f: ep.sha(OUT / f) for f in ("pulse.mp4", "pulse.gif")},
            ),
        )


if __name__ == "__main__":
    run()
