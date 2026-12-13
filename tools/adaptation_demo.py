"""Two matched G1 SIL replays. Show both directions of the outcome reversal."""
import argparse
import json
from pathlib import Path
import subprocess
import tempfile

import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw

from tools.archive_adaptation import MATRIX
from tools.eval_adaptation import PINNED, matrix
from tools.eval_ascent import check, dump, score
from tools.showcase_media import BG, BAND, WHITE, TEAL, AMBER, MUTED, Typeface
from tools.showcase_render import mj, camera, set_design, decorate, stage, digest

ACTORS = ("base_s1", "control_s1", "robust_s1")
LABELS = ("训练起点", "标称续训  ·  64 轮", "扰动续训  ·  64 轮")
CASES = ("h8_x89_w32_v61_combined", "h8_x89_w32_v61_clean")
TITLES = ("组合扰动   /   采样与执行各 8 ms，回差 2 mrad，摩擦 0.25%，响应 4 ms",
          "标称仿真   /   无附加时延、回差、摩擦或响应滞后")
W, H, FPS = 422, 382, 20


def poses(root, build, tmp, case):
    check(root/"matrix.json", MATRIX)
    doc = json.loads((root/"matrix.json").read_bytes())
    ref = json.loads((root/"summary.json").read_bytes())
    c, = (c for c in matrix() if c["case"] == case)
    scene = root/(c["course"]+".mjb")
    check(scene, doc["scenes"][c["course"]]["sha256"])
    for key in ("g1_cpp_sim", "libg1_controller.so"):
        check(build/key, PINNED[key])
    tracks = []
    for actor in ACTORS:
        row, = (r for r in ref["episodes"] if (r["actor"],r["case"]) == (actor,case))
        model = ref["models"][actor]
        policy, meta = root/model["relative_path"], root/actor/"meta.txt"
        check(policy, model["sha256"])
        check(meta, model["meta_sha256"])
        trace, log, servo = (tmp/(actor+"_"+case+ext) for ext in (".bin", ".csv", ".json"))
        cmd = [build/"g1_cpp_sim", scene, policy, meta, str(c["duration_s"]),
               str(c["speed_cm_s"]/100), "0", "0", "0.73", log, *c["flags"],
               "--servo-report", servo, "--pose-log", trace]
        subprocess.run(cmd, check=True)
        check(log, row["csv_sha256"])
        check(servo, row["servo_sha256"])
        data = np.fromfile(trace, dtype="<f8").reshape(-1,37)
        if (len(data) != row["ticks"]+1 or not np.isfinite(data).all()
                or not np.allclose(data[:,0], np.arange(len(data))/500, rtol=0, atol=1e-8)
                or any(row[k] != v for k,v in score(log,c,[]).items())):
            raise ValueError("Pose, score or clock mismatch")
        tracks.append((row, data[:,1:]))
    return scene, tracks


def status(row, tick):
    if tick == row["ticks"]:
        if row["passed"]:
            return "通过五级台阶", TEAL
        return f'{tick/500:.3f} s  ' + ("跌倒" if row["fall"] else "未通过"), AMBER
    hits = row["diagnosis"]["load_times_s"]
    count = min(sum(t is not None and round(t*500)+19 <= tick for t in side) for side in hits.values())
    return ("双脚已到平台" if count == 6 else "双脚已过首级" if count else "接近首级"), WHITE


def render(scene, tracks, dest, offset, chapter, font):
    m = mj.MjModel.from_binary_path(str(scene))
    set_design(m)
    d, opt = mj.MjData(m), mj.MjvOption()
    opt.geomgroup[3:] = 0
    opt.sitegroup[:] = 0
    props = [item for item in stage("stairs", []) if item[0][1] > 1.46]
    for i in range(5):
        props.append((np.array([.89+.32*i+.009, 0, .08*(i+1)+.001]), np.array([.009,1.398,.001]),
                      np.eye(3).ravel(), np.array([.99,.64,.20,1], dtype=np.float32)))
    last = max(len(q)-1 for _, q in tracks)
    count = last//(500//FPS)+1+FPS
    cache = {}
    with mj.Renderer(m, height=H, width=W, max_geom=1400) as renderer:
        for frame in range(count):
            tick = min(last, frame*(500//FPS))
            img = Image.new("RGB", (1314,554), BG)
            text = ImageDraw.Draw(img)
            text.text((16,12), TITLES[chapter], WHITE, font("b",23))
            text.text((1297,16),f"G1  /  SIL S1    {chapter+1} / 2    {tick/500:.2f} s",
                      MUTED,font("m",21),anchor="ra")
            for panel,(row,q) in enumerate(tracks):
                i = min(tick, len(q)-1)
                x0 = 16+panel*(W+8)
                if panel not in cache:
                    d.qpos[:] = q[i]
                    mj.mj_forward(m,d)
                    x,y = q[max(0,i-65):i+66,:2].mean(axis=0)
                    cam = camera("pair","",i/500,x,y)
                    cam.azimuth, cam.distance = 104, 3.47
                    cam.lookat[:] = [x+.17,y*.85,.66+.4*np.clip((x-.67)/1.82,0,1)]
                    renderer.update_scene(d, camera=cam, scene_option=opt)
                    renderer.scene.flags[mj.mjtRndFlag.mjRND_SHADOW] = 1
                    renderer.scene.flags[mj.mjtRndFlag.mjRND_FOG] = 1
                    decorate(renderer.scene,props)
                    shot = Image.fromarray(renderer.render())
                    if i == len(q)-1:
                        cache[panel] = shot
                else:
                    shot = cache[panel]
                img.paste(shot,(x0,94))
                text.rectangle((x0,54,x0+W-1,93),BAND)
                label, color = status(row, i)
                text.text((x0+12,61), LABELS[panel], WHITE, font("b",19))
                text.text((x0+W-12,62),label,color,font("r",18),anchor="ra")
            text.text((16,491), "同一初始策略    /    5 级 × 8 cm    ·    踏深 32 cm    ·    起距 89 cm    ·    目标速度 0.61 m/s",
                      WHITE,font("r",19))
            text.text((1297,492), "跌倒后定格    /    单场仿真示例", MUTED, font("r",18),anchor="ra")
            text.rectangle((16,530,1297,535),BAND)
            text.rectangle((16,530,16+round(1281*tick/last),535),TEAL)
            img.save(dest/f"{frame+offset:04}.jpg",quality=96,subsampling=0)
            if frame == 82:
                img.save(dest.parent/f"chapter{chapter+1}.jpg",quality=96,subsampling=0)
    return count


def main(build, root, fonts, out):
    out.mkdir(exist_ok=False, parents=True)
    count, evidence = 0, []
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        folder = Path(tmp)
        font = Typeface(fonts)
        for chapter, case in enumerate(CASES):
            scene, tracks = poses(root/"eval", build, folder, case)
            count += render(scene, tracks, folder, count, chapter, font)
            evidence.extend(row for row,_ in tracks)
        cmd = [imageio_ffmpeg.get_ffmpeg_exe(), "-v","error","-framerate",str(FPS),
               "-i",str(folder/"%04d.jpg"), "-an"]
        subprocess.run(cmd+["-pix_fmt","yuv420p","-c:v","libx264","-crf","17","-movflags","+faststart",
                             str(out/"comparison.mp4")], check=True)
        graph = ("fps=10,scale=960:-2:flags=lanczos,split[a][b];"
                 "[a]palettegen=stats_mode=full[p];[b][p]paletteuse=dither=bayer:bayer_scale=3")
        subprocess.run(cmd+["-filter_complex", graph,"-loop","0",str(out/"comparison.gif")], check=True)
        dump(out/"manifest.json", dict(episodes=evidence, frames=count, fps=FPS, tail_hold_s=1,
             matrix_sha256=MATRIX, files={p.name:digest(p) for p in out.iterdir() if p.is_file()}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build-dir", type=Path, default=Path("/tmp/g1_servo_sil"))
    parser.add_argument("--root", type=Path, default=Path("runs/g1_adaptation"))
    parser.add_argument("--fonts", type=Path, default=Path("/mnt/c/Windows/Fonts"))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    main(args.build_dir, args.root, args.fonts, args.output or args.root/"demo")
