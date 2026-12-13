"""Regenerate one matched 8 cm failure from the C++ logs and render its measured poses."""
import argparse
import json
from pathlib import Path
import subprocess
import tempfile

import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw

from tools.eval_ascent import check, dump
from tools.replay_waits import PROFILES
from tools.showcase_media import BG, BAND, WHITE, TEAL, AMBER, MUTED, Typeface
from tools.showcase_render import mj, camera, set_design, decorate, stage, digest

MODEL = "timed_s1"
CASE = "h8_x117_w34_v51"
ORDERS = ("sync", "ab")
W, H = 512, 386
FPS = 20


def tracks(root, build, tmp):
    base, replay = root/"eval", root/"replay"
    audit = json.loads((replay/"results.json").read_bytes())
    check(replay/"summary.json", audit["summary_sha256"])
    check(base/"summary.json", audit["hashes"]["summary.json"])
    check(base/"matrix.json", audit["matrix_sha256"])
    for path in (build/"g1_cpp_sim", build/"libg1_controller.so", replay/"clean_ab.txt"):
        check(path, audit["hashes"][path.name])
    model = json.loads((base/"summary.json").read_bytes())["models"][MODEL]
    onnx, meta = base/model["relative_path"], base/MODEL/"meta.txt"
    check(onnx, audit["models"][MODEL])
    check(meta, model["meta_sha256"])
    doc = json.loads((base/"matrix.json").read_bytes())
    c, = (c for c in doc["protocol"]["cases"] if c["case"]==CASE+"_clean")
    scene = base/(c["course"]+".mjb")
    check(scene, doc["scenes"][c["course"]]["sha256"])
    episodes = json.loads((replay/"summary.json").read_bytes())["episodes"]
    outputs = []
    for order in ORDERS:
        row, = (r for r in episodes if (r["actor"], r["profile"], r["case"], r["order"])
                == (MODEL, "clean", CASE, order))
        poses, csv = tmp/(order+".bin"), tmp/(order+".csv")
        cmd = [build/"g1_cpp_sim", scene, onnx, meta, str(c["duration_s"]),
               str(c["speed_cm_s"]/100), "0", "0", "0.73", csv, *PROFILES["clean"].flags(c["seed"]),
               "--pose-log", poses]
        if order != "sync":
            cmd.extend(["--policy-waits", replay/"clean_ab.txt"])
        subprocess.run(cmd, check=True)
        check(csv, row["sha256"])
        data = np.fromfile(poses, dtype="<f8").reshape(-1,37)
        if (len(data)!=row["ticks"]+1 or not np.isfinite(data).all() or
                not np.allclose(data[:,0], np.arange(len(data))/500, rtol=0, atol=1e-8)
                or row["passed"] != (order=="sync") or row["fall"] != (order=="ab")):
            raise ValueError("Expected verified matched pass/fall")
        if order == "ab":
            waits = [int(t) for t in (replay/"clean_ab.txt").read_text().split()]
            k = np.arange(len(waits))*10 + np.array(waits)
            seen = np.array(waits)[k < row["ticks"]]
            row["adoption_ms"] = [2*int(seen.min()), 2*int(seen.max())]
        outputs.append((row, data[:,1:]))
    return scene, outputs


def props():
    # Retain the studio backdrop only. Recompute stair markings for this exact course.
    items = [item for item in stage("stairs",[]) if item[0][1] > 1.46]
    for i in range(5):
        x, z = 1.17+.34*i, .08*(i+1)
        items.append((np.array([x+.009,0,z+.001]), np.array([.009,1.398,.001]), np.eye(3).ravel(),
                      np.array([.99,.64,.2,1], dtype=np.float32)))
    return items


def render(scene, tracks, dest, font):
    m = mj.MjModel.from_binary_path(str(scene))
    set_design(m)
    d, opt = mj.MjData(m), mj.MjvOption()
    opt.geomgroup[3:] = 0
    opt.sitegroup[:] = 0
    extra = props()
    last = len(tracks[0][1])-1
    count = last//(500//FPS)+1
    cache = {}
    with mj.Renderer(m,height=H,width=W,max_geom=1400) as renderer:
        for frame in range(count):
            tick = frame*(500//FPS)
            img = Image.new("RGB", (1064,546), BG)
            text = ImageDraw.Draw(img)
            text.text((18,11), "同一套策略，等待几毫秒会怎样？", WHITE, font("b",25))
            text.text((1045,18), "G1    /    MuJoCo    +    C++      ·      TIMED S1", MUTED, font("m",17), anchor="ra")
            for panel, (row, poses) in enumerate(tracks):
                x0 = 16+panel*(W+8)
                i = min(tick,len(poses)-1)
                end = i == len(poses)-1
                accent = AMBER if panel else TEAL
                if panel not in cache:
                    d.qpos[:] = poses[i]
                    mj.mj_forward(m,d)
                    x,y = poses[max(0,i-65):i+66,:2].mean(axis=0)
                    cam = camera("pair","",i/500,x,y)
                    cam.azimuth = 104
                    cam.distance = 3.47
                    cam.lookat[:] = [x+.17,y*.85,.66+.4*np.clip((x-.94)/1.83,0,1)]
                    renderer.update_scene(d, camera=cam, scene_option=opt)
                    renderer.scene.flags[mj.mjtRndFlag.mjRND_SHADOW] = 1
                    renderer.scene.flags[mj.mjtRndFlag.mjRND_FOG] = 1
                    decorate(renderer.scene,extra)
                    shot = Image.fromarray(renderer.render())
                    if end:
                        cache[panel] = shot
                else:
                    shot = cache[panel]
                img.paste(shot,(x0,91))
                text.rectangle((x0,54,x0+W-1,90), BAND)
                text.rectangle((x0,54,x0+3,90), accent)
                if panel:
                    lo, hi = row["adoption_ms"]
                    label = f"本机等待回放  ·  {lo}–{hi} ms"
                else:
                    label = "同步推理  ·  本拍生效"
                text.text((x0+14,60),label,accent,font("b",19))
                note = f"{i/500:.2f} s"
                if end:
                    note = f"{i/500:.3f} s 跌倒，定格" if panel else "通过五级台阶"
                text.text((x0+W-12,61),note,WHITE,font("r",17),anchor="ra")
            text.text((17,488),"仿真对照    /    5 级 × 8 cm     ·     踏深 34 cm     ·     目标速度 0.51 m/s",WHITE,font("r",18))
            text.text((1045,489),"500 Hz  /  50 Hz",MUTED,font("m",19),anchor="ra")
            text.rectangle((17,524,1046,529),BAND)
            text.rectangle((17,524,17+round(1029*tick/last),529),TEAL)
            img.save(dest/f"{frame:04}.jpg",quality=96,subsampling=0)
            if frame == 84:
                img.save(dest.parent/"comparison.jpg",quality=96,subsampling=0)
    return count


def main(build, root, fonts, output):
    output.mkdir(exist_ok=False,parents=True)
    with tempfile.TemporaryDirectory(dir=output) as tmp:
        tmp = Path(tmp)
        scene, episodes = tracks(root, build, tmp)
        count = render(scene, episodes, tmp, Typeface(fonts))
        ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
        cmd = [ffmpeg,"-v","error","-framerate",str(FPS),"-i",str(tmp/"%04d.jpg"),"-an"]
        subprocess.run(cmd+["-vf","tpad=stop_mode=clone:stop_duration=1,format=yuv420p",
                       "-c:v","libx264","-crf","17","-movflags","+faststart",str(output/"comparison.mp4")],check=True)
        graph = ("tpad=stop_mode=clone:stop_duration=1,fps=10,scale=840:-2:flags=lanczos,split[a][b];"
                 "[a]palettegen=stats_mode=full[p];[b][p]paletteuse=dither=bayer:bayer_scale=3")
        subprocess.run(cmd+["-filter_complex",graph,"-loop","0",str(output/"comparison.gif")],check=True)
        dump(output/"manifest.json",dict(episodes=[x[0] for x in episodes],frames=count,fps=FPS,
             tail_hold_s=1,files={p.name:digest(p) for p in output.iterdir() if p.is_file()}))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--build-dir",type=Path,required=True)
    p.add_argument("--root",type=Path,default=Path("runs/g1_alignment"))
    p.add_argument("--fonts",type=Path,default=Path("/mnt/c/Windows/Fonts"))
    p.add_argument("--output",type=Path)
    args = p.parse_args()
    main(args.build_dir, args.root, args.fonts, args.output or args.root/"demo")
