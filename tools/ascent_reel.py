"""Reproduce one paired trial, then render its actual 500 Hz qpos with Mesa EGL."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import tempfile

os.environ.update(CUDA_VISIBLE_DEVICES="", MUJOCO_GL="egl", PYOPENGL_PLATFORM="egl",
                  LIBGL_ALWAYS_SOFTWARE="1", EGL_PLATFORM="surfaceless", GALLIUM_DRIVER="llvmpipe",
                  LP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1",
                  __EGL_VENDOR_LIBRARY_FILENAMES="/usr/share/glvnd/egl_vendor.d/50_mesa.json")

import imageio_ffmpeg
import mujoco as mj
import numpy as np
from OpenGL import GL
from PIL import Image, ImageDraw

from tools import stairs, showcase_render as studio
from tools.showcase_media import AMBER, BAND, BG, LINE, MUTED, TEAL, WHITE, Typeface

CASE = "h8_x98_w33_v47_d16"
ACTORS = ("control_s1", "ascent_s1")
WIDTH, HEIGHT = 508, 338
SEED, ROUND = 6719, 64


def require(ok, message):
  if not ok:
    raise ValueError(message)


def verify(path, digest):
  require(stairs.sha(path) == digest, f"Changed input: {path}")


def replay(root, build, tmp):
  test = root / "test"
  report = json.loads((test / "summary.json").read_bytes())
  verify(test / "matrix.json", report["matrix_sha256"])
  verify(root / "baseline/matrix.json", report["matrix_sha256"])
  matrix = json.loads((test / "matrix.json").read_bytes())
  protocol = matrix["protocol"]
  case, = [c for c in protocol["cases"] if c["case"] == CASE]
  scene = test / (case["course"] + ".mjb")
  digest = matrix["scenes"][case["course"]]["sha256"]
  verify(scene, digest)
  for name in ("g1_cpp_sim", "libg1_controller.so"):
    verify(build / name, protocol["hashes"][name])
  verify(Path(stairs.__file__), protocol["hashes"]["stairs.py"])
  require(report["complete"] and protocol["pelvis_m"] == 0.73, "Unexpected matrix")
  audit = dict(case=case, seed=SEED, update=ROUND, selection="One contrasting 8 cm / 16 ms simulation",
               matrix_sha256=report["matrix_sha256"], scene_sha256=digest, actors={})
  poses = []
  for actor, kind in zip(ACTORS, ("course", "support")):
    row, = [r for r in report["episodes"] if r["actor"] == actor and r["case"] == CASE]
    require(all(row[key] == value for key, value in case.items()), "Matrix mismatch")
    model = root / "models" / actor / "perceptive.onnx"
    training = root / "train" / actor
    config = json.loads((training / "training_scan.json").read_bytes())
    update = json.loads((training / "updates.jsonl").read_bytes().splitlines()[-1])["update"]
    require((config["seed"], update, config["ascent"]) == (SEED, ROUND, kind), "Wrong training pair")
    onnx = json.loads((model.parent / "manifest.json").read_bytes())["models"]["perceptive"]
    verify(training / "actor_perceptive.pt", onnx["checkpoint_sha256"])
    verify(model, onnx["sha256"])
    verify(model, report["models"][actor]["sha256"])
    meta = test / actor / "meta.txt"
    verify(meta, report["models"][actor]["meta_sha256"])
    verify(test / row["csv"], row["csv_sha256"])
    csv, raw = tmp / (actor + ".csv"), tmp / (actor + ".bin")
    subprocess.run([build / "g1_cpp_sim", scene, model, meta, str(case["duration_s"]),
                    str(case["speed_cm_s"] / 100), "0", "0", "0.73", csv, *case["flags"],
                    "--pose-log", raw], check=True)
    verify(csv, row["csv_sha256"])
    data = stairs.read_data(csv)
    result = stairs.diagnose(data, case["approach_cm"] / 100, case["tread_cm"] / 100,
                             case["height_cm"] / 100, round(case["duration_s"] * 500))
    require(result == row["diagnosis"], "Diagnosis changed")
    trace = np.fromfile(raw, "<f8").reshape(-1, 37)
    require(len(trace) == len(data["t"]) + 1 and np.isfinite(trace).all(), "Invalid qpos")
    np.testing.assert_allclose(trace[:, 0], np.arange(len(trace)) / 500, rtol=0, atol=1e-8)
    np.testing.assert_allclose(trace[1:, 1:3].T, [data["x"], data["y"]], rtol=0, atol=1e-8)
    poses.append(trace[:, 1:])
    audit["actors"][actor] = dict(model_sha256=onnx["sha256"], checkpoint_sha256=onnx["checkpoint_sha256"],
                                  original_csv_sha256=row["csv_sha256"], replay_csv_sha256=stairs.sha(csv),
                                  pose_sha256=stairs.sha(raw), diagnosis=result)
  require(audit["actors"][ACTORS[0]]["diagnosis"]["fell"] and
          audit["actors"][ACTORS[1]]["diagnosis"]["completed"], "Not the selected contrast")
  return audit, poses, scene


def stage(model, case):
  # Retain only the studio background. Derive track markings from the actual MJB.
  props = [p for p in studio.stage("plain", []) if not 0 < p[0][2] < .01]
  x0, w, h = (case[k] / 100 for k in ("approach_cm", "tread_cm", "height_cm"))

  def box(x, y, z, dx, dy, rgb):
    props.append((np.array([x, y, z]), np.array([dx, dy, .001]), np.eye(3).ravel(),
                  np.array([*rgb, 1], np.float32)))

  lanes = [(-3, x0, 0.)]
  for i in range(6):
    geom = model.geom(f"arch_up_{i}" if i < 5 else "arch_summit")
    x, _, z = geom.pos
    dx, _, dz = geom.size
    np.testing.assert_allclose([x - dx, z + dz], [x0 + i * w, min(i + 1, 5) * h], atol=1e-8)
    if i < 5:
      np.testing.assert_allclose(2 * dx, w)
      box(x-dx+.011, 0, z+dz+.002, .010, 1.39, [.99, .64, .20])
    lanes.append((x-dx, x+dx, z+dz))
  for left, right, z in lanes:
    for y in (-.86, .86):
      box((left+right)/2, y, z+.0015, (right-left)/2, .013, [.095, .78, .78])
  return props


def render(audit, poses, path, dest, fonts):
  font, case = Typeface(fonts), audit["case"]
  model = mj.MjModel.from_binary_path(str(path))
  studio.set_design(model)
  model.vis.global_.offwidth, model.vis.global_.offheight = WIDTH, HEIGHT
  model.vis.quality.shadowsize = 768
  model.vis.quality.offsamples = 0
  opt = mj.MjvOption()
  opt.geomgroup[3:] = 0
  opt.sitegroup[:] = 0
  props, data = stage(model, case), mj.MjData(model)
  count = round(case["duration_s"] * 10) + 1
  frames, last = [], [None, None]
  with mj.Renderer(model, height=HEIGHT, width=WIDTH, max_geom=1200) as renderer:
    driver = GL.glGetString(GL.GL_RENDERER).decode()
    require("llvmpipe" in driver, "Expected Mesa CPU renderer")
    audit.update(renderer=driver, physics_hz=500, display_hz=10, frames=count, final_hold_s=1)
    for index in range(count):
      frame = Image.new("RGB", (1024, 576), BG)
      draw = ImageDraw.Draw(frame)

      def text(x, y, message, size, color=WHITE, face="b", anchor="lm"):
        draw.text((x, y), message, fill=color, font=font(face, size), anchor=anchor)

      draw.rectangle((21, 16, 25, 43), fill=TEAL)
      text(38, 31, "SUPERMIMIC", 22, WHITE, "m")
      text(170, 31, "G1", 23, TEAL, "m")
      text(232, 30, "五级直梯   /   同场对照", 23)
      text(1003, 30, "MuJoCo   ·   仿真个案   1×", 18, MUTED, "b", "rm")
      for side, (actor, q) in enumerate(zip(ACTORS, poses)):
        offset = side * 516
        color = (AMBER, TEAL)[side]
        tick = min(index * 50, len(q) - 1)
        diagnosis = audit["actors"][actor]["diagnosis"]
        end = tick == len(q) - 1
        if last[side] is None:
          data.qpos[:] = q[tick]
          mj.mj_forward(model, data)
          x, y = q[max(0, tick-75):tick+76, :2].mean(axis=0)
          cam = studio.camera("pair", "", tick / 500, x, y)
          cam.azimuth, cam.elevation, cam.distance = 101, -11, 3.44
          elevation = np.clip((x - case["approach_cm"]/100 + .10) / (5 * case["tread_cm"]/100), 0, 1)
          cam.lookat[2] = .68 + elevation * case["height_cm"] * .05
          renderer.update_scene(data, camera=cam, scene_option=opt)
          renderer.scene.flags[mj.mjtRndFlag.mjRND_SHADOW] = 1
          studio.decorate(renderer.scene, props)
          image = Image.fromarray(renderer.render())
          if end:
            last[side] = image
        else:
          image = last[side]
        frame.paste(image, (offset, 106))
        draw.rectangle((offset, 60, offset + WIDTH - 1, 105), fill=BAND)
        text(offset+19, 82, ("直梯对照", "承重奖励")[side], 21, color)
        text(offset+WIDTH-18, 82, f"种子 {SEED}   ·   第 {ROUND} 轮", 17, MUTED, "r", "rm")
        text(offset+18, 473, f"x  {q[tick,0]:.2f} m", 21, WHITE, "m")
        status = "接近台阶"
        times = diagnosis["load_times_s"]
        if diagnosis["first_load_s"] and tick / 500 >= diagnosis["first_load_s"] + .038:
          status = "踏上台阶"
        if all(v[-1] and tick / 500 >= v[-1] + .038 for v in times.values()):
          status = "双脚已在平台承重"
        if end:
          status = (f"{tick/500:.3f} s 跌倒   ·   末帧保持" if diagnosis["fell"] else "完成登顶")
        text(offset+WIDTH-18, 472, status, 19, color, "b", "rm")
      draw.rectangle((0, 502, 1024, 571), fill=BAND)
      text(20, 536, f"阶高 {case['height_cm']} cm    ·    踏深 {case['tread_cm']} cm    ·    "
           f"首级距起点 {case['approach_cm']} cm    ·    指令 {case['speed_cm_s']/100:.2f} m/s    ·    "
           f"总延迟 {case['lag_ms']} ms", 18, MUTED)
      text(1003, 536, f"{index/10:.1f} s", 24, WHITE, "m", "rm")
      draw.rectangle((0, 572, round(1023*index/(count-1)), 575), fill=TEAL)
      frames.append(frame)
  frames[52].save(dest / "poster.jpg", quality=93, subsampling=0)
  gif = dest / "ascent.gif"
  subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-v", "error", "-threads", "2", "-f", "rawvideo",
                  "-pixel_format", "rgb24", "-s", "1024x576", "-r", "10", "-i", "pipe:0",
                  "-filter_complex_threads", "2", "-filter_complex",
                  "split[a][b];[a]palettegen=max_colors=240[p];[b][p]paletteuse=dither=bayer:bayer_scale=3",
                  "-loop", "0", "-final_delay", "100", str(gif)],
                 input=b"".join(f.tobytes() for f in frames), check=True)
  with Image.open(gif) as animation:
    require(animation.n_frames == count and animation.info["loop"] == 0, "Invalid GIF")
  audit["files"] = {name: stairs.sha(dest / name) for name in ("ascent.gif", "poster.jpg")}
  (dest / "audit.json").write_text(json.dumps(audit, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--root", type=Path, default=Path("runs/g1_ascent"))
  parser.add_argument("--build-dir", type=Path, default=Path("/tmp/g1_showcase_build"))
  parser.add_argument("--fonts", type=Path, default=Path("/mnt/c/Windows/Fonts"))
  parser.add_argument("--out", type=Path, default=Path("runs/g1_ascent/replay"))
  args = parser.parse_args()
  if args.out.exists():
    raise FileExistsError(args.out)
  with tempfile.TemporaryDirectory() as work:
    info, traces, scene = replay(args.root, args.build_dir, Path(work))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.out.parent) as staging:
      dest = Path(staging) / "clip"
      dest.mkdir()
      render(info, traces, scene, dest, args.fonts)
      dest.rename(args.out)
