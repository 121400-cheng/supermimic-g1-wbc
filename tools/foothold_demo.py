"""Three synchronized native MuJoCo pose tracks for two opposite foothold outcomes."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import tempfile

import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw

from tools import eval_foothold as ev
from tools.archive_foothold import MATRIX
from tools.eval_ascent import check, dump
from tools.showcase_media import AMBER, BAND, BG, MUTED, TEAL, WHITE, Typeface
from tools.showcase_render import camera, decorate, digest, mj, set_design, stage

ACTORS = ("base_s1", "control_s1", "contact_s1")
LABELS = ("训练起点", "对照续训  ·  64 轮", "落脚奖励  ·  64 轮")
CASES = ("gap230_offset-35_v77_combined", "gap215_offset105_v80_combined")
TITLES = ("新场景    落脚奖励组无触壁通过", "回归场景    落脚奖励组在第一道沟跌倒")
WIDTH, HEIGHT, FPS = 422, 382, 20
SIZE = (1314, 602)
TAIL = FPS


def replay(root, build, tmp, case, scenes, refs, report, name):
  row, = (r for r in report["episodes"] if r["actor"] == name and r["case"] == case["case"])
  info = report["models"][name]
  policy, meta = root / info["relative_path"], root / name / "meta.txt"
  check(policy, info["sha256"])
  check(meta, info["meta_sha256"])
  check(root / row["csv"], row["csv_sha256"])
  check(root / row["servo_file"], row["servo_sha256"])
  scene = root / (case["course"] + ".mjb")
  # Original scoring recorded CSV and servo reports, not qpos. Reproduce both
  # hashes on two runs and independently compare both complete pose streams.
  for repeat in range(2):
    folder = tmp / f"pass{repeat}" / name
    folder.mkdir(exist_ok=True, parents=True)
    log, pose, servo = (folder / (case["case"] + ext) for ext in (".csv", ".bin", ".servo.json"))
    cmd = [build / "g1_cpp_sim", scene, policy, meta, str(case["duration_s"]),
           str(case["speed_cm_s"] / 100), "0", "0", "0.73", log, *case["flags"],
           "--servo-report", servo, "--pose-log", pose]
    cpp = subprocess.run(cmd, check=True, text=True, stdout=subprocess.PIPE).stdout.strip()
    check(log, row["csv_sha256"])
    check(servo, row["servo_sha256"])
    if repeat == 0:
      pose_hash = digest(pose)
    else:
      check(pose, pose_hash)
  measured = ev.measure(name, case, log, servo, scenes, refs, cpp, verify=True)
  if measured != row:
    mismatch = [k for k in row.keys() | measured.keys() if measured.get(k) != row.get(k)]
    raise ValueError(f"Different scores for {name}: {mismatch}")
  raw = np.fromfile(pose, dtype="<f8").reshape(-1, 37)
  fields = ("t", "x", "y", "z_pelvis", "left_wall", "right_wall", "fail_height", "fail_tilt", "fail_drop")
  with log.open() as stream:
    keys = next(stream).strip().split(",")
    data = np.loadtxt(stream, delimiter=",", usecols=[keys.index(k) for k in fields])
  if (len(raw) != row["ticks"] + 1 or not np.isfinite(raw).all()
      or not np.allclose(raw[:, 0], np.arange(len(raw)) / 500, atol=1e-8, rtol=0)
      or not np.allclose(raw[1:, :4], data[:, :4], atol=1e-8, rtol=0)
      or not np.allclose(np.linalg.norm(raw[:, 4:8], axis=1), 1., atol=1e-8, rtol=0)):
    raise ValueError(f"Pose, clock or pelvis mismatch for {name}")
  wall = data[:, 4:6].any(axis=1)
  first = int(np.flatnonzero(wall)[0] + 1) if wall.any() else None
  flags = [k for k, v in zip(fields[6:], data[-1, 6:]) if v]
  if bool(first) != row["wall"] or bool(flags) != row["fall"]:
    raise ValueError("Unexpected terminal or contact event")
  evidence = dict(row, pose_sha256=pose_hash, pose_samples=len(raw), checked_replays=2, failure_flags=flags,
                  first_wall_tick=first, wall_ticks=int(wall.sum()), onnx_sha256=info["sha256"],
                  meta_sha256=info["meta_sha256"], scene_sha256=scenes[case["course"]]["sha256"])
  print(case["case"], name, row["ticks"], flags, "wall_ms", int(wall.sum()) * 2, flush=True)
  return evidence, raw[:, 1:], np.r_[0, np.cumsum(wall)]


def line(draw, start, end, top, left, right, left_font, right_font, left_color=WHITE, right_color=MUTED):
  a = draw.textbbox((start, top), left, left_font)
  b = draw.textbbox((end, top), right, right_font, anchor="ra")
  if a[2] + 10 > b[0] or max(a[3], b[3]) >= SIZE[1]:
    raise ValueError(f"Overlapping captions: {left} / {right}")
  draw.text((start, top), left, left_color, left_font)
  draw.text((end, top), right, right_color, right_font, anchor="ra")


def labels(row, i, x, wall):
  contact, color = (f"已触壁  {2*wall} ms", AMBER) if wall else ("尚未触壁", MUTED)
  status, detail = f"行进中   {i / 500:.2f} s", f"骨盆位置  {x:.2f} m"
  tone = WHITE
  if i == row["ticks"]:
    if not wall:
      contact, color = "全程未触壁", TEAL
    if row["fall"]:
      reason = {"fail_height": "高度过低", "fail_tilt": "倾斜过大", "fail_drop": "脚部下坠"}
      detail = "终止  ·  " + "与".join(reason[k] for k in row["failure_flags"])
      status, tone = f"跌倒定格  {i / 500:.3f} s", AMBER
    elif row["stop"]:
      status, detail, tone = f"停机定格  {i / 500:.3f} s", "控制器终止", AMBER
    else:
      status, tone = ("通过", TEAL) if row["passed"] else ("未通过", AMBER)
      detail = f"结束  ·  {i / 500:.2f} s"
  return status, tone, contact, color, detail


def render(scene, gaps, tracks, frames, dest, offset, chapter, font):
  m = mj.MjModel.from_binary_path(str(scene))
  set_design(m)
  d, opt = mj.MjData(m), mj.MjvOption()
  opt.geomgroup[3:] = 0
  opt.sitegroup[:] = 0
  props = stage("gap", gaps)
  end = max(len(q) - 1 for _, q, _ in tracks)
  if end != 3500 or [r["passed"] for r, _, _ in tracks] != [[False, False, True], [False, True, False]][chapter]:
    raise ValueError("Selected reference outcomes have changed")
  count = end // (500 // FPS) + TAIL
  widths = " / ".join(f"{100*(b-a):g}" for a, b in gaps)
  speed = tracks[0][0]["speed_cm_s"] / 100
  geometry = f"沟宽 {widths} cm    ·    起距 {gaps[0][0]:.3f} m    ·    目标 {speed:.2f} m/s"
  cache = {}
  with mj.Renderer(m, height=HEIGHT, width=WIDTH, max_geom=1400) as renderer:
    for frame in range(count):
      t = min(end, frame * (500 // FPS))
      image = Image.new("RGB", SIZE, BG)
      draw = ImageDraw.Draw(image)
      line(draw, 16, 1297, 11, f"0{chapter+1}   /   {TITLES[chapter]}", geometry, font("b", 25), font("r", 21))
      for panel, (row, q, wall) in enumerate(tracks):
        i = min(t, len(q) - 1)
        x0 = 16 + panel * (WIDTH + 8)
        if panel not in cache:
          d.qpos[:] = q[i]
          mj.mj_forward(m, d)
          xy = q[max(i-58, 0):i+59, :2].mean(axis=0)
          cam = camera("triple", "", i / 500, *xy)
          cam.elevation = -15
          cam.distance = 3.51
          cam.lookat[2] = .63 + .55 * min(0, q[i, 2] - .69)
          renderer.update_scene(d, camera=cam, scene_option=opt)
          renderer.scene.flags[mj.mjtRndFlag.mjRND_SHADOW] = 1
          renderer.scene.flags[mj.mjtRndFlag.mjRND_FOG] = 1
          decorate(renderer.scene, props)
          shot = Image.fromarray(renderer.render())
          if i == len(q) - 1:
            cache[panel] = shot
        else:
          shot = cache[panel]
        image.paste(shot, (x0, 96))
        draw.rectangle((x0, 54, x0 + WIDTH - 1, 95), BAND)
        draw.rectangle((x0, 478, x0 + WIDTH - 1, 520), BAND)
        status, tone, event, color, detail = labels(row, i, q[i, 0], int(wall[i]))
        line(draw, x0+12, x0+WIDTH-12, 62, LABELS[panel], status, font("b", 19), font("r", 18), WHITE, tone)
        line(draw, x0+12, x0+WIDTH-12, 486, event, detail, font("r", 18), font("r", 18), color)
      line(draw, 16, 1297, 538, "组合扰动    /    采样与执行各 8 ms    ·    回差 2 mrad    ·    摩擦 0.25%    ·    响应 4 ms",
           f"G1   /   SIL S1      {t / 500:.2f} s", font("r", 19), font("m", 20))
      draw.rectangle((16, 578, 1297, 583), BAND)
      draw.rectangle((16, 578, 16 + round(1281*t/end), 583), TEAL)
      image.save(frames / f"{offset+frame:04d}.jpg", quality=96, subsampling=0)
      if frame == (94, 48)[chapter]:
        image.save(dest / f"chapter{chapter+1}.jpg", quality=96, subsampling=0)
  return count


def encode(frames, dest, total):
  mp4, gif = dest / "comparison.mp4", dest / "comparison.gif"
  cmd = [imageio_ffmpeg.get_ffmpeg_exe(), "-v", "error", "-threads", "2", "-filter_complex_threads", "2",
         "-framerate", str(FPS), "-i", str(frames / "%04d.jpg"), "-an"]
  subprocess.run(cmd + ["-pix_fmt", "yuv420p", "-c:v", "libx264", "-threads", "2", "-crf", "17",
                        "-movflags", "+faststart", str(mp4)], check=True)
  graph = ("fps=10,scale=960:-2:flags=lanczos,split[a][b];"
           "[a]palettegen=stats_mode=full[p];[b][p]paletteuse=dither=bayer:bayer_scale=3")
  subprocess.run(cmd + ["-filter_complex", graph, "-loop", "0", str(gif)], check=True)
  decoded = imageio_ffmpeg.read_frames(str(mp4))
  info = next(decoded)
  if info["size"] != SIZE or info["fps"] != FPS or sum(1 for _ in decoded) != total:
    raise ValueError("Invalid encoded video")
  with Image.open(gif) as im:
    duration = 0
    for i in range(im.n_frames):
      im.seek(i)
      im.load()
      duration += im.info["duration"]
    if im.n_frames * 2 != total or duration * FPS != 1000 * total:
      raise ValueError("Invalid GIF duration")


def main(root, build, fonts, out):
  if out.exists() or out.is_symlink():
    raise FileExistsError("Use a new output directory")
  check(root / "matrix.json", MATRIX)
  cases = ev.matrix()
  _, old_models, refs = ev.source_data(cases)
  report_hash = digest(root / "summary.json")
  report = json.loads((root / "summary.json").read_bytes())
  ev.validate_report(root, report, cases, old_models, full=True)
  scenes = json.loads((root / "matrix.json").read_bytes())["scenes"]
  for key, value in ev.PINNED.items():
    check(build / key, value)
  font = Typeface(fonts)
  out.parent.mkdir(parents=True, exist_ok=True)
  with tempfile.TemporaryDirectory() as local, tempfile.TemporaryDirectory(dir=out.parent) as stage_dir:
    tmp, dest = Path(local), Path(stage_dir) / "demo"
    dest.mkdir()
    evidence, chapters, total = [], [], 0
    for chapter, key in enumerate(CASES):
      case, = (c for c in cases if c["case"] == key)
      record = scenes[case["course"]]
      scene = root / (case["course"] + ".mjb")
      check(scene, record["sha256"])
      ev.validate_geometry(case, record["gaps_m"])
      tracks = [replay(root, build, tmp, case, scenes, refs, report, name) for name in ACTORS]
      count = render(scene, record["gaps_m"], tracks, tmp, dest, total, chapter, font)
      chapters.append(dict(case=key, start_frame=total, frames=count, gaps_m=record["gaps_m"]))
      total += count
      evidence.extend(r for r, _, _ in tracks)
    encode(tmp, dest, total)
    check(root / "summary.json", report_hash)
    dump(dest / "manifest.json", dict(matrix_sha256=MATRIX, summary_sha256=report_hash, binaries=ev.PINNED,
         renderer_sha256=digest(Path(__file__)), chapters=chapters, episodes=evidence, actors=list(ACTORS),
         fps=FPS, frames=total, seconds=total/FPS, size=SIZE, gif_fps=10, gif_frames=total//2,
         tail_hold_s=TAIL/FPS, pose_format="little-endian float64 time_s + qpos[36] at 500 Hz including tick 0",
         pose_reference="Two native reruns agree. Original evaluation retained CSV and servo, no pose log.",
         frame_rule="Per panel, use min(chapter_frame * 25, terminal_tick). Hold final pose.",
         wall_rule="Ticks with either foot touching a wall, counted once per 2 ms.",
         files={p.name: digest(p) for p in sorted(dest.iterdir())}))
    dest.rename(out)
  print("Verified", total, "frames in", out, flush=True)


if __name__ == "__main__":
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument("--root", type=Path, default=Path("runs/g1_foothold"))
  p.add_argument("--build-dir", type=Path, default=Path("/tmp/g1_servo_sil"))
  p.add_argument("--fonts", type=Path, default=Path("/mnt/c/Windows/Fonts"))
  p.add_argument("--output", type=Path)
  args = p.parse_args()
  main(args.root / "eval", args.build_dir, args.fonts, args.output or args.root / "demo")
