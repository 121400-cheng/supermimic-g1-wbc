"""Make the two matched G1 stride clips from frozen 500 Hz logs without writing to eval/."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import tempfile

import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw

from tools import eval_stride as ev, foothold_demo as film
from tools.archive_stride import MATRIX
from tools.eval_ascent import check, dump
from tools.foothold_demo import FPS, HEIGHT, SIZE, TAIL, WIDTH, line
from tools.showcase_media import BAND, BG, TEAL, WHITE, Typeface
from tools.showcase_render import camera, decorate, digest, mj, set_design, stage

ROLES = ("default", "route", "plan")
LABELS = ("基础对照", "冻结组合", "步幅训练  ·  64 轮")
CONDITIONS = {
  "clean": "标称仿真    /    无附加时延、回差、摩擦或响应滞后",
  "combined": "组合扰动    /    采样与执行各 8 ms    ·    回差 2 mrad    ·    摩擦 0.25%    ·    响应 4 ms",
  "fixed": "固定时延    /    采样与执行各 8 ms",
}

# Seed, frozen case ID, chapter title, expected (default, route, plan) passes.
PICKS = (
  ("s1", "gap224_offset-128_v82_combined", "留出路线    仅步幅训练组通过，仍有触壁", (False, False, True)),
  ("s1", "gap198_offset42_v79_combined", "留出路线    冻结组合通过，步幅训练组跌倒", (False, True, False)),
)


def replay(root, build, tmp, case, scenes, refs, report, actor):
  """Apply the command-speed scoring correction to the checked native replay."""
  row, = (r for r in report["episodes"] if (r["actor"], r["case"]) == (actor, case["case"]))
  stem = root / actor / case["case"]
  csv, servo = stem.with_suffix(".csv"), stem.with_suffix(".servo.json")
  raw = ev.old.measure(actor, case, csv, servo, scenes, {}, row["cpp"], verify=True)
  adjusted = ev.command_score(raw)
  ev.match(adjusted, refs)
  ev.verify_command(csv, adjusted, scenes[case["course"]]["gaps_m"])
  if adjusted != row:
    raise ValueError(f"Unexpected score in {stem}")
  # Verify both native pose streams using the earlier CSV scoring convention.
  # The annotations below use this study's speed-corrected outcomes.
  reference = dict(models=report["models"], episodes=[raw])
  evidence, poses, wall = film.replay(root, build, tmp, case, scenes, {}, reference, actor)
  return dict(evidence, **row), poses, wall


def render(scene, gaps, tracks, frames, dest, offset, chapter, font):
  pair, _, title, expected = PICKS[chapter]
  if tuple(r["passed"] for r, _, _ in tracks) != expected:
    raise ValueError("Selected outcomes changed")
  model = mj.MjModel.from_binary_path(str(scene))
  set_design(model)
  data, opt = mj.MjData(model), mj.MjvOption()
  opt.geomgroup[3:] = 0
  opt.sitegroup[:] = 0
  props = stage("gap", gaps)
  terminal = max(row["ticks"] for row, _, _ in tracks)
  step = 500 // FPS
  active = 2 * ((terminal + 2*step - 1) // (2*step))
  count = active + TAIL
  falls = [row["ticks"] for row, _, _ in tracks if row["fall"]]
  still = min(active, round(max(falls, default=2000) / step) + 3)
  first = tracks[0][0]
  widths = " / ".join(f"{100*(b-a):g}" for a, b in gaps)
  geometry = f"沟宽 {widths} cm    ·    起距 {gaps[0][0]:.3f} m    ·    目标 {first['speed_cm_s']/100:.2f} m/s"
  cache = {}
  with mj.Renderer(model, height=HEIGHT, width=WIDTH, max_geom=1400) as renderer:
    for frame in range(count):
      tick = min(terminal, frame * step)
      image = Image.new("RGB", SIZE, BG)
      draw = ImageDraw.Draw(image)
      line(draw, 16, 1297, 11, f"0{chapter+1}   /   {title}", geometry, font("b", 25), font("r", 21))
      for panel, (row, q, wall) in enumerate(tracks):
        i = min(tick, row["ticks"])
        left = 16 + panel * (WIDTH + 8)
        if panel in cache:
          shot = cache[panel]
        else:
          data.qpos[:] = q[i]
          mj.mj_forward(model, data)
          xy = q[max(i-58, 0):i+59, :2].mean(axis=0)
          cam = camera("triple", "", i/500, *xy)
          cam.elevation, cam.distance = -15, 3.51
          cam.lookat[2] = .63 + .55 * min(0, q[i, 2] - .69)
          renderer.update_scene(data, camera=cam, scene_option=opt)
          renderer.scene.flags[mj.mjtRndFlag.mjRND_SHADOW] = 1
          renderer.scene.flags[mj.mjtRndFlag.mjRND_FOG] = 1
          decorate(renderer.scene, props)
          shot = Image.fromarray(renderer.render())
          if i == row["ticks"]:
            cache[panel] = shot
        image.paste(shot, (left, 96))
        for top, bottom in ((54, 95), (478, 520)):
          draw.rectangle((left, top, left+WIDTH-1, bottom), BAND)
        status, tone, event, color, detail = film.labels(row, i, q[i, 0], int(wall[i]))
        line(draw, left+12, left+WIDTH-12, 62, LABELS[panel], status, font("b", 19), font("r", 18), WHITE, tone)
        line(draw, left+12, left+WIDTH-12, 486, event, detail, font("r", 18), font("r", 18), color)
      line(draw, 16, 1297, 538, CONDITIONS[first["profile"]], f"G1   /   SIL {pair.upper()}      {tick/500:.2f} s",
           font("r", 19), font("m", 20))
      draw.rectangle((16, 578, 1297, 583), BAND)
      draw.rectangle((16, 578, 16+round(1281*tick/terminal), 583), TEAL)
      image.save(frames / f"{offset+frame:04d}.jpg", quality=96, subsampling=0)
      if frame == still:
        image.save(dest / f"chapter{chapter+1}.jpg", quality=96, subsampling=0)
  return count, still


def alignment(dest, count):
  """Downsample the encoded MP4 at the GIF presentation timestamps."""
  size = (219, 100)
  pixels = subprocess.check_output([imageio_ffmpeg.get_ffmpeg_exe(), "-v", "error", "-xerror",
            "-i", str(dest / "comparison.mp4"), "-vf", "fps=10,scale=219:100", "-f", "rawvideo",
            "-pix_fmt", "rgb24", "-"])
  frames = np.frombuffer(pixels, np.uint8).reshape(count//2, size[1], size[0], 3)
  errors = []
  with Image.open(dest / "comparison.gif") as gif:
    for i, ref in enumerate(frames):
      gif.seek(i)
      decoded = np.asarray(gif.convert("RGB").resize(size), dtype=np.int16)
      errors.append(float(np.abs(decoded - ref).mean()))
      if gif.info["duration"] != 100 or errors[-1] >= 9:
        raise ValueError(f"Invalid GIF alignment at frame {i}")
  return dict(size=size, frames=len(errors), mean_rgb_mae_255=float(np.mean(errors)), max_rgb_mae_255=max(errors))


def main(root, build, fonts, out):
  if out.exists() or out.is_symlink():
    raise FileExistsError("Use a fresh demo output directory")
  check(root / "matrix.json", MATRIX)
  doc = ev.freeze(root, build, verify=True)
  summaries = root / "summary.json"
  identifier = digest(summaries)
  report = json.loads(summaries.read_bytes())
  cases = doc["protocol"]["cases"]
  origins, refs = ev.references()
  if (not report["complete"] or report["matrix_sha256"] != MATRIX or set(report["models"]) != ev.ACTORS
      or len(report["episodes"]) != 424 or report["regression_matches"] != 156
      or ev.aggregate(report["episodes"], cases) != (report["stats"], report["paired"])):
    raise ValueError("Expected all eight matching stride evaluations")
  for name, sha in origins.items():
    if report["models"][name]["sha256"] != sha:
      raise ValueError("Changed source policy")
  if len(PICKS) != 2 or not PICKS[0][3][-1] or PICKS[1][3][-1]:
    raise ValueError("Expected a paired success and failure")
  font = Typeface(fonts)
  out.parent.mkdir(parents=True, exist_ok=True)
  with tempfile.TemporaryDirectory() as local, tempfile.TemporaryDirectory(dir=out.parent) as staging:
    frames, dest = Path(local), Path(staging) / "demo"
    dest.mkdir()
    total, chapters, evidence = 0, [], []
    for chapter, (pair, key, title, _) in enumerate(PICKS):
      case, = (c for c in cases if c["case"] == key)
      scene = root / (case["course"] + ".mjb")
      gaps = doc["scenes"][case["course"]]["gaps_m"]
      names = [f"{role}_{pair}" for role in ROLES]
      tracks = [replay(root, build, frames, case, doc["scenes"], refs, report, n) for n in names]
      count, still = render(scene, gaps, tracks, frames, dest, total, chapter, font)
      chapters.append(dict(title=title, case=key, actors=names, split=case["split"], start_frame=total,
                           frames=count, still_frame=total+still, gaps_m=gaps))
      evidence.extend(r for r, _, _ in tracks)
      total += count
    film.encode(frames, dest, total)
    check(summaries, identifier)
    dump(dest / "manifest.json", dict(episodes=evidence, chapters=chapters, roles=list(ROLES),
         video_gif_alignment=alignment(dest, total),
         matrix_sha256=MATRIX, summary_sha256=identifier, binaries=ev.old.PINNED,
         script_sha256=digest(Path(__file__)), renderer_sha256=digest(Path(film.__file__)),
         fps=FPS, frames=total, size=SIZE, seconds=total/FPS, gif_fps=10, gif_frames=total//2,
         tail_hold_s=TAIL/FPS, scoring="command_speed", pose_format="float64 LE time_s + qpos[36] @500 Hz incl. t0",
         pose_reference="Two native reruns per episode. CSV and servo match original. Both new pose logs match.",
         frame_rule="min(chapter_frame * 25, terminal_tick) per track. Hold the last measured pose.",
         wall_rule="2 ms per tick with either foot touching a wall.",
         files={p.name: digest(p) for p in sorted(dest.iterdir())}))
    dest.rename(out)
  print("Verified", total, "frames in", out)


if __name__ == "__main__":
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument("--root", type=Path, default=Path("runs/g1_stride"))
  p.add_argument("--build-dir", type=Path, default=Path("/tmp/g1_servo_sil"))
  p.add_argument("--fonts", type=Path, default=Path("/mnt/c/Windows/Fonts"))
  p.add_argument("--output", type=Path)
  args = p.parse_args()
  main(args.root / "eval", args.build_dir, args.fonts, args.output or args.root / "demo")
