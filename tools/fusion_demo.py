"""Render the two post-hoc Step/Fusion examples from a complete, frozen SIL study."""

from __future__ import annotations

import argparse
from itertools import combinations
import json
from pathlib import Path
import subprocess
import tempfile

from tools import eval_fusion as ev
from tools.eval_ascent import check, dump
from tools.servo_stress import require
from tools.stairs import sha

ROLES = ("step", "fusion")
LABELS = ("Step   单帧估计", "Fusion   时序融合")
PROFILES = {"clean": "标称仿真", "combined": "组合扰动", "noise": "组合扰动 + 感知退化"}
WIDTH, HEIGHT, FPS, TAIL = 408, 320, 10, 8
SIZE = (2*WIDTH+32, HEIGHT+162)
RULE = (
    "Post-hoc examples, not a performance estimate. All same-seed Step/Fusion holdout gaps. "
    "Rank pairs by opposite pass changes, opposite changes allowing clean-pass as fallback, "
    "number of pass changes, number of outcome changes, matching profile, distinct courses, "
    "then number of noise and combined cases. Break ties by seed and case ID ascending. "
    "Show improvement before regression. Deltas are Fusion minus Step."
)


def candidates(report, cases):
    rows = {(r["actor"], r["case"]): r for r in report["episodes"]}
    items = []
    for seed in ("s1", "s2"):
        for case in sorted(cases, key=lambda c: c["case"]):
            if case["split"] != "holdout" or case["scene"] != "gap":
                continue
            key = case["case"]
            tracks = [rows[f"{role}_{seed}", key] for role in ROLES]
            require(all(all(row[k] == v for k, v in case.items()) for row in tracks), "Mismatched trial")
            passed = [r["passed"] for r in tracks]
            clean = [r["clean_pass"] for r in tracks]
            items.append(dict(seed=seed, case=key, course=case["course"],
                              profile="noise" if case.get("stress") else case["profile"],
                              passed=passed, clean_pass=clean, delta_pass=passed[1]-passed[0],
                              delta_clean=clean[1]-clean[0]))
    require(len(items) == 30, "Expected 30 paired holdout gaps")
    return items


def choose(items):
    def direction(x):
        return x["delta_pass"] or x["delta_clean"]

    def rank(pair):
        a, b = pair
        return (a["delta_pass"] * b["delta_pass"] < 0, direction(a) * direction(b) < 0,
                sum(abs(r["delta_pass"]) for r in pair), sum(abs(direction(r)) for r in pair),
                a["profile"] == b["profile"], a["course"] != b["course"],
                sum(r["profile"] == "noise" for r in pair), sum(r["profile"] == "combined" for r in pair))

    return sorted(max(combinations(items, 2), key=rank), key=direction, reverse=True)


def title(pick):
    if pick["delta_pass"]:
        return "融合后通过" if pick["delta_pass"] > 0 else "融合后未通过"
    if pick["delta_clean"]:
        return "融合后无碰通过" if pick["delta_clean"] > 0 else "融合后通过但有接触"
    return "两组结果相同"


def outcome(row):
    if row["clean_pass"]:
        return "无碰通过"
    if row["passed"]:
        return "通过 · " + "和".join(t for k, t in (("wall", "触壁"), ("pit", "触底")) if row[k])
    if row["fall"]:
        return "跌倒 · 未通过"
    return "停机 · 未通过" if row["stop"] else "未通过"


def render(scene, gaps, tracks, frames, start, chapter, pick, font):
    from PIL import Image, ImageDraw
    from tools.foothold_demo import line
    from tools.showcase_media import AMBER, BAND, BG, MUTED, TEAL, WHITE
    from tools.showcase_render import camera, decorate, mj, set_design, stage

    model = mj.MjModel.from_binary_path(str(scene))
    set_design(model)
    data, opts = mj.MjData(model), mj.MjvOption()
    opts.geomgroup[3:] = 0
    opts.sitegroup[:] = 0
    props = stage("gap", gaps)
    terminal = max(r["ticks"] for r, _, _ in tracks)
    stride = 500 // FPS
    count = (terminal + stride - 1) // stride + TAIL
    widths = " / ".join(f"{100*(b-a):g}" for a, b in gaps)
    speed = tracks[0][0]["speed_cm_s"] / 100
    geometry = f"沟宽 {widths} cm    ·    目标速度 {speed:.2f} m/s"
    condition = f"G1  仿真回放     /     {pick['seed'].upper()}     /     {PROFILES[pick['profile']]}"
    cache = {}
    with mj.Renderer(model, height=HEIGHT, width=WIDTH, max_geom=1400) as renderer:
        for f in range(count):
            tick = min(terminal, f * stride)
            image = Image.new("RGB", SIZE, BG)
            draw = ImageDraw.Draw(image)
            line(draw, 13, SIZE[0]-13, 7, f"{chapter:02d}    /    {title(pick)}", condition,
                 font("b", 22), font("r", 17))
            for panel, (row, q, wall) in enumerate(tracks):
                left = 12 + panel*(WIDTH+8)
                i = min(tick, row["ticks"])
                if panel not in cache:
                    data.qpos[:] = q[i]
                    mj.mj_forward(model, data)
                    xy = q[max(0, i-58):i+59, :2].mean(axis=0)
                    cam = camera("pair", "", i/500, *xy)
                    cam.elevation = -15
                    cam.lookat[2] = .63 + .55 * min(0, q[i, 2]-.69)
                    renderer.update_scene(data, camera=cam, scene_option=opts)
                    for flag in (mj.mjtRndFlag.mjRND_SHADOW, mj.mjtRndFlag.mjRND_FOG):
                        renderer.scene.flags[flag] = 1
                    decorate(renderer.scene, props)
                    shot = Image.fromarray(renderer.render())
                    if i == row["ticks"]:
                        cache[panel] = shot
                else:
                    shot = cache[panel]
                draw.rectangle((left, 44, left+WIDTH-1, 115+HEIGHT), BAND)
                image.paste(shot, (left, 82))
                line(draw, left+10, left+WIDTH-10, 50, LABELS[panel], "结果   "+outcome(row),
                     font("b", 18), font("r", 17), WHITE, TEAL if row["passed"] else AMBER)
                elapsed = f"前进 {q[i, 0]-q[0, 0]:.2f} m"
                if i == row["ticks"]:
                    elapsed = f"{'定格' if i < terminal else '结束'}  {i/500:.3f} s"
                event = f"累计触壁 {2*int(wall[i])} ms" if wall[i] else "未触壁"
                line(draw, left+10, left+WIDTH-10, HEIGHT+87, elapsed, event,
                     font("r", 16), font("r", 16), WHITE, AMBER if wall[i] else MUTED)
            line(draw, 13, SIZE[0]-13, HEIGHT+121, geometry, f"{tick/500:.2f} / {terminal/500:.2f} s",
                 font("r", 17), font("m", 19), MUTED, WHITE)
            draw.rectangle((12, SIZE[1]-11, SIZE[0]-13, SIZE[1]-8), BAND)
            draw.rectangle((12, SIZE[1]-11, 12+round((SIZE[0]-25)*tick/terminal), SIZE[1]-8), TEAL)
            image.save(frames/f"{start+f:04d}.png", compress_level=1)
    return count


def encode(frames, output, total):
    import imageio_ffmpeg
    import numpy as np
    from PIL import Image

    graph = "split[a][b];[a]palettegen[p];[b][p]paletteuse=dither=bayer:bayer_scale=4"
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-v", "error", "-threads", "2",
                    "-filter_complex_threads", "2", "-framerate", str(FPS), "-i", str(frames/"%04d.png"),
                    "-filter_complex", graph, "-loop", "0", str(output)], check=True)
    errors = []
    with Image.open(output) as gif:
        require(gif.size == SIZE and gif.n_frames == total and gif.info["loop"] == 0, "Invalid GIF")
        for i in range(total):
            gif.seek(i)
            require(gif.info["duration"] == 1000//FPS, "Changed presentation time")
            with Image.open(frames/f"{i:04d}.png") as ref:
                error = np.abs(np.asarray(gif.convert("RGB"), np.int16) - np.asarray(ref)).mean()
            require(error < 8, f"Frame mismatch at {i}")
            errors.append(float(error))
    return dict(frames=total, max_rgb_mae_255=max(errors), mean_rgb_mae_255=float(np.mean(errors)))


def run(root, build, fonts, out):
    from tools import stride_demo
    from tools.showcase_media import Typeface

    summary, matrix = root/"summary.json", root/"matrix.json"
    identifier, digest = sha(summary), sha(matrix)
    report = json.loads(summary.read_bytes())
    require(report["complete"] and set(report["models"]) == ev.ACTORS and len(report["episodes"]) == 240
            and report["matrix_sha256"] == digest and report["regression_matches"] == 64, "Incomplete study")
    previous, expected, _ = ev.sources()
    doc = ev.freeze(root, build, previous, verify=True)
    cases = doc["protocol"]["cases"]
    ev.stride.old.audit.check_order(report["episodes"], ev.ACTORS, cases)
    require(all(report["models"][k]["sha256"] == v for k, v in expected.items()), "Changed baseline")
    require(ev.aggregate(report["episodes"], cases) == (report["stats"], report["paired"]), "Changed totals")
    items = candidates(report, cases)
    font = Typeface(fonts)
    out.mkdir(parents=True, exist_ok=True)
    gif, manifest = out/"comparison.gif", out/"demo.json"
    require(not gif.exists() and not manifest.exists(), "Choose a new output path")
    with tempfile.TemporaryDirectory() as local, tempfile.TemporaryDirectory(dir=out) as stage:
        frames, target = Path(local), Path(stage)/gif.name
        total, chapters, episodes = 0, [], []
        for n, pick in enumerate(choose(items), 1):
            case, = (c for c in cases if c["case"] == pick["case"])
            print(title(pick), pick, flush=True)
            names = [f"{role}_{pick['seed']}" for role in ROLES]
            # This helper independently reruns each trajectory twice, checks both logs and the pose stream.
            tracks = [stride_demo.replay(root, build, frames, case, doc["scenes"], {}, report, a) for a in names]
            scene = root/(case["course"]+".mjb")
            gaps = doc["scenes"][case["course"]]["gaps_m"]
            count = render(scene, gaps, tracks, frames, total, n, pick, font)
            chapters.append(dict(title=title(pick), actors=names, results=[outcome(r) for r, _, _ in tracks],
                                 selection=pick, start_frame=total, frames=count, gaps_m=gaps))
            episodes.extend(r for r, _, _ in tracks)
            total += count
        verified = encode(frames, target, total)
        check(summary, identifier)
        check(matrix, digest)
        scripts = [Path(__file__), *(Path("tools")/f"{name}.py" for name in
                   ("eval_fusion", "stride_demo", "foothold_demo", "showcase_render", "showcase_media"))]
        dump(Path(stage)/manifest.name, dict(
            roles=ROLES, labels=LABELS, selection_rule=RULE, candidates=items, chapters=chapters,
            episodes=episodes, summary_sha256=identifier, matrix_sha256=digest,
            binaries={k: doc["protocol"]["hashes"][k] for k in ev.NATIVE},
            scripts={p.name: sha(p) for p in scripts}, files={gif.name: sha(target)},
            fps=FPS, size=SIZE, frames=total, seconds=total/FPS, verification=verified,
            frame_rule="500 Hz qpos including t=0, every 50th sample. Hold each measured terminal pose.",
            tail_hold_s=TAIL/FPS, wall_rule="2 ms per tick with either foot touching a wall."))
        target.rename(gif)
        (Path(stage)/manifest.name).rename(manifest)
    print(gif, gif.stat().st_size, verified)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("runs/g1_fusion/eval"))
    p.add_argument("--build-dir", type=Path, default=Path("/tmp/g1_fusion_sil"))
    p.add_argument("--fonts", type=Path, default=Path("/mnt/c/Windows/Fonts"))
    p.add_argument("--output", type=Path, default=Path("review/g1-fusion"))
    args = p.parse_args()
    run(args.root, args.build_dir, args.fonts, args.output)
