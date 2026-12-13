"""Two matched STEP gap examples chosen after scoring; illustrative, never used for fitting."""

from __future__ import annotations

import argparse
from collections import defaultdict
import itertools
import json
from pathlib import Path
import tempfile

ROLES = ("base", "lift", "step")
LABELS = ("基础对照  Base", "相位抬脚  Lift", "显式落点  Step")
RULE = (
    "Use matched held-out gap episodes only. Prioritize opposite step-minus-lift "
    "pass changes. Prefer opposing directions using clean-pass as the second criterion, "
    "then other outcome differences. "
    "Prefer different courses and stable ordering for ties. These examples are selected post hoc."
)


def candidates(rows):
    groups = defaultdict(dict)
    for r in rows:
        if r["scene"] != "gap" or r["split"] != "holdout":
            continue
        role, seed = r["actor"].rsplit("_", 1)
        key = (seed, r["case"])
        if role not in ROLES or role in groups[key]:
            raise ValueError("Unexpected or repeated role")
        groups[key][role] = r
    result = []
    for (seed, key), g in sorted(groups.items()):
        if set(g) != set(ROLES):
            raise ValueError("Missing arm from same-seed comparison")
        group = [g[role] for role in ROLES]
        if any(len({r[k] for r in group}) != 1 for k in ("course", "profile", "speed_cm_s", "seed")):
            raise ValueError("Nonmatching scene or command")
        p = [bool(r["passed"]) for r in group]
        clean = [bool(r["clean_pass"]) for r in group]
        outcomes = {(r["passed"], r["clean_pass"], r["wall"], r["fall"], r["stop"]) for r in group}
        gap = abs(g["step"]["end_x_m"] - g["lift"]["end_x_m"])
        result.append(
            dict(
                seed=seed,
                case=key,
                course=g["base"]["course"],
                profile=g["base"]["profile"],
                passes=p,
                clean=clean,
                delta_pass=int(p[2]) - int(p[1]),
                delta_clean=int(clean[2]) - int(clean[1]),
                distinct_outcomes=len(outcomes),
                position_difference_m=gap,
            )
        )
    return result


def title(item):
    if item["delta_pass"]:
        return "落点组通过，抬脚组未通过" if item["delta_pass"] > 0 else "抬脚组通过，落点组未通过"
    if item["delta_clean"]:
        return (
            "落点组无碰通过，抬脚组有接触" if item["delta_clean"] > 0 else "抬脚组无碰通过，落点组有接触"
        )
    if len(set(item["passes"])) > 1:
        return "同一场景下三组通过结果不同"
    return "同一场景下三组步态对比"


def choose(items):
    def rank(pair):
        a, b = pair

        def direction(x):
            return x["delta_pass"] or x["delta_clean"]

        return (
            a["delta_pass"] * b["delta_pass"] < 0,
            direction(a) * direction(b) < 0,
            sum(bool(x["delta_pass"]) for x in pair),
            sum(bool(x["delta_clean"]) for x in pair),
            sum(x["distinct_outcomes"] > 1 for x in pair),
            a["course"] != b["course"],
            a["case"] != b["case"],
            sum(x["distinct_outcomes"] for x in pair),
            sum(round(x["position_difference_m"], 3) for x in pair),
        )

    if len(items) < 2:
        raise ValueError("Expected at least two comparable cases")
    pair = max(itertools.combinations(items, 2), key=rank)
    return sorted(
        pair, key=lambda x: (x["delta_pass"] or x["delta_clean"], x["delta_pass"]), reverse=True
    )


def render(scene, gaps, tracks, frames, offset, chapter, pick, font):
    from PIL import Image, ImageDraw
    from tools.foothold_demo import FPS, HEIGHT, SIZE, TAIL, WIDTH, line, labels
    from tools.stride_demo import CONDITIONS
    from tools.showcase_media import BAND, BG, TEAL, WHITE
    from tools.showcase_render import camera, decorate, mj, set_design, stage

    model = mj.MjModel.from_binary_path(str(scene))
    set_design(model)
    data, opt = mj.MjData(model), mj.MjvOption()
    opt.geomgroup[3:] = 0
    opt.sitegroup[:] = 0
    props = stage("gap", gaps)
    terminal = max(row["ticks"] for row, _, _ in tracks)
    ticks = 500 // FPS
    count = 2 * ((terminal + 2 * ticks - 1) // (2 * ticks)) + TAIL
    first = tracks[0][0]
    widths = " / ".join(f"{100 * (b - a):g}" for a, b in gaps)
    geometry = f"沟宽 {widths} cm    ·    起距 {gaps[0][0]:.3f} m    ·    目标 {first['speed_cm_s'] / 100:.2f} m/s"
    cache = {}
    with mj.Renderer(model, height=HEIGHT, width=WIDTH, max_geom=1400) as renderer:
        for frame in range(count):
            tick = min(terminal, frame * ticks)
            image = Image.new("RGB", SIZE, BG)
            draw = ImageDraw.Draw(image)
            line(
                draw,
                16,
                1297,
                11,
                f"留出样例  {chapter + 1:02d}    /    {title(pick)}",
                geometry,
                font("b", 25),
                font("r", 21),
            )
            for panel, (row, q, wall) in enumerate(tracks):
                i = min(tick, row["ticks"])
                left = 16 + panel * (WIDTH + 8)
                if panel in cache:
                    shot = cache[panel]
                else:
                    data.qpos[:] = q[i]
                    mj.mj_forward(model, data)
                    xy = q[max(i - 58, 0) : i + 59, :2].mean(axis=0)
                    cam = camera("triple", "", i / 500, *xy)
                    cam.elevation, cam.distance = -15, 3.51
                    cam.lookat[2] = 0.63 + 0.55 * min(0, q[i, 2] - 0.69)
                    renderer.update_scene(data, camera=cam, scene_option=opt)
                    for flag in (mj.mjtRndFlag.mjRND_SHADOW, mj.mjtRndFlag.mjRND_FOG):
                        renderer.scene.flags[flag] = 1
                    decorate(renderer.scene, props)
                    shot = Image.fromarray(renderer.render())
                    if i == row["ticks"]:
                        cache[panel] = shot
                image.paste(shot, (left, 96))
                for top, bottom in ((54, 95), (478, 520)):
                    draw.rectangle((left, top, left + WIDTH - 1, bottom), BAND)
                status, tone, event, color, detail = labels(row, i, q[i, 0], int(wall[i]))
                line(
                    draw,
                    left + 12,
                    left + WIDTH - 12,
                    62,
                    LABELS[panel],
                    status,
                    font("b", 19),
                    font("r", 18),
                    WHITE,
                    tone,
                )
                size = 18
                while (
                    size > 12
                    and sum(draw.textlength(x, font=font("r", size)) for x in (event, detail))
                    > WIDTH - 42
                ):
                    size -= 1
                line(
                    draw,
                    left + 12,
                    left + WIDTH - 12,
                    486,
                    event,
                    detail,
                    font("r", size),
                    font("r", size),
                    color,
                )
            line(
                draw,
                16,
                1297,
                538,
                CONDITIONS[first["profile"]],
                f"G1   /   SIL {pick['seed'].upper()}      {tick / 500:.2f} s",
                font("r", 19),
                font("m", 20),
            )
            draw.rectangle((16, 578, 1297, 583), BAND)
            draw.rectangle((16, 578, 16 + round(1281 * tick / terminal), 583), TEAL)
            image.save(frames / f"{offset + frame:04d}.jpg", quality=96, subsampling=0)
    return count


def run(root, build, fonts, out):
    from tools import eval_step as ev, stride_demo, foothold_demo as film
    from tools.eval_ascent import check, dump
    from tools.showcase_media import Typeface
    from tools.showcase_render import digest

    if out.exists() or out.is_symlink():
        raise FileExistsError("Choose a new demo folder")
    previous, expected, refs = ev.sources()
    doc = ev.freeze(root, build, previous, verify=True)
    matrix = digest(root / "matrix.json")
    summary = root / "summary.json"
    identifier = digest(summary)
    report = json.loads(summary.read_bytes())
    cases = doc["protocol"]["cases"]
    models = report["models"]
    if not (
        report["complete"]
        and report["matrix_sha256"] == matrix
        and set(models) == ev.ACTORS
        and len(report["episodes"]) == len(cases) * len(models)
        and report["regression_matches"] == 78
        and ev.aggregate(report["episodes"], cases) == (report["stats"], report["paired"])
    ):
        raise ValueError("Expected all six matched actors and complete evaluation")
    ev.stride.old.audit.check_order(report["episodes"], set(models), cases)
    for actor, sha in expected.items():
        if models[actor]["sha256"] != sha:
            raise ValueError("The frozen base policy changed")
    items = candidates(report["episodes"])
    pair = choose(items)
    if len(items) != 2 * sum(c["scene"] == "gap" and c["split"] == "holdout" for c in cases):
        raise ValueError("Incomplete held-out candidate set")
    print("Selected", pair, flush=True)
    font = Typeface(fonts)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as local, tempfile.TemporaryDirectory(dir=out.parent) as staging:
        frames, dest = Path(local), Path(staging) / "render"
        dest.mkdir()
        total, chapters, evidence = 0, [], []
        for chapter, pick in enumerate(pair):
            (case,) = (c for c in cases if c["case"] == pick["case"])
            if case["split"] != "holdout" or case["scene"] != "gap":
                raise ValueError("Only held-out gap cases may appear")
            scene = root / (case["course"] + ".mjb")
            gaps = doc["scenes"][case["course"]]["gaps_m"]
            names = [f"{role}_{pick['seed']}" for role in ROLES]
            # In the holdout branch the verified rerun uses command-speed scoring
            # and no earlier regression-trajectory substitution.
            tracks = [
                stride_demo.replay(root, build, frames, case, doc["scenes"], {}, report, n)
                for n in names
            ]
            for row, _, _ in tracks:
                stem = root / row["actor"] / case["case"]
                checked = ev.measure(
                    row["actor"],
                    case,
                    stem.with_suffix(".csv"),
                    stem.with_suffix(".servo.json"),
                    doc["scenes"],
                    refs,
                    row["cpp"],
                    True,
                )
                if any(row.get(k) != v for k, v in checked.items()):
                    raise ValueError("Mismatch with STEP scoring")
            count = render(scene, gaps, tracks, frames, total, chapter, pick, font)
            chapters.append(
                dict(
                    title=title(pick),
                    case=case["case"],
                    actors=names,
                    split=case["split"],
                    start_frame=total,
                    frames=count,
                    gaps_m=gaps,
                    selection=pick,
                )
            )
            evidence.extend(r for r, _, _ in tracks)
            total += count
        film.encode(frames, dest, total)
        check(summary, identifier)
        check(root / "matrix.json", matrix)
        dump(
            dest / "manifest.json",
            dict(
                episodes=evidence,
                chapters=chapters,
                roles=ROLES,
                labels=LABELS,
                selection_rule=RULE,
                candidates=items,
                video_gif_alignment=stride_demo.alignment(dest, total),
                matrix_sha256=matrix,
                summary_sha256=identifier,
                binaries=ev.stride.old.PINNED,
                scripts={
                    f.name: digest(f)
                    for f in (
                        Path(__file__),
                        Path(film.__file__),
                        Path(stride_demo.__file__),
                        Path(ev.__file__),
                        Path("tools/showcase_render.py"),
                    )
                },
                fps=film.FPS,
                frames=total,
                size=film.SIZE,
                seconds=total / film.FPS,
                gif_fps=10,
                gif_frames=total // 2,
                tail_hold_s=film.TAIL / film.FPS,
                scoring="command_speed",
                pose_format="float64 LE time_s + qpos[36] @500 Hz incl. t0",
                pose_reference="Two native reruns per episode. CSV and servo match original. Both rerun pose logs match.",
                frame_rule="min(chapter_frame * 25, terminal_tick) per track. Hold the last measured pose.",
                wall_rule="2 ms per tick with either foot touching a wall.",
                files={p.name: digest(p) for p in sorted(dest.iterdir())},
            ),
        )
        dest.rename(out)
    print("Verified", total, "frames in", out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("runs/g1_step"))
    p.add_argument("--build-dir", type=Path, default=Path("/tmp/g1_servo_sil"))
    p.add_argument("--fonts", type=Path, default=Path("/mnt/c/Windows/Fonts"))
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    run(args.root / "eval", args.build_dir, args.fonts, args.output or args.root / "demo")
