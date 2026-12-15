"""Render paired native Cadence trajectories, marking only effects seen by the receiving servo."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import tempfile

import numpy as np

from tools.fusion_demo import PROFILES
from tools.lead_demo import (
    FPS,
    HEIGHT,
    SIZE,
    TAIL,
    WIDTH,
    choose as choose_triplets,
    encode,
)
from tools.rebound_demo import outcome
from tools.servo_stress import require
from tools.step_data import check, sha

ROLES = ("pivot", "stagger", "cadence")
LABELS = ("Pivot 原联合", "Stagger 分时", "Cadence 联合")
SEEDS = ("s1", "s2")
EVENT_NAMES = ("wall", "impedance", "preview", "overlap")
EVENT_LABELS = ("触壁", "阻抗调节", "预瞄修正", "同时生效")
EVENT_COLORS = ("#ffbe62", "#fc8a9c", "#51eed5", "#c99aff")
RULE = (
    "Post-hoc examples from the new primary and noise gap triples. Prioritize both a gain and a loss "
    "in Cadence versus Pivot passes, then allow clean-pass changes as fallback. Prefer opposite changes "
    "and both adjacent transitions, then counts of pass and adjacent changes, same profile, different "
    "courses, more noise and combined runs. Ascending seed and case break ties. Improvements first."
)
RULE_ZH = (
    "从全部新双沟的同工况、同种子三组记录中事后选两例。优先展示 Cadence 相对 Pivot 通过的一得一失，"
    "再以无碰通过补充。随后优先兼顾相邻策略对照的改善与退化、覆盖两种切换，"
    "再按通过变化数、相邻变化数、相同工况、不同路线、感知退化场数和组合扰动场数排序。"
    "并列按种子和工况编号升序，改善在前。整体表现见完整计数。"
)


def candidates(rows, cases):
    index = {(r["actor"], r["case"]): r for r in rows}
    require(len(index) == len(rows), "Duplicate trial")
    gaps = sorted(
        (c for c in cases if c["group"] in ("primary", "noise")),
        key=lambda c: c["case"],
    )
    require(
        gaps and len({c["case"] for c in gaps}) == len(gaps),
        "Missing or duplicate conditions",
    )
    result = []
    for seed in SEEDS:
        for c in gaps:
            tracks = [index.get((role + "_" + seed, c["case"])) for role in ROLES]
            require(
                c["scene"] == "gap"
                and all(r and all(r.get(k) == v for k, v in c.items()) for r in tracks),
                "Mismatched trial",
            )
            require(
                all(
                    r["clean_pass"] == (r["passed"] and not (r["wall"] or r["pit"]))
                    and not (r["passed"] and (r["fall"] or r["stop"]))
                    for r in tracks
                ),
                "Invalid outcome",
            )
            flags = {
                k: [r[k] for r in tracks]
                for k in ("passed", "clean_pass", "stop", "fall")
            }
            passed, clean = flags["passed"], flags["clean_pass"]
            profile = "noise" if c["group"] == "noise" else c["profile"]
            result.append(
                dict(
                    seed=seed,
                    case=c["case"],
                    course=c["course"],
                    profile=profile,
                    **flags,
                    delta_pass=passed[2] - passed[0],
                    delta_clean=clean[2] - clean[0],
                    transitions=[
                        (passed[i] - passed[i - 1]) or (clean[i] - clean[i - 1])
                        for i in (1, 2)
                    ],
                )
            )
    courses = {r["course"] for r in result}
    matrix = {(s, p, c) for s in SEEDS for p in PROFILES for c in courses}
    require(
        len(result) == len(matrix)
        and {(r["seed"], r["profile"], r["course"]) for r in result} == matrix,
        "Incomplete course matrix",
    )
    return result


def choose(items):
    return choose_triplets(sorted(items, key=lambda x: (x["seed"], x["case"])))


def title(pick):
    for key, suffix in (("passed", "通过"), ("clean_pass", "无碰通过")):
        names = [
            name
            for name, ok in zip(("Pivot", "Stagger", "Cadence"), pick[key], strict=True)
            if ok
        ]
        if len(names) == 1:
            return f"仅 {names[0]} {suffix}"
        if len(names) == 2:
            return f"{names[0]} 与 {names[1]} {suffix}"
    if all(pick["clean_pass"]):
        return "三组均无碰通过"
    return "三组均通过，均有接触" if all(pick["passed"]) else "三组均未通过"


def mark_overlap(events, role):
    """Use only actual receiver activity. Earlier policy calls can still be in flight."""
    require(
        role in ROLES and events.ndim == 2 and events.shape[1] == 3,
        "Wrong activity stream",
    )
    overlap = events[:, 1] & events[:, 2]
    if role in ("stagger", "cadence"):
        require(not overlap.any(), "Sequential controller overlap")
    return np.column_stack((events, overlap))


def track(root, row, gaps):
    from tools.pivot_demo import track as pivot_track

    profile = root / row["drive_file"]
    check(profile, row["drive_sha256"])
    drive = json.loads(profile.read_bytes())
    require(
        not row["dynamic"]
        and not row["timed"]
        and drive["profile"] == "nominal"
        and drive["joint_ticks"] == 29 * row["ticks"]
        and not drive["invalid_inputs"],
        "Unexpected receiver profile",
    )
    meta, q, wall, lateral, events = pivot_track(root, row, gaps)
    role, _ = row["actor"].rsplit("_", 1)
    diag = np.genfromtxt(root / row["diag"], delimiter=",", names=True, ndmin=1)
    require(
        np.array_equal(diag["hit"], diag["filtered" if role == "cadence" else "raw"])
        and all(
            np.isin(diag[k], (-1, 0, 1)).all() for k in ("raw", "filtered", "handoff")
        )
        and all(np.isin(diag[k], (0, 1)).all() for k in ("pending", "suppressed"))
        and all(np.all((diag[k] >= 0) & (diag[k] <= 1)) for k in ("prob_l", "prob_r")),
        "Unexpected controller diagnostics",
    )
    marks = mark_overlap(events, role)
    overlap = np.flatnonzero(marks[:, 3])
    meta["event_ms"]["overlap"] = 2 * len(overlap)
    meta["event_first_ms"]["overlap"] = (
        2 * (int(overlap[0]) + 1) if len(overlap) else None
    )
    return meta, q, wall, lateral, marks


def render(scene, gaps, tracks, frames, start, chapter, pick, font):
    from PIL import Image, ImageDraw
    from tools.foothold_demo import line
    from tools.showcase_media import AMBER, BAND, BG, LINE, MUTED, TEAL, WHITE
    from tools.showcase_render import camera, decorate, mj, set_design, stage

    model = mj.MjModel.from_binary_path(str(scene))
    set_design(model)
    model.vis.quality.shadowsize = 1024
    data, opts = mj.MjData(model), mj.MjvOption()
    opts.geomgroup[3:] = 0
    opts.sitegroup[:] = 0
    props = stage("gap", gaps)
    terminal = max(row["ticks"] for row, *_ in tracks)
    stride = 500 // FPS
    count = (terminal + stride - 1) // stride + TAIL
    widths = " / ".join(f"{1000 * (b - a):g}" for a, b in gaps)
    speed = tracks[0][0]["speed_cm_s"] / 100
    geometry = f"沟宽 {widths} mm    ·    目标 {speed:.2f} m/s"
    condition = f"G1  软件在环     /     {pick['seed'].upper()}     /     {PROFILES[pick['profile']]}"
    cache = {}
    with mj.Renderer(model, height=HEIGHT, width=WIDTH, max_geom=1400) as renderer:
        for f in range(count):
            tick = min(terminal, f * stride)
            image = Image.new("RGB", SIZE, BG)
            draw = ImageDraw.Draw(image)
            line(
                draw,
                13,
                SIZE[0] - 13,
                7,
                f"双沟对照  {chapter:02d}    /    {title(pick)}",
                condition,
                font("b", 22),
                font("r", 17),
            )
            for panel, (row, q, wall, lateral, events) in enumerate(tracks):
                left = 12 + panel * (WIDTH + 8)
                i = min(tick, row["ticks"])
                done = i == row["ticks"]
                if panel not in cache:
                    data.qpos[:] = q[i]
                    mj.mj_forward(model, data)
                    xy = q[max(0, i - 58) : i + 59, :2].mean(axis=0)
                    cam = camera("triple", "", i / 500, *xy)
                    cam.elevation, cam.distance = -15, 3.51
                    cam.lookat[2] = 0.63 + 0.55 * min(0, q[i, 2] - 0.69)
                    renderer.update_scene(data, camera=cam, scene_option=opts)
                    for flag in (mj.mjtRndFlag.mjRND_SHADOW, mj.mjtRndFlag.mjRND_FOG):
                        renderer.scene.flags[flag] = 1
                    decorate(renderer.scene, props)
                    shot = Image.fromarray(renderer.render())
                    if done:
                        cache[panel] = shot
                else:
                    shot = cache[panel]
                draw.rectangle((left, 44, left + WIDTH - 1, 118 + HEIGHT), BAND)
                image.paste(shot, (left, 82))
                status = f"前进 {q[i, 0] - q[0, 0]:.2f} m"
                if done:
                    status = f"{outcome(row)}  {i / 500:.3f} s"
                line(
                    draw,
                    left + 10,
                    left + WIDTH - 10,
                    50,
                    LABELS[panel],
                    status,
                    font("b", 17),
                    font("r", 16),
                    WHITE,
                    (TEAL if row["passed"] else AMBER) if done else MUTED,
                )
                drift = f"横移峰值 {100 * lateral[i]:.2f} cm"
                contact = f"累计触壁 {2 * int(wall[i])} ms" if wall[i] else "未触壁"
                line(
                    draw,
                    left + 10,
                    left + WIDTH - 10,
                    HEIGHT + 87,
                    drift,
                    contact,
                    font("r", 16),
                    font("r", 16),
                    AMBER if lateral[i] > 0.25 else WHITE,
                    AMBER if wall[i] else MUTED,
                )
                # Each 2 ms tick paints its bin on the common chapter clock. Simultaneous feet count once.
                y = HEIGHT + 66
                draw.rectangle((left, y, left + WIDTH - 1, y + 19), BAND)
                for j, color in enumerate(EVENT_COLORS):
                    start_y = y + 5 * j
                    draw.rectangle((left, start_y, left + WIDTH - 1, start_y + 3), LINE)
                    for x in np.unique(
                        np.flatnonzero(events[:i, j]) * WIDTH // terminal
                    ):
                        draw.line(
                            (left + int(x), start_y, left + int(x), start_y + 3), color
                        )
                x = left + min(WIDTH - 1, i * WIDTH // terminal)
                if not done:
                    draw.line((x, y, x, y + 19), WHITE)
                if done and i < terminal:
                    draw.rectangle((left + 9, 92, left + 101, 120), BG)
                    draw.text(
                        (left + 19, 95), "末帧定格", font=font("b", 16), fill=WHITE
                    )
            line(
                draw,
                13,
                SIZE[0] - 13,
                HEIGHT + 121,
                geometry,
                f"{tick / 500:.2f} / {terminal / 500:.2f} s",
                font("r", 17),
                font("m", 19),
                MUTED,
                WHITE,
            )
            x = 415
            for label, color in zip(EVENT_LABELS, EVENT_COLORS, strict=True):
                draw.rectangle((x, HEIGHT + 131, x + 10, HEIGHT + 140), color)
                draw.text((x + 17, HEIGHT + 121), label, fill=WHITE, font=font("r", 17))
                x += 44 + round(font("r", 17).getlength(label))
            draw.rectangle((12, SIZE[1] - 11, SIZE[0] - 13, SIZE[1] - 8), BAND)
            draw.rectangle(
                (
                    12,
                    SIZE[1] - 11,
                    12 + round((SIZE[0] - 25) * tick / terminal),
                    SIZE[1] - 8,
                ),
                TEAL,
            )
            image.save(frames / f"{start + f:04d}.png", compress_level=1)
    return count


def run(root, fonts, out):
    from tools.showcase_media import Typeface

    summary, matrix = root / "summary.json", root / "matrix.json"
    identifier, digest = sha(summary), sha(matrix)
    report, spec = [json.loads(p.read_bytes()) for p in (summary, matrix)]
    require(
        report["complete"] and report["matrix_sha256"] == digest, "Incomplete campaign"
    )
    protocol = spec["protocol"]
    cases, rows = protocol["cases"], report["episodes"]
    actors = {f"{a}_{s}" for a in protocol["arms"] for s in protocol["seeds"]}
    index = {(r["actor"], r["case"]): r for r in rows}
    require(
        tuple(protocol["seeds"]) == SEEDS
        and set(report["actors"]) == actors
        and len(index) == len(rows) == len(actors) * len(cases)
        and set(index) == {(a, c["case"]) for a in actors for c in cases},
        "Missing evaluated trajectories",
    )
    items = candidates(rows, cases)
    font = Typeface(fonts)
    out.mkdir(parents=True, exist_ok=True)
    gif, manifest = out / "comparison.gif", out / "demo.json"
    require(not gif.exists() and not manifest.exists(), "Choose a new output path")
    with (
        tempfile.TemporaryDirectory() as local,
        tempfile.TemporaryDirectory(dir=out) as stage,
    ):
        frames, target = Path(local), Path(stage) / gif.name
        total, chapters, episodes = 0, [], []
        for n, pick in enumerate(choose(items), 1):
            names = [role + "_" + pick["seed"] for role in ROLES]
            info = spec["scenes"][pick["course"]]
            scene = root / (pick["course"] + ".mjb")
            check(scene, info["sha256"])
            gaps = info["gaps_m"]
            tracks = [track(root, index[name, pick["case"]], gaps) for name in names]
            require(
                all(np.array_equal(q[0], tracks[0][1][0]) for _, q, *_ in tracks),
                "Different starting poses",
            )
            print(title(pick), pick, flush=True)
            count = render(scene, gaps, tracks, frames, total, n, pick, font)
            chapters.append(
                dict(
                    title=title(pick),
                    actors=names,
                    results=[outcome(r) for r, *_ in tracks],
                    selection=pick,
                    start_frame=total,
                    frames=count,
                    gaps_m=gaps,
                    scene_sha256=sha(scene),
                )
            )
            episodes.extend(r for r, *_ in tracks)
            total += count
        verified = encode(frames, target, total)
        check(summary, identifier)
        check(matrix, digest)
        scripts = [
            Path(__file__),
            *(
                Path("tools") / f"{name}.py"
                for name in (
                    "pivot_demo",
                    "rebound_demo",
                    "lead_demo",
                    "fusion_demo",
                    "eval_stride",
                    "foothold_demo",
                    "showcase_render",
                    "showcase_media",
                )
            ),
        ]
        result = dict(
            roles=ROLES,
            labels=LABELS,
            selection_rule=RULE,
            selection_rule_zh=RULE_ZH,
            delta_order=["stagger_minus_pivot", "cadence_minus_stagger"],
            all_holdout_gaps={
                role: {
                    k: sum(r[k][i] for r in items)
                    for k in ("passed", "clean_pass", "fall", "stop")
                }
                for i, role in enumerate(ROLES)
            },
            candidates=items,
            chapters=chapters,
            episodes=episodes,
            summary_sha256=identifier,
            matrix_sha256=digest,
            scripts={p.name: sha(p) for p in scripts},
            files={gif.name: sha(target)},
            fps=FPS,
            size=SIZE,
            frames=total,
            seconds=total / FPS,
            verification=verified,
            frame_rule="500 Hz qpos including t=0, every 50th sample. Hold each measured terminal pose.",
            terminal_rule="Times and first event times are measured at tick end.",
            tail_hold_s=TAIL / FPS,
            wall_rule="2 ms per tick with either foot touching a wall.",
            event_rule="At each non-stopped tick with applied_seq > 0, locate the originating diagnostic "
            "with packet_seq - 1. Count impedance for cut > 1e-6 and preview for bias > 1e-6 rad. "
            "Impedance and preview may only overlap in Pivot. Wall is a physical event even during damping.",
            event_colors=dict(zip(EVENT_NAMES, EVENT_COLORS, strict=True)),
            lateral_rule="Running maximum of absolute lateral pelvis position. Amber above 0.25 m.",
        )
        (Path(stage) / manifest.name).write_text(
            json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
            newline="\n",
        )
        target.rename(gif)
        (Path(stage) / manifest.name).rename(manifest)
    print(gif, gif.stat().st_size, verified)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("runs/g1_cadence/eval"))
    parser.add_argument("--fonts", type=Path, default=Path("/mnt/c/Windows/Fonts"))
    parser.add_argument("--output", type=Path, default=Path("review/g1-cadence"))
    args = parser.parse_args()
    run(args.root, args.fonts, args.output)
