"""Render matched Relay, Span, Tide traces and packet-aligned timing."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import tempfile

import numpy as np

from tools.lead_demo import (
    FPS,
    HEIGHT,
    SIZE,
    TAIL,
    WIDTH,
    encode,
)
from tools.rebound_demo import outcome
from tools.servo_stress import require
from tools.step_data import check, sha

ROLES = ("relay", "span", "tide")
LABELS = ("Relay  旁路监测", "Span  板缘与前馈", "Tide  双峰与前馈")
SEEDS = ("s1", "s2")
EVENT_NAMES = ("warning", "bias", "ff", "wall", "blocked")
EVENT_LABELS = ("发送预警", "收到偏置", "收到前馈", "实际触壁", "同沿拒绝")
EVENT_COLORS = ("#ffbe62", "#51eed5", "#aeaeff", "#ff859f", "#86c3ff")
PROFILES = dict(
    primary="组合扰动",
    clean="理想链路",
    noise="感知退化",
    dynamic="动态执行器",
    jitter="延迟与抖动",
    both="动态执行器与推理延迟",
)
RULE = (
    "Retrospective matched holdouts. Prioritize one Tide gain and one loss versus Span. "
    "Then clean pass directions, same profile, number of pass changes, visibility of same-lip "
    "lock refusals, adjacent effects, stressed links, distinct courses, lexical seed/case. Improvements first."
)
RULE_ZH = (
    "事后选取 Tide 相对 Span 通过结果一得一失。若无法满足，退回无碰通过的变化。"
    "依次优先考虑相同工况、通过变化、同沿拒绝、相邻对照、动态或抖动工况和不同路线。"
    "最后按种子和条件名排序，改善在前。"
)


def blocked_count(path, digest):
    import hashlib
    import io

    payload = path.read_bytes()
    require(hashlib.sha256(payload).hexdigest() == digest, "Changed diagnostic")
    stream = io.BytesIO(payload)
    headers = stream.readline().decode().strip().split(",")
    skip, trigger, locked = np.loadtxt(
        stream,
        delimiter=",",
        usecols=[headers.index(k) for k in ("skip", "trigger", "locked")],
        ndmin=2,
    ).T
    mask = skip == 5
    require(np.all((trigger[mask] >= 0) & (locked[mask] == 1)), "Invalid refusal")
    return int(mask.sum())


def candidates(rows, cases):
    index = {(r["actor"], r["case"]): r for r in rows}
    require(len(index) == len(rows), "Duplicate trial")
    gaps = sorted(
        (c for c in cases if c["group"] in PROFILES),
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
            profile = c["group"]
            result.append(
                dict(
                    seed=seed,
                    case=c["case"],
                    course=c["course"],
                    profile=profile,
                    **flags,
                    delta_pass=passed[2] - passed[1],
                    delta_clean=clean[2] - clean[1],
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
    from itertools import combinations

    ordered = sorted(items, key=lambda x: (x["seed"], x["case"]))

    def direction(x):
        return x["delta_pass"] or x["delta_clean"]

    def rank(pair):
        a, b = pair
        changes = a["transitions"] + b["transitions"]
        return (
            a["delta_pass"] * b["delta_pass"] < 0,
            direction(a) * direction(b) < 0,
            a["profile"] == b["profile"],
            sum(abs(r["delta_pass"]) for r in pair),
            sum(r.get("blocked", 0) > 0 for r in pair),
            -1 in changes and 1 in changes,
            all(any(changes[i::2]) for i in (0, 1)),
            sum(r["profile"] in ("jitter", "dynamic", "both") for r in pair),
            a["course"] != b["course"],
        )

    return sorted(max(combinations(ordered, 2), key=rank), key=direction, reverse=True)


def title(pick):
    for key, suffix in (("passed", "通过"), ("clean_pass", "无碰通过")):
        names = [
            name
            for name, ok in zip(("Relay", "Span", "Tide"), pick[key], strict=True)
            if ok
        ]
        if len(names) == 1:
            return f"仅 {names[0]} {suffix}"
        if len(names) == 2:
            return f"{names[0]} 与 {names[1]} {suffix}"
    if all(pick["clean_pass"]):
        return "三组均无碰通过"
    return "三组均通过，均有接触" if all(pick["passed"]) else "三组均未通过"


def events(data, diag, role):
    n = len(data)
    require(
        role in ROLES
        and len(diag) == n
        and np.array_equal(diag["tick"], np.arange(n))
        and np.array_equal(diag["seq"], data["policy_seq"])
        and all(np.isfinite(diag[k]).all() for k in diag.dtype.names)
        and np.isin(diag["adaptive"], (-1, 0, 1)).all()
        and np.isin(diag["stage"], (0, 1, 2, 3)).all()
        and all(np.isin(diag[k], (0, 1)).all() for k in ("near", "enabled"))
        and all(np.all((diag[k] >= 0) & (diag[k] <= 1)) for k in ("long_l", "long_r"))
        and all(
            np.all((diag[k] >= 0) & (diag[k] <= v))
            for k, v in (
                ("ff", 4.00001),
                ("bias", 0.055001 if role != "relay" else 0.040001),
            )
        ),
        "Wrong forecast diagnostics",
    )
    if role == "relay":
        require(
            not diag["bias"].any()
            and not diag["ff"].any()
            and np.all(diag["trigger"] == -1),
            "Unexpected baseline correction",
        )
    else:
        require(np.array_equal(diag["trigger"], diag["adaptive"]), "Wrong trigger")
    blocked = diag["skip"] == 5
    require(
        np.isin(diag["skip"], np.arange(6)).all()
        and np.isin(diag["locked"], (0, 1)).all()
        and (role in ("span", "tide") or not blocked.any())
        and np.all(
            (diag["trigger"][blocked] >= 0)
            & (diag["locked"][blocked] == 1)
            & (diag["stage"][blocked] == 0)
        ),
        "Unexpected same-lip refusal",
    )
    require(
        not np.any(
            ((diag["bias"] > 0) | (diag["ff"] > 0))
            & ((diag["near"] == 0) | (diag["enabled"] == 0) | (diag["stage"] == 0))
        ),
        "Inactive controller",
    )
    packet = data["packet_seq"]
    applied = data["applied_seq"]
    streams = (packet, applied[data["stop"] == 0])
    require(
        all(
            np.all((x >= 0) & (x % 1 == 0)) and np.all(np.diff(x) >= 0) for x in streams
        )
        and np.all(packet <= np.arange(1, n + 1)),
        "Invalid received sequence",
    )
    valid = np.flatnonzero((applied > 0) & (data["stop"] == 0))
    origin = packet[valid].astype(int) - 1
    require(
        np.all(origin >= 0)
        and np.array_equal(data["send_age_us"][valid], 2000 * (valid - origin))
        and np.array_equal(applied[valid], data["policy_seq"][origin]),
        "Packet source mismatch",
    )
    marks = np.zeros((n, len(EVENT_NAMES)), bool)
    marks[:, 0] = diag["adaptive"] >= 0
    marks[valid, 1] = diag["bias"][origin] > 1e-6
    marks[valid, 2] = diag["ff"][origin] > 1e-6
    marks[:, 3] = data["left_wall"] + data["right_wall"] > 0
    marks[:, 4] = blocked
    return marks


def track(root, row, gaps):
    from tools.eval_stride import verify_command
    from tools.rebound_demo import timeline

    for k in ("csv", "diag", "pose"):
        check(root / row[k], row[k + "_sha256"])
    check(root / row["drive_file"], row["drive_sha256"])
    check(root / row["servo_file"], row["servo_sha256"])
    drive = json.loads((root / row["drive_file"]).read_bytes())
    require(
        drive["profile"] == ("dynamic" if row["dynamic"] else "nominal")
        and drive["joint_ticks"] == 29 * row["ticks"]
        and not drive["invalid_inputs"],
        "Unexpected drive",
    )
    verify_command(root / row["csv"], row, gaps)
    raw = np.fromfile(root / row["pose"], dtype="<f8").reshape(-1, 37)
    data = np.genfromtxt(root / row["csv"], delimiter=",", names=True, ndmin=1)
    q, wall, _ = timeline(raw, data, row)
    diag = np.genfromtxt(root / row["diag"], delimiter=",", names=True, ndmin=1)
    marks = events(data, diag, row["actor"][:-3])
    origins = data["packet_seq"][marks[:, 1]].astype(int) - 1
    event_times = {
        key: [
            int(2 * i + (2 if key == "wall" else 0))
            for i in np.flatnonzero(marks[:, j])
        ]
        for j, key in enumerate(EVENT_NAMES)
    }
    knots = []
    if row["actor"][:-3] == "tide":
        started = (diag["trigger"] >= 0) & (diag["skip"] == 0)
        require(
            np.all(diag["stage"][started] == 1)
            and np.all(diag["segments"][started] > 0)
            and np.all(
                (diag["second"][started] >= 0) & (diag["second"][started] <= 0.018001)
            ),
            "Invalid Tide trajectory",
        )
        knots = [
            dict(sent_ms=int(2 * i), difference_mrad=1000 * float(diag["second"][i]))
            for i in np.flatnonzero(started)
        ]
    meta = dict(
        row,
        planned_knots=knots,
        pose_samples=len(raw),
        wall_ms=2 * int(wall[-1]),
        bias_ms=2 * len(event_times["bias"]),
        ff_ms=2 * len(event_times["ff"]),
        peak_received_ff_nm=float(
            diag["ff"][data["packet_seq"][marks[:, 2]].astype(int) - 1].max(initial=0)
        ),
        blocked_ms=event_times["blocked"],
        blocked_count=len(event_times["blocked"]),
        warning_count=len(event_times["warning"]),
        warning_ms=event_times["warning"],
        event_first_ms={k: ts[0] if ts else None for k, ts in event_times.items()},
        first_wall_ms=event_times["wall"][0] if event_times["wall"] else None,
        peak_sent_bias_mrad=float(diag["bias"].max()) * 1000,
        peak_received_bias_mrad=float(diag["bias"][origins].max(initial=0)) * 1000,
    )
    return meta, q, wall, marks


def bins(events, i, j, terminal):
    ticks = np.flatnonzero(events[:i, j])
    if EVENT_NAMES[j] == "wall":
        ticks += 1
    return np.unique(np.minimum(WIDTH - 1, ticks * WIDTH // terminal))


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
            for panel, (row, q, wall, events) in enumerate(tracks):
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
                status_line = f"预警{int(events[:i, 0].sum())}次  偏置{2 * int(events[:i, 1].sum())}ms  前馈{2 * int(events[:i, 2].sum())}ms"
                contact = f"触壁{2 * int(wall[i])}ms" if wall[i] else "未触壁"
                line(
                    draw,
                    left + 10,
                    left + WIDTH - 10,
                    HEIGHT + 87,
                    status_line,
                    contact,
                    font("r", 14),
                    font("r", 14),
                    WHITE,
                    AMBER if wall[i] else MUTED,
                )
                # Each 2 ms tick paints its bin on the common chapter clock. Simultaneous feet count once.
                y = HEIGHT + 62
                draw.rectangle((left, y, left + WIDTH - 1, y + 24), BAND)
                for j, color in enumerate(EVENT_COLORS):
                    start_y = y + 5 * j
                    draw.rectangle((left, start_y, left + WIDTH - 1, start_y + 3), LINE)
                    for x in bins(events, i, j, terminal):
                        draw.line(
                            (left + int(x), start_y, left + int(x), start_y + 3), color
                        )
                x = left + min(WIDTH - 1, i * WIDTH // terminal)
                if not done:
                    draw.line((x, y, x, y + 24), WHITE)
                plans = [
                    p for p in row["planned_knots"] if 0 < 2 * i - p["sent_ms"] <= 700
                ]
                if plans and not done:
                    draw.rounded_rectangle(
                        (left + 10, 92, left + 181, 121), radius=5, fill=BG
                    )
                    draw.text(
                        (left + 18, 95),
                        f"计划峰差  {plans[-1]['difference_mrad']:.1f} mrad",
                        font=font("b", 15),
                        fill=TEAL,
                    )
                if panel > 0 and events[:i, 4].any():
                    blocked = int(events[:i, 4].sum())
                    recent = events[max(0, i - 350) : i, 4].any()
                    color = EVENT_COLORS[4]
                    draw.rounded_rectangle(
                        (left + WIDTH - 145, 92, left + WIDTH - 10, 121),
                        radius=5,
                        fill=color if recent else BG,
                    )
                    draw.text(
                        (left + WIDTH - 136, 95),
                        f"同沿拒绝  {blocked} 次",
                        font=font("b", 16),
                        fill=BG if recent else color,
                    )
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
            x = 365
            for label, color in zip(EVENT_LABELS, EVENT_COLORS, strict=True):
                draw.rectangle((x, HEIGHT + 131, x + 10, HEIGHT + 140), color)
                draw.text((x + 17, HEIGHT + 121), label, fill=WHITE, font=font("r", 17))
                x += 34 + round(font("r", 17).getlength(label))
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
    require(len(items) == 60 and len(rows) == 560, "Wrong Tide cohort")
    from concurrent.futures import ThreadPoolExecutor

    def lock(item):
        trial = index["tide_" + item["seed"], item["case"]]
        return blocked_count(root / trial["diag"], trial["diag_sha256"])

    with ThreadPoolExecutor(max_workers=4) as pool:
        for item, count in zip(items, pool.map(lock, items), strict=True):
            item["blocked"] = count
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
            require(
                tracks[2][0]["blocked_count"] == pick["blocked"],
                "Changed refusal timing",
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
            delta_order=["span_minus_relay", "tide_minus_span"],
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
            terminal_rule="Wall time is integration end. Warning, bias and feedforward times use tick start.",
            tail_hold_s=TAIL / FPS,
            wall_rule="2 ms per tick with either foot touching a wall.",
            event_rule="Warning is the adaptive sender pulse, including Relay shadow predictions. It does not prove execution. "
            "Bias and ff are received packet target changes >1e-6 rad and feedforward >1e-6 Nm at packet_seq-1, excluding idle/stop. "
            "Wall counts any foot. A timeline bin indicates any active tick in it. "
            "Counts at time t summarize all integrations completed by t.",
            knot_rule="Tide plans show the maximum absolute joint target difference across the two planned knots, in mrad for 700 ms after a successful send. This is a planned increment only. The time bars reflect received commands.",
            lock_rule="Skip 5 is a sender refusal for an already latched lip. The badge highlights the latest 700 ms and retains the count.",
            event_colors=dict(zip(EVENT_NAMES, EVENT_COLORS, strict=True)),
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
    parser.add_argument("--root", type=Path, default=Path("runs/g1_tide/eval"))
    parser.add_argument("--fonts", type=Path, default=Path("/mnt/c/Windows/Fonts"))
    parser.add_argument("--output", type=Path, default=Path("review/g1-tide"))
    args = parser.parse_args()
    run(args.root, args.fonts, args.output)
