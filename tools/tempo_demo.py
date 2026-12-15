"""Render matched Landing, Guard, Tempo traces and packet-aligned timing."""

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

ROLES = ("landing", "guard", "tempo")
LABELS = ("Landing  基准", "Guard  首段保护", "Tempo  进度与约束")
SEEDS = ("s1", "s2")
EVENT_NAMES = ("warning", "bias", "ff", "wall", "retry")
EVENT_LABELS = ("规划触发", "收到偏置", "收到前馈", "实际触壁", "缺案重试")
EVENT_COLORS = ("#ffbe62", "#51eed5", "#aeaeff", "#ff859f", "#86c3ff")
PROFILES = dict(
    primary="组合扰动",
    stress="动态、排队与抖动",
    dynamic="动态执行器",
    jitter="延迟与抖动",
    both="动态执行器与推理延迟",
)
FIRST = ("gap239_offset117_v81_primary", "s1")
RULE = "Matched retrospective examples. Replay the s1 239 mm primary regression first. Then show a named new case where Landing vs Guard reverses. Report all 50 paired holdouts separately."
RULE_ZH = "首段固定回放 239 mm 历史退化例。次段事后选取 Landing 与 Guard 胜负逆转的新工况。另列全部 50 组留出配对结果。"


def candidates(rows, cases, regression=False):
    index = {(r["actor"], r["case"]): r for r in rows}
    require(len(index) == len(rows), "Duplicate trial")
    gaps = sorted(
        (
            c
            for c in cases
            if (c["group"] == "regression" if regression else c["group"] in PROFILES)
        ),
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
                    delta_pass=passed[2] - passed[0],
                    delta_clean=clean[2] - clean[0],
                    transitions=[
                        (passed[i] - passed[i - 1]) or (clean[i] - clean[i - 1])
                        for i in (1, 2)
                    ],
                )
            )
    if regression:
        return result
    courses = {r["course"] for r in result}
    matrix = {(s, p, c) for s in SEEDS for p in PROFILES for c in courses}
    require(
        len(result) == len(matrix)
        and {(r["seed"], r["profile"], r["course"]) for r in result} == matrix,
        "Incomplete course matrix",
    )
    return result


def choose(items, regressions, second):
    def one(collection, key):
        matches = [r for r in collection if (r["case"], r["seed"]) == tuple(key)]
        require(len(matches) == 1, "Missing or ambiguous selection")
        return matches[0]

    return [one(regressions, FIRST), one(items, second)]


def title(pick):
    for key, suffix in (("passed", "通过"), ("clean_pass", "无碰通过")):
        names = [
            name
            for name, ok in zip(("Landing", "Guard", "Tempo"), pick[key], strict=True)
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
                ("bias", 0.055001),
                ("waist", 0.016001),
                ("stance", 0.030001),
            )
        ),
        "Wrong forecast diagnostics",
    )
    trigger = diag["adaptive"]
    budget = diag["actuator_ms"]
    gate = diag["gate"]
    require(
        np.isin(gate, np.arange(9)).all()
        and np.all((diag["used_ms"] >= budget) & (diag["used_ms"] <= 20.0))
        and np.isin(diag["preview"], np.arange(-1, 6)).all(),
        "Invalid controller state",
    )
    retry = diag["retry"]
    require(
        np.isin(retry, (0, 1)).all()
        and np.all(gate[retry > 0] == 2)
        and np.all((diag["hazard"] >= 0) & (diag["hazard"] <= 1)),
        "Invalid recovery",
    )
    require(np.array_equal(trigger >= 0, gate > 0), "Missing gate")
    trigger = np.where((gate == 1) | (retry > 0), trigger, -1)
    require(
        np.all(
            (diag["long_hit"][diag["preview"] >= 0] >= 0)
            & (diag["adaptive"][diag["preview"] >= 0] < 0)
        ),
        "Invalid preview",
    )
    require(np.array_equal(diag["used_ms"], budget), "Unexpected adaptation")
    moving = diag["stage"] > 0
    held = diag["held"] == 1
    require(
        np.isin(diag["held"], (0, 1)).all()
        and np.isin(diag["constrained"], (0, 1)).all()
        and np.all(~held | ((diag["ordinal"] == 1) & moving & (role != "landing")))
        and np.array_equal(diag["constrained"], moving & ~held & (role == "tempo")),
        "Wrong drive selection",
    )
    if role != "landing":
        started = (diag["trigger"] >= 0) & (diag["skip"] == 0)
        number = np.cumsum(started)
        require(
            np.array_equal(number[moving], diag["ordinal"][moving]), "Wrong plan order"
        )
        risk = (
            (np.abs(diag["drift_mm"]) >= 60.0)
            | (diag["tilt_rad"] >= 0.24)
            | (diag["hazard"] >= 0.20)
        )
        expected_hold = started & (number == 1) & (diag["fore_mm"] < 0.0) & risk
        require(
            np.array_equal(
                held, np.maximum.accumulate(expected_hold) & (number == 1) & moving
            ),
            "Wrong first hold",
        )
    require(np.array_equal(moving & ~held, diag["compensated"]), "Wrong compensation")
    require(np.array_equal(diag["trigger"], trigger), "Wrong trigger")
    blocked = diag["skip"] == 5
    require(
        np.isin(diag["skip"], np.arange(6)).all()
        and np.isin(diag["locked"], (0, 1)).all()
        and np.all(
            (diag["trigger"][blocked] >= 0)
            & (diag["locked"][blocked] == 1)
            & (diag["stage"][blocked] == 0)
        ),
        "Unexpected same-lip refusal",
    )
    require(
        not np.any(
            (
                (diag["bias"] > 0)
                | (diag["ff"] > 0)
                | (diag["stance"] > 0)
                | (diag["waist"] > 0)
            )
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
    marks[:, 0] = diag["trigger"] >= 0
    marks[valid, 1] = diag["bias"][origin] > 1e-6
    marks[valid, 2] = diag["ff"][origin] > 1e-6
    marks[:, 3] = data["left_wall"] + data["right_wall"] > 0
    marks[:, 4] = retry > 0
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
    started = (diag["trigger"] >= 0) & (diag["skip"] == 0)
    require(
        np.all(diag["stage"][started] == 1)
        and np.all(diag["segments"][started] > 0)
        and np.all(
            (diag["second"][started] >= 0) & (diag["second"][started] <= 0.018001)
        )
        and np.all(diag["chosen_eta"][started] > 0),
        "Invalid trajectory",
    )
    knots = [
        dict(
            sent_ms=int(2 * i),
            difference_mrad=1000 * float(diag["second"][i]),
            eta_ms=float(diag["chosen_eta"][i]),
            confirm_ms=int(diag["prime_age"][i]),
            retry=bool(diag["retry"][i]),
            hazard=float(diag["hazard"][i]),
            compensated=bool(diag["compensated"][i]),
            fore_mm=float(diag["fore_mm"][i]),
            constrained=bool(diag["constrained"][i]),
            held=bool(diag["held"][i]),
            progress=float(diag["progress"][i]),
            dx900_m=float(diag["dx900"][i]),
            vx600_mps=float(diag["vx600"][i]),
            bus_ms=float(diag["used_ms"][i]),
        )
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
        retry_ms=event_times["retry"],
        fallback_plans=sum(k["retry"] and k["compensated"] for k in knots),
        gate_refusal_ms=(
            2 * np.flatnonzero((diag["gate"] > 1) & (diag["retry"] == 0))
        ).tolist(),
        blocked_ms=(2 * np.flatnonzero(diag["skip"] == 5)).tolist(),
        warning_count=len(event_times["warning"]),
        warning_ms=event_times["warning"],
        event_first_ms={k: ts[0] if ts else None for k, ts in event_times.items()},
        first_wall_ms=event_times["wall"][0] if event_times["wall"] else None,
        peak_sent_bias_mrad=float(diag["bias"].max()) * 1000,
        peak_received_bias_mrad=float(diag["bias"][origins].max(initial=0)) * 1000,
    )
    # Timeline samples are displayed at the end of a tick. They represent
    # the additional feedforward command, not measured motor output.
    command = np.zeros(len(data))
    installed = marks[:, 2]
    command[installed] = diag["ff"][data["packet_seq"][installed].astype(int) - 1]
    return meta, q, wall, marks, command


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
    condition = f"G1  软件在环     /     {pick['seed'].upper()}     /     {PROFILES.get(pick['profile'], '历史回归 · 组合扰动')}"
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
            for panel, (row, q, wall, events, ff) in enumerate(tracks):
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
                    if (
                        row["completed"]
                        and not row["passed"]
                        and row["max_lateral_m"] > 0.25
                    ):
                        status = f"未通过 · 横偏 {1000 * row['max_lateral_m']:.0f} mm"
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
                status_line = f"触发{int(events[:i, 0].sum())}次   前馈{2 * int(events[:i, 2].sum())} ms   峰值{ff[:i].max(initial=0):.2f} Nm"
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
                    plan = plans[-1]
                    drive = (
                        "基础前馈"
                        if plan["held"]
                        else "受限逆解"
                        if plan["constrained"]
                        else "常规逆解"
                    )
                    draw.text(
                        (left + 18, 95),
                        f"预警提前量 {plan['eta_ms']:.0f} ms",
                        font=font("b", 15),
                        fill=TEAL,
                    )
                    color = AMBER if plan["held"] else EVENT_COLORS[4]
                    draw.rounded_rectangle(
                        (left + WIDTH - 145, 92, left + WIDTH - 10, 121),
                        radius=5,
                        fill=color,
                    )
                    draw.text(
                        (left + WIDTH - 118, 95), drive, font=font("b", 16), fill=BG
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


def run(root, fonts, out, second):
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
    fallback = candidates(rows, cases, True)
    first, follow = choose(items, fallback, second)
    require(
        first["passed"][:2] == [False, True] and follow["passed"][:2] == [True, False],
        "Not a matched reversal",
    )
    require(
        len(items) == 50 and len(rows) == 630 and len(fallback) == 16,
        "Wrong Tempo cohort",
    )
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
        for n, pick in enumerate((first, follow), 1):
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
            delta_order=["guard_minus_landing", "tempo_minus_guard"],
            all_holdout_gaps={
                role: {
                    k: sum(r[k][i] for r in items)
                    for k in ("passed", "clean_pass", "fall", "stop")
                }
                for i, role in enumerate(ROLES)
            },
            candidates=items,
            regressions=fallback,
            second=second,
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
            event_rule="Warning is the sender trigger, including refusals. It does not prove execution. "
            "Bias and ff are received packet target changes >1e-6 rad and feedforward >1e-6 Nm at packet_seq-1, excluding idle/stop. "
            "Wall counts any foot. A timeline bin indicates any active tick in it. "
            "Counts at time t summarize all integrations completed by t.",
            knot_rule="For 700 ms after plan acceptance display estimated contact lead and drive mode. Guard and Tempo hold the base Tide feedforward for a guarded first plan. Otherwise Landing inverse or constrained Tempo inverse is active. The cumulative Nm value is peak absolute received feedforward command, not motor torque.",
            retry_rule="The blue bar marks a sender retry after missing preview. Remaining motion guards can still reject it.",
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
    parser.add_argument("--root", type=Path, default=Path("runs/g1_tempo/eval"))
    parser.add_argument("--fonts", type=Path, default=Path("/mnt/c/Windows/Fonts"))
    parser.add_argument("--output", type=Path, default=Path("review/g1-tempo"))
    parser.add_argument("--case", required=True)
    parser.add_argument("--seed", choices=SEEDS, required=True)
    args = parser.parse_args()
    run(args.root, args.fonts, args.output, (args.case, args.seed))
