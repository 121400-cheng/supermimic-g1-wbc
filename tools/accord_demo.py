"""Render matched Release, Paired, Accord traces and packet-aligned timing."""

from __future__ import annotations

import argparse
from functools import cache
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
from tools.pact_demo import PROFILES, bins, joint_steps, torque

ROLES = ("release", "paired", "accord")
LABELS = ("Release  支撑切换", "Paired  双端补偿", "Accord  联合预测")
SEEDS = ("s1", "s2")
EVENT_NAMES = ("warning", "bias", "ff", "wall", "changed", "shaped")
EVENT_LABELS = ("触发规划", "收到偏置", "实装前馈", "实际触壁", "收端修正", "发端卸力")
EVENT_COLORS = ("#ffbe62", "#51eed5", "#aeaeff", "#ff859f", "#86c3ff", "#d6f77d")
RULE = "Post-hoc win and loss for Accord on two matched holdouts. Prefer opposite pass changes versus Release, both adjacent transitions represented, common seed and course, then more jitter or stress profiles. Ties by seed and case. Preserve all 50 holdout and 26 regression outcomes."
RULE_ZH = "事后从 50 组同场新工况中选择 Accord 通过和失败各一例。依次优先相对 Release 一得一失、覆盖两段相邻对照、相同种子与路线、更多抖动或压力场景。并列按种子与工况编号升序。另列全部 26 组回归。"


def choose(items):
    def rank(pair):
        a, b = pair
        return (
            a["delta_pass"] == 1 and b["delta_pass"] == -1,
            all(a["transitions"][j] or b["transitions"][j] for j in (0, 1)),
            a["seed"] == b["seed"],
            a["course"] == b["course"],
            sum(c["profile"] in ("jitter", "stress") for c in pair),
        )

    rows = sorted(items, key=lambda x: (x["seed"], x["case"]))
    pairs = [(a, b) for a in rows if a["passed"][2] for b in rows if not b["passed"][2]]
    require(bool(pairs), "Need a win and loss")
    return max(pairs, key=rank)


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


def title(pick):
    for key, suffix in (("passed", "通过"), ("clean_pass", "无碰通过")):
        names = [
            name
            for name, ok in zip(("Release", "Paired", "Accord"), pick[key], strict=True)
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
    require(
        not diag["held"].any()
        and not diag["constrained"].any()
        and np.array_equal(moving, diag["compensated"]),
        "Wrong compensation",
    )
    require(
        np.all((diag["mix"] >= 0.0) & (diag["mix"] <= 1.0))
        and np.all(diag["feasible"] <= diag["tested"])
        and np.all(diag["tested"] <= 21)
        and np.isin(
            diag["variant"],
            list(range(12)) + [40, 41, 42, 44, 45, 46, 48, 49, 50],
        ).all(),
        "Invalid plan search",
    )
    started = (diag["trigger"] >= 0) & (diag["skip"] == 0)
    number = np.cumsum(started)
    coordinated = role in ("paired", "accord")
    require(
        np.array_equal(number[moving], diag["ordinal"][moving])
        and np.all(diag["search"][moving] == 2)
        and np.all(diag["use_rx"][moving] == 1)
        and np.all(diag["mix"][moving & (number > 1)] == 1),
        "Wrong plan order",
    )
    require(
        np.all(diag["wrenchOn"][started] == 1)
        and np.all(diag["newRx"][moving] == coordinated)
        and not diag["riskOn"].any()
        and np.all(diag["ends"][started] == coordinated)
        and np.all(diag["installOn"][started] == (role == "accord"))
        and np.all(diag["firstPlan"][started] == (number[started] == 1))
        and np.all(
            (diag["shadowValid"][started] == 1) | (diag["shadowValid"][started] == 0)
        ),
        "Unexpected planning configuration",
    )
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
    authority, sent, incoming, installed = torque(diag)
    require(
        np.all(abs(sent) <= abs(authority) + 1.0e-6)
        and np.all(sent * authority >= 0)
        and np.all(abs(authority) <= [4.00001, 4.00001, 3.00001]),
        "Greater sender authority",
    )
    shaped = np.max(abs(authority - sent), axis=1) > 1.0e-6
    require(
        np.array_equal(diag["txActive"], moving & (budget > 0) & coordinated)
        and np.allclose(diag["ff"], np.max(abs(sent), axis=1), rtol=0, atol=1.0e-6)
        and np.all(diag["txActive"][shaped] == 1),
        "Unexpected sender",
    )
    require(
        np.array_equal(packet, diag["packet"])
        and np.array_equal(diag["fresh"], np.diff(packet, prepend=0) > 0)
        and np.array_equal(diag["arrival_ms"][valid], 2 * (valid - origin))
        and np.allclose(incoming[valid], sent[origin], rtol=0, atol=1e-6),
        "Receiver packet mismatch",
    )
    require(
        np.all(abs(installed) <= abs(incoming) + 1.0e-6)
        and np.all(installed * incoming >= 0)
        and np.all(abs(incoming) <= [4.00001, 4.00001, 3.00001]),
        "Greater torque authority",
    )
    require(
        np.array_equal(diag["receiving"][valid], moving[origin]),
        "Unexpected receiver",
    )
    changed = np.max(abs(incoming - installed), axis=1) > 1.0e-6
    require(
        not np.any(changed & (diag["receiving"] == 0)), "Correction outside authority"
    )
    marks = np.zeros((n, len(EVENT_NAMES)), bool)
    marks[:, 0] = diag["trigger"] >= 0
    marks[valid, 1] = diag["bias"][origin] > 1e-6
    marks[valid, 2] = np.max(abs(installed[valid]), axis=1) > 1e-6
    marks[:, 3] = data["left_wall"] + data["right_wall"] > 0
    marks[valid, 4] = changed[valid]
    marks[:, 5] = shaped
    return marks


def knee_error(diag, raw):
    """Post-integration qpos minus the currently applied full joint target."""
    ticks = np.flatnonzero(diag["receiving"] > 0)
    sender = diag["packet"][ticks].astype(int) - 1
    require(np.all((sender >= 0) & (sender <= ticks)), "Invalid installation tick")
    for j in "HKA":
        require(
            np.array_equal(diag["cmd" + j][sender], diag["installed" + j][ticks]),
            "Installed target mismatch",
        )
    side = diag["leg"][sender].astype(int)
    require(np.isin(side, (0, 1)).all(), "Wrong installed leg")
    err = np.full(len(diag), np.nan)
    err[ticks] = 1000.0 * (raw[ticks + 1, 11 + side * 6] - diag["installedK"][ticks])

    def rmse(values):
        return float(np.sqrt(np.mean(values**2))) if len(values) else None

    window = None
    if (
        len(ticks) >= 80
        and np.all(np.diff(ticks[:80]) == 1)
        and np.all(side[:80] == side[0])
        and np.all(diag["ordinal"][sender[:80]] == 1)
    ):
        window = rmse(err[ticks[:80]])
    return err, dict(
        knee_installed_rmse_mrad=rmse(err[ticks]),
        knee_window_160ms_mrad=window,
        received_ticks=len(ticks),
    )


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
            variant=int(diag["variant"][i]),
            tested=int(diag["tested"][i]),
            feasible=int(diag["feasible"][i]),
            mix=float(diag["mix"][i]),
            rise_ms=float(diag["rise"][i]),
            clearance_mm=float(diag["chosenZ"][i]),
            progress=float(diag["progress"][i]),
            dx900_m=float(diag["dx900"][i]),
            vx600_mps=float(diag["vx600"][i]),
            bus_ms=float(diag["used_ms"][i]),
            pelvis_prediction_mm=float(diag["shadowLift"][i])
            if diag["shadowValid"][i]
            else None,
            predicted_support_utilization=float(diag["shadowRatio"][i])
            if diag["shadowValid"][i]
            else None,
            install_on=bool(diag["installOn"][i]),
            dual=bool(diag["ends"][i]),
            predicted_knee_nm=float(diag["predictedK"][i])
            if diag["installOn"][i]
            else None,
            install_veto=int(diag["installVeto"][i]),
            wrench_veto=int(diag["wrenchVeto"][i]),
            height_veto=int(diag["heightVeto"][i]),
        )
        for i in np.flatnonzero(started)
    ]
    authority, sent, incoming, installed = torque(diag)
    valid = (data["applied_seq"] > 0) & (data["stop"] == 0)
    incoming[~valid] = installed[~valid] = 0.0
    command = np.max(abs(installed), axis=1)
    # Compare to pre-shaping authorization on the same packet. A held
    # packet can keep changing at RX, while skipped packets have no impact.
    arrived_authority = np.zeros_like(authority)
    origin = data["packet_seq"][valid].astype(int) - 1
    arrived_authority[valid] = authority[origin]
    leg = np.full(len(data), -1.0)
    leg[valid] = diag["leg"][origin]
    step = joint_steps(installed, leg)
    reduction = np.max(abs(arrived_authority - installed), axis=1)
    knee, diagnostics = knee_error(diag, raw)
    meta = dict(
        row,
        **diagnostics,
        planned_knots=knots,
        pose_samples=len(raw),
        wall_ms=2 * int(wall[-1]),
        bias_ms=2 * len(event_times["bias"]),
        ff_ms=2 * len(event_times["ff"]),
        peak_received_ff_nm=float(command.max()),
        peak_authorized_ff_nm=float(abs(authority).max()),
        peak_sent_ff_nm=float(abs(sent).max()),
        peak_arrived_ff_nm=float(abs(incoming).max()),
        shaped_ms=2 * len(event_times["shaped"]),
        sender_veto_joint_ticks=int(diag["txVeto"].sum()),
        receiver_veto_joint_ticks=int(diag["reclip"].sum()),
        max_sender_reduction_nm=float(abs(authority - sent).max()),
        incoming_step_nm=float(joint_steps(incoming, leg).max()),
        installed_step_nm=float(step.max()),
        changed_ms=2 * len(event_times["changed"]),
        max_receiver_reduction_nm=float(abs(incoming - installed).max()),
        max_total_reduction_nm=float(reduction.max()),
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
    return (
        meta,
        q,
        wall,
        marks,
        np.column_stack((step, knee)),
    )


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
    profile = PROFILES.get(pick["profile"], "历史回归")
    if pick["profile"] == "regression":
        profile += " · " + PROFILES.get(pick["case"].split("_")[-1], "动态与排队")
    flags = tracks[0][0]["flags"]

    def milliseconds(name):
        return int(flags[flags.index("--" + name + "-ms") + 1])

    bus = milliseconds("actuator")
    jitter = milliseconds("jitter")
    transit = f"{bus}±{jitter}" if jitter else str(bus)
    same = tracks[1][0]["pose_sha256"] == tracks[2][0]["pose_sha256"]
    condition = f"G1 仿真 · {pick['seed'].upper()} · 总线 {transit} ms · {profile}"
    if same:
        condition += " · 中右两路姿态逐拍一致"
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
                font("b", 21),
                font("r", 16),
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
                peak = ff[:i, 0].max(initial=0.0)
                knee = ff[:i, 1]
                recorded = knee[np.isfinite(knee)]
                value = f"{np.sqrt(np.mean(recorded**2)):.1f}" if len(recorded) else "—"
                status_line = f"膝 RMSE {value} mrad  跳变 {peak:.2f} Nm"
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
                    start_y = y + 4 * j
                    draw.rectangle((left, start_y, left + WIDTH - 1, start_y + 2), LINE)
                    for x in bins(events, i, j, terminal):
                        draw.line(
                            (left + int(x), start_y, left + int(x), start_y + 2), color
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
                    ratio = plan["predicted_support_utilization"]
                    drive = "支撑预测缺失"
                    if ratio is not None:
                        drive = (
                            f"预计支撑利用率 {ratio:.0%}"
                            if ratio < 9.99
                            else "预计利用率 ≥999%"
                        )
                    draw.text(
                        (left + 18, 95),
                        f"规划提前量 {plan['eta_ms']:.0f} ms",
                        font=font("b", 15),
                        fill=TEAL,
                    )
                    color = AMBER if plan["install_on"] else EVENT_COLORS[4]
                    draw.rounded_rectangle(
                        (left + WIDTH - 172, 92, left + WIDTH - 10, 121),
                        radius=5,
                        fill=color,
                    )
                    draw.text(
                        (left + WIDTH - 165, 95), drive, font=font("b", 15), fill=BG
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
            x = 337
            for label, color in zip(EVENT_LABELS, EVENT_COLORS, strict=True):
                draw.rectangle((x, HEIGHT + 131, x + 10, HEIGHT + 140), color)
                draw.text((x + 17, HEIGHT + 121), label, fill=WHITE, font=font("r", 16))
                x += 28 + round(font("r", 16).getlength(label))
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
    fallback = candidates(rows, cases, True)
    first, follow = choose(items)
    matches = [(r["case"], r["seed"]) for r in (first, follow)]
    require(
        len(items) == 50 and len(rows) == 560 and len(fallback) == 26,
        "Wrong Accord cohort",
    )
    font = cache(Typeface(fonts))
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
                    paired_accord_pose_equal=tracks[1][0]["pose_sha256"]
                    == tracks[2][0]["pose_sha256"],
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
                    "strata_demo",
                    "pact_demo",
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
            delta_order=["paired_minus_release", "accord_minus_paired"],
            all_holdout_gaps={
                role: {
                    k: sum(r[k][i] for r in items)
                    for k in ("passed", "clean_pass", "fall", "stop")
                }
                for i, role in enumerate(ROLES)
            },
            candidates=items,
            regressions=fallback,
            matches=matches,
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
            terminal_rule="Wall time is integration end. Trigger, received bias, sender shaping and feedforward times use tick start.",
            tail_hold_s=TAIL / FPS,
            wall_rule="2 ms per tick with either foot touching a wall.",
            event_rule="Sender triggers include refusals. Shaping compares original authority with sent effort at tick start. Packet sequence identifies installed bias, feedforward and receiver corrections, including holds. Thresholds are 1e-6 rad or Nm. Installation excludes stop and idle ticks.",
            knot_rule="For 700 ms show the planned contact lead and shadow estimate of peak support utilization over 200 ms. The latter takes the maximum of normalized tangential force, roll and pitch moments under modeled preload, with a sentinel for loss of load. It is not a measured force. Amber marks an installation-aware forecast. Peak jump is the largest absolute 2 ms change in installed feedforward on a single joint. Knee RMSE accumulates post-step position minus installed full knee target over receiving ticks, including holds. The first 160 ms is also reported separately when continuous.",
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
    parser.add_argument("--root", type=Path, default=Path("/tmp/g1_accord/eval"))
    parser.add_argument("--fonts", type=Path, default=Path("/mnt/c/Windows/Fonts"))
    parser.add_argument("--output", type=Path, default=Path("review/g1-accord"))
    args = parser.parse_args()
    run(args.root, args.fonts, args.output)
