"""Compare synchronous Relay, synchronous Rebound and Rebound with recorded latency on identical routes."""
from __future__ import annotations

import argparse
from itertools import combinations
import json
from pathlib import Path
import tempfile

import numpy as np

from tools.fusion_demo import PROFILES
from tools.lead_demo import FPS, HEIGHT, SIZE, TAIL, WIDTH, encode
from tools.servo_stress import require
from tools.step_data import check, sha

ROLES = ("relay", "rebound", "timed")
LABELS = ("Relay   同步", "Rebound   同步", "Rebound   时延回灌")
SEEDS = ("s1", "s2")
EVENT_NAMES = ("wall", "unload", "balance", "fallback")
EVENT_LABELS = ("触壁", "卸载", "平衡修正", "降级至 Lead")
EVENT_COLORS = ("#ffbe62", "#fa8499", "#51eed5", "#98b1ff")
RULE = (
    "Post-hoc illustration from 30 new matched gap triples. Prefer opposite pass outcomes for changing "
    "the controller at fixed synchronous timing, then for adding recorded delays to Rebound. Next consider "
    "both directions with clean pass as a secondary outcome, both transitions, number of changed pass and "
    "clean-pass outcomes, visibility of a timed stop, distinct courses, matching profile, then seed and "
    "case ID ascending. Order the clips by controller change and then timing change, gains first."
)
RULE_ZH = (
    "从全部 30 组同场景同种子的新路线双沟试验中事后选两例。优先展示同步控制策略切换带来的一次通过改善与一次退化，"
    "其次按同样原则展示加入记录时延后的通过变化。再以无碰通过补充方向变化，优先覆盖两种切换、更多通过及无碰通过变化、"
    "时延组停机、不同路线和相同工况。并列按种子和工况编号升序。按同步策略变化、时延变化依次排序，改善在前。"
    "选例用于观察过程，完整统计覆盖全部 30 组。"
)


def candidates(rows, cases):
    index = {(r["actor"], r["case"]): r for r in rows}
    require(len(index) == len(rows), "Duplicate trial")
    gaps = sorted((c for c in cases if c["split"] == "holdout" and c["scene"] == "gap"), key=lambda c: c["case"])
    require(len(gaps) == len({c["case"] for c in gaps}) == 15, "Expected 15 distinct gap conditions")
    result = []
    for seed in SEEDS:
        for case in gaps:
            tracks = [index.get((role+"_"+seed, case["case"])) for role in ROLES]
            require(all(r and all(r.get(k) == v for k, v in case.items()) for r in tracks), "Mismatched trial")
            require(all(r["clean_pass"] == (r["passed"] and not (r["wall"] or r["pit"]))
                        and not (r["passed"] and (r["fall"] or r["stop"])) for r in tracks), "Invalid outcome")
            profile = "noise" if case.get("stress") else case["profile"]
            flags = {k: [r[k] for r in tracks] for k in ("passed", "clean_pass", "stop", "fall")}
            result.append(dict(seed=seed, case=case["case"], course=case["course"], profile=profile, **flags,
                               delta_pass=[flags["passed"][j]-flags["passed"][j-1] for j in (1, 2)],
                               delta_clean=[flags["clean_pass"][j]-flags["clean_pass"][j-1] for j in (1, 2)]))
    require(len({r["course"] for r in result}) == 5
            and len({(r["seed"], r["profile"], r["course"]) for r in result}) == 30
            and {r["profile"] for r in result} == set(PROFILES), "Incomplete course matrix")
    return result


def choose(items):
    def direction(x):
        return tuple(p or c for p, c in zip(x["delta_pass"], x["delta_clean"], strict=True))

    def rank(pair):
        a, b = pair
        both = direction(a)+direction(b)
        return (a["delta_pass"][0]*b["delta_pass"][0] < 0, a["delta_pass"][1]*b["delta_pass"][1] < 0,
                1 in both and -1 in both, all(any(both[j::2]) for j in (0, 1)),
                sum(map(abs, a["delta_pass"]+b["delta_pass"])), sum(map(abs, a["delta_clean"]+b["delta_clean"])),
                any(r["stop"][2] for r in pair), a["course"] != b["course"], a["profile"] == b["profile"])

    ordered = sorted(items, key=lambda x: (x["seed"], x["case"]))
    return sorted(max(combinations(ordered, 2), key=rank), key=direction, reverse=True)


def title(pick):
    for key, suffix in (("passed", "通过"), ("clean_pass", "无碰通过")):
        names = [name for name, ok in zip(("Relay 同步组", "Rebound 同步组", "时延组"), pick[key], strict=True) if ok]
        if len(names) == 1:
            return f"仅 {names[0]}{suffix}"
        if len(names) == 2:
            return f"{names[0]}与{names[1]}{suffix}"
    if all(pick["clean_pass"]):
        return "三组均无碰通过"
    return "三组均通过，均有接触" if all(pick["passed"]) else "三组均未通过"


def outcome(row):
    if row["stop"]:
        return "停机且跌倒" if row["fall"] else "停机"
    if row["fall"]:
        return "跌倒"
    if not row["passed"]:
        return "未通过"
    if row["clean_pass"]:
        return "无碰通过"
    return "触底通过" if row["pit"] else "触壁通过"


def timeline(raw, data, row):
    """Check every 2 ms sample, including asynchronous stops, before decimating for display."""
    n = row["ticks"]
    require(n > 0 and raw.shape == (n+1, 37) and len(data) == n and np.isfinite(raw).all()
            and all(np.isfinite(data[k]).all() for k in data.dtype.names)
            and np.allclose(raw[:, 0], np.arange(n+1)/500, atol=1.e-8, rtol=0)
            and np.allclose(raw[1:, :4], np.column_stack([data[k] for k in ("t", "x", "y", "z_pelvis")]),
                            atol=1.e-8, rtol=0)
            and np.allclose(np.linalg.norm(raw[:, 4:8], axis=1), 1., atol=1.e-8, rtol=0), "Pose mismatch")
    flags = ("left_wall", "right_wall", "left_pit", "right_pit", "survived", "stop")
    require(all(np.isin(data[k], [0, 1]).all() for k in flags), "Non-binary event")
    wall = (data["left_wall"]+data["right_wall"]) > 0
    pit = (data["left_pit"]+data["right_pit"]) > 0
    stop = data["stop"] > 0
    fell = data["survived"] == 0
    require(not (stop[:-1] | fell[:-1]).any() and bool(fell[-1]) == row["fall"] and bool(stop[-1]) == row["stop"]
            and bool(wall.any()) == row["wall"] and bool(pit.any()) == row["pit"], "Event mismatch")
    # applied_age_us measures age at the start of each physics tick. The initial idle command,
    # and damping after a stop, have no policy observation whose age should appear on the plot.
    valid = (data["applied_seq"] > 0) & ~stop
    age = data["applied_age_us"]
    require(np.all(age[valid] >= 0) and np.all(age[valid] <= np.flatnonzero(valid)*2000)
            and np.all(age[valid] % 2000 == 0), "Impossible applied command age")
    peak = np.maximum.accumulate(np.r_[-1, np.where(valid, age/1000, -1)]).astype(int)
    return raw[:, 1:], np.r_[0, np.cumsum(wall)], peak


def applied_events(data, diag):
    """Associate effects with applied packets, excluding results that were computed but discarded."""
    n = len(data)
    require(len(diag) == n and np.array_equal(diag["tick"], np.arange(n))
            and np.array_equal(diag["now_us"], 2000*np.arange(n))
            and all(np.isfinite(diag[k]).all() for k in diag.dtype.names)
            and all(np.isin(diag[k], [0, 1]).all() for k in ("posted", "adopted", "fallback")),
            "Invalid diagnostic clock or event")
    posts = np.flatnonzero(diag["posted"])
    accepts = np.flatnonzero(diag["adopted"])
    valid = np.flatnonzero((data["applied_seq"] > 0) & (data["stop"] == 0))
    slots = diag["slot"][posts]
    seq = diag["seq"][accepts]
    applied = data["applied_seq"][valid]
    require(all(np.all((v > 0) & (v % 1 == 0)) and np.all(np.diff(v) > 0) for v in (slots, seq))
            and np.isin(seq, slots).all() and np.isin(applied, seq).all()
            and np.all(np.diff(applied) >= 0), "Applied sequence was never accepted")
    # A late return and the dispatch of another job can occupy the same tick.
    # Match by slot ID across both stages, never by their positions in the files.
    origin = posts[np.searchsorted(slots, applied)]
    adopted = accepts[np.searchsorted(seq, applied)]
    require(np.all(origin <= adopted) and np.all(adopted <= valid)
            and np.array_equal(data["applied_age_us"][valid], 2000*valid-diag["source_us"][origin]),
            "Applied action source mismatch")
    events = np.zeros((n, len(EVENT_NAMES)), dtype=bool)
    events[:, 0] = (data["left_wall"]+data["right_wall"]) > 0
    for j, key in enumerate(EVENT_NAMES[1:], 1):
        events[valid, j] = diag[key][origin] > 1.e-6
    return events


def track(root, row, gaps):
    from tools.eval_stride import verify_command

    for k, digest in (("csv", "csv_sha256"), ("pose", "pose_sha256"),
                      ("servo_file", "servo_sha256"), ("diag", "diag_sha256")):
        check(root/row[k], row[digest])
    verify_command(root/row["csv"], row, gaps)
    raw = np.fromfile(root/row["pose"], dtype="<f8").reshape(-1, 37)
    data = np.genfromtxt(root/row["csv"], delimiter=",", names=True, ndmin=1)
    q, wall, peak = timeline(raw, data, row)
    diag = np.genfromtxt(root/row["diag"], delimiter=",", names=True, ndmin=1)
    events = applied_events(data, diag)
    meta = dict(row, pose_samples=len(raw), wall_ms=2*int(wall[-1]),
                first_wall_ms=int(np.argmax(wall > 0))*2 if wall[-1] else None,
                event_ms={key: 2*int(events[:, j].sum()) for j, key in enumerate(EVENT_NAMES)},
                peak_valid_applied_age_ms=int(peak[-1]) if peak[-1] >= 0 else None)
    return meta, q, wall, peak, events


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
    count = (terminal+stride-1)//stride + TAIL
    widths = " / ".join(f"{100*(b-a):g}" for a, b in gaps)
    speed = tracks[0][0]["speed_cm_s"]/100
    geometry = f"双沟 {widths} cm    ·    目标 {speed:.2f} m/s"
    condition = f"G1  软件在环     /     {pick['seed'].upper()}     /     {PROFILES[pick['profile']]}"
    cache = {}
    with mj.Renderer(model, height=HEIGHT, width=WIDTH, max_geom=1400) as renderer:
        for f in range(count):
            tick = min(terminal, f*stride)
            image = Image.new("RGB", SIZE, BG)
            draw = ImageDraw.Draw(image)
            line(draw, 13, SIZE[0]-13, 7, f"双沟选例  {chapter:02d}    /    {title(pick)}", condition,
                 font("b", 22), font("r", 17))
            for panel, (row, q, wall, peak, events) in enumerate(tracks):
                left = 12 + panel*(WIDTH+8)
                i = min(tick, row["ticks"])
                done = i == row["ticks"]
                if panel not in cache:
                    data.qpos[:] = q[i]
                    mj.mj_forward(model, data)
                    xy = q[max(0, i-58):i+59, :2].mean(axis=0)
                    cam = camera("triple", "", i/500, *xy)
                    cam.elevation, cam.distance = -15, 3.51
                    cam.lookat[2] = .63 + .55*min(0, q[i, 2]-.69)
                    renderer.update_scene(data, camera=cam, scene_option=opts)
                    for flag in (mj.mjtRndFlag.mjRND_SHADOW, mj.mjtRndFlag.mjRND_FOG):
                        renderer.scene.flags[flag] = 1
                    decorate(renderer.scene, props)
                    shot = Image.fromarray(renderer.render())
                    if done:
                        cache[panel] = shot
                else:
                    shot = cache[panel]
                draw.rectangle((left, 44, left+WIDTH-1, 118+HEIGHT), BAND)
                image.paste(shot, (left, 82))
                status = f"前进 {q[i, 0]-q[0, 0]:.2f} m"
                if done:
                    status = f"{outcome(row)}  {i/500:.3f} s"
                line(draw, left+10, left+WIDTH-10, 50, LABELS[panel], status,
                     font("b", 17), font("r", 16), WHITE, (TEAL if row["passed"] else AMBER) if done else MUTED)
                age = f"指令年龄峰值 {peak[i]} ms" if peak[i] >= 0 else "尚无生效指令"
                contact = f"累计触壁 {2*int(wall[i])} ms" if wall[i] else "未触壁"
                line(draw, left+10, left+WIDTH-10, HEIGHT+87, age, contact,
                     font("r", 16), font("r", 16), WHITE, AMBER if wall[i] else MUTED)
                # Each 2 ms tick paints its bin on the common chapter clock. Simultaneous feet count once.
                y = HEIGHT+66
                draw.rectangle((left, y, left+WIDTH-1, y+19), BAND)
                for j, color in enumerate(EVENT_COLORS):
                    start_y = y+5*j
                    draw.rectangle((left, start_y, left+WIDTH-1, start_y+3), LINE)
                    for x in np.unique(np.flatnonzero(events[:i, j])*WIDTH//terminal):
                        draw.line((left+int(x), start_y, left+int(x), start_y+3), color)
                x = left+min(WIDTH-1, i*WIDTH//terminal)
                draw.line((x, y, x, y+19), WHITE)
                if done and i < terminal:
                    draw.rectangle((left+9, 92, left+101, 120), BG)
                    draw.text((left+19, 95), "末帧定格", font=font("b", 16), fill=WHITE)
            line(draw, 13, SIZE[0]-13, HEIGHT+121, geometry, f"{tick/500:.2f} / {terminal/500:.2f} s",
                 font("r", 17), font("m", 19), MUTED, WHITE)
            x = 395
            for label, color in zip(EVENT_LABELS, EVENT_COLORS, strict=True):
                draw.rectangle((x, HEIGHT+131, x+10, HEIGHT+140), color)
                draw.text((x+17, HEIGHT+121), label, fill=WHITE, font=font("r", 17))
                x += 44+round(font("r", 17).getlength(label))
            draw.rectangle((12, SIZE[1]-11, SIZE[0]-13, SIZE[1]-8), BAND)
            draw.rectangle((12, SIZE[1]-11, 12+round((SIZE[0]-25)*tick/terminal), SIZE[1]-8), TEAL)
            image.save(frames/f"{start+f:04d}.png", compress_level=1)
    return count


def run(root, fonts, out):
    from tools.showcase_media import Typeface

    summary, matrix = root/"summary.json", root/"matrix.json"
    identifier, digest = sha(summary), sha(matrix)
    report, spec = [json.loads(p.read_bytes()) for p in (summary, matrix)]
    require(report["complete"] and report["matrix_sha256"] == digest, "Incomplete campaign")
    protocol = spec["protocol"]
    cases = protocol["cases"]
    actors = {f"{a}_{s}" for a in protocol["arms"] for s in protocol["seeds"]}
    rows = report["episodes"]
    index = {(r["actor"], r["case"]): r for r in rows}
    require(tuple(protocol["seeds"]) == SEEDS and set(report["actors"]) == actors
            and len(index) == len(rows) == len(actors)*len(cases)
            and set(index) == {(a, c["case"]) for a in actors for c in cases}, "Missing evaluated trajectories")
    items = candidates(rows, cases)
    font = Typeface(fonts)
    out.mkdir(parents=True, exist_ok=True)
    gif, manifest = out/"comparison.gif", out/"demo.json"
    require(not gif.exists() and not manifest.exists(), "Choose a new output path")
    with tempfile.TemporaryDirectory() as local, tempfile.TemporaryDirectory(dir=out) as stage:
        frames, target = Path(local), Path(stage)/gif.name
        total, chapters, episodes = 0, [], []
        for n, pick in enumerate(choose(items), 1):
            names = [role+"_"+pick["seed"] for role in ROLES]
            info = spec["scenes"][pick["course"]]
            scene = root/(pick["course"]+".mjb")
            check(scene, info["sha256"])
            gaps = info["gaps_m"]
            tracks = [track(root, index[name, pick["case"]], gaps) for name in names]
            require(all(np.array_equal(q[0], tracks[0][1][0]) for _, q, *_ in tracks), "Different starting poses")
            print(title(pick), pick, flush=True)
            count = render(scene, gaps, tracks, frames, total, n, pick, font)
            chapters.append(dict(title=title(pick), actors=names, results=[outcome(r) for r, *_ in tracks],
                                 selection=pick, start_frame=total, frames=count, gaps_m=gaps, scene_sha256=sha(scene)))
            episodes.extend(r for r, *_ in tracks)
            total += count
        verified = encode(frames, target, total)
        check(summary, identifier)
        check(matrix, digest)
        scripts = [Path(__file__), *(Path("tools")/f"{name}.py" for name in
                   ("lead_demo", "fusion_demo", "eval_stride", "foothold_demo", "showcase_render", "showcase_media"))]
        result = dict(
            roles=ROLES, labels=LABELS, selection_rule=RULE, selection_rule_zh=RULE_ZH,
            delta_order=["rebound_minus_relay", "timed_minus_rebound"],
            all_holdout_gaps={role: {k: sum(r[k][i] for r in items) for k in ("passed", "clean_pass", "fall", "stop")}
                              for i, role in enumerate(ROLES)},
            candidates=items, chapters=chapters, episodes=episodes,
            binaries=protocol["native"], timing_sha256=protocol["timing_sha256"],
            clock=protocol["clock"]["timed"], timing_rule=protocol["timing"],
            summary_sha256=identifier, matrix_sha256=digest, scripts={p.name: sha(p) for p in scripts},
            files={gif.name: sha(target)}, fps=FPS, size=SIZE, frames=total, seconds=total/FPS, verification=verified,
            frame_rule="500 Hz qpos including t=0, every 50th sample. Hold each measured terminal pose.",
            terminal_rule="Displayed times refer to recorded poses at tick end, including the final damping step.",
            tail_hold_s=TAIL/FPS, wall_rule="2 ms per tick with either foot touching a wall.",
            event_rule="Join posted slot to adopted seq to applied_seq. Count unload and balance over 1e-6 rad "
                       "and fallback only while their targets are in effect. Overlap between tracks is allowed.",
            event_colors=dict(zip(EVENT_NAMES, EVENT_COLORS, strict=True)),
            age_rule="Running maximum of applied_age_us over ticks with applied_seq > 0 and stop == 0, in ms.")
        (Path(stage)/manifest.name).write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)+"\n",
                                              encoding="utf-8", newline="\n")
        target.rename(gif)
        (Path(stage)/manifest.name).rename(manifest)
    print(gif, gif.stat().st_size, verified)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("runs/g1_rebound/eval"))
    parser.add_argument("--fonts", type=Path, default=Path("/mnt/c/Windows/Fonts"))
    parser.add_argument("--output", type=Path, default=Path("review/g1-rebound"))
    args = parser.parse_args()
    run(args.root, args.fonts, args.output)
