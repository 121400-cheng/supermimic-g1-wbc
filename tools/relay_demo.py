"""Verified side-by-side Lead, Horizon and Relay examples from the complete new gap panel."""

from __future__ import annotations

import argparse
from itertools import combinations
from pathlib import Path
import shutil
import tempfile

from tools import eval_relay as ev
from tools.eval_ascent import dump
from tools.fusion_demo import PROFILES, outcome
from tools.lead_demo import FPS, HEIGHT, SIZE, TAIL, WIDTH, encode
from tools.servo_stress import require
from tools.step_data import check, sha

ROLES = ("lead", "horizon", "relay")
NAMES = ("Lead", "Horizon", "Relay")
LABELS = ("Lead   原策略", "Horizon   三项全开", "Relay   切换与约束")
RULE = (
    "Post-hoc examples from all 30 matched holdout gap triples. Maximize the number of references "
    "with both a Relay pass gain and loss in the two clips, then with clean pass as tiebreaker. "
    "Next prefer opposite changes across any references, more changed pass and clean-pass outcomes, "
    "unanimous success and failure if tied, identical profile, different courses, noise and combined "
    "counts. Break ties by ascending seed and case ID. Show the higher net Relay gain first."
)
RULE_ZH = (
    "从全部 30 组三路同种子新双沟记录中事后选两例。优先让 Relay 相对更多参考组各有一次通过改善和一次退化，"
    "再用无碰通过补充。然后优先覆盖两种方向，依次比较通过和无碰通过变化数、能否覆盖全过和全败、"
    "相同工况、不同路线、噪声场数和组合扰动场数。并列按种子和工况编号升序，Relay 净增更多的一例在前。"
    "示例不能替代全部 30 组统计。"
)


def candidates(report, cases):
    rows = {(r["actor"], r["case"]): r for r in report["episodes"]}
    require(len(rows) == len(report["episodes"]), "Duplicate trajectory")
    items = []
    for seed in ev.SEEDS:
        for c in sorted(cases, key=lambda c: c["case"]):
            if c["split"] != "holdout" or c["scene"] != "gap":
                continue
            key = c["case"]
            tracks = [rows.get((f"{role}_{seed}", key)) for role in ROLES]
            require(all(r and all(r.get(k) == v for k, v in c.items()) for r in tracks), "Mismatched trial")
            passed = [r["passed"] for r in tracks]
            clean = [r["clean_pass"] for r in tracks]
            require(all(r["clean_pass"] == (r["passed"] and not (r["wall"] or r["pit"])) for r in tracks),
                    "Incorrect contact label")
            items.append(dict(seed=seed, case=key, course=c["course"],
                              profile="noise" if c.get("stress") else c["profile"],
                              passed=passed, clean_pass=clean,
                              delta_pass=[passed[2]-p for p in passed[:2]],
                              delta_clean=[clean[2]-p for p in clean[:2]]))
    require(len(items) == 30, "Expected 30 matched holdout gaps")
    return items


def choose(items):
    def direction(x):
        return [p or c for p, c in zip(x["delta_pass"], x["delta_clean"], strict=True)]

    def opposite(a, b):
        return sum(x*y < 0 for x, y in zip(a, b, strict=True))

    def rank(pair):
        a, b = pair
        changes = direction(a)+direction(b)
        return (opposite(a["delta_pass"], b["delta_pass"]), opposite(direction(a), direction(b)),
                -1 in changes and 1 in changes,
                sum(map(abs, a["delta_pass"]+b["delta_pass"])), sum(map(abs, a["delta_clean"]+b["delta_clean"])),
                sorted(sum(x["passed"]) for x in pair) == [0, 3],
                a["profile"] == b["profile"], a["course"] != b["course"],
                sum(r["profile"] == "noise" for r in pair), sum(r["profile"] == "combined" for r in pair))

    return sorted(max(combinations(items, 2), key=rank), key=lambda x: sum(direction(x)), reverse=True)


def paired(items, index):
    result = {}
    for key, label in (("delta_pass", "passed"), ("delta_clean", "clean_pass")):
        deltas = [x[key][index] for x in items]
        result[label] = dict(gained=deltas.count(1), lost=deltas.count(-1), unchanged=deltas.count(0))
    return result


def title(pick):
    if not any(pick["passed"]):
        return "三组均未通过"
    if all(pick["clean_pass"]):
        return "三组均无碰通过"
    for metric, result in (("passed", "通过"), ("clean_pass", "无碰通过")):
        winners = [name for name, value in zip(NAMES, pick[metric], strict=True) if value]
        if len(winners) == 1:
            return f"仅 {winners[0]} {result}"
        if len(winners) == 2:
            return f"{winners[0]} 与 {winners[1]} {result}"
    return "三组均通过，均有接触"


def render(scene, gaps, tracks, frames, start, chapter, pick, font):
    from PIL import Image, ImageDraw
    from tools.foothold_demo import line
    from tools.showcase_media import AMBER, BAND, BG, MUTED, TEAL, WHITE
    from tools.showcase_render import camera, decorate, mj, set_design, stage

    model = mj.MjModel.from_binary_path(str(scene))
    set_design(model)
    model.vis.quality.shadowsize = 1024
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
            line(draw, 13, SIZE[0]-13, 7, f"双沟留出选例  {chapter:02d}    /    {title(pick)}", condition,
                 font("b", 22), font("r", 17))
            for panel, (row, q, wall) in enumerate(tracks):
                left = 12 + panel*(WIDTH+8)
                i = min(tick, row["ticks"])
                if panel not in cache:
                    data.qpos[:] = q[i]
                    mj.mj_forward(model, data)
                    xy = q[max(0, i-58):i+59, :2].mean(axis=0)
                    cam = camera("triple", "", i/500, *xy)
                    cam.elevation, cam.distance = -15, 3.51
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
                     font("b", 17), font("r", 16), WHITE, TEAL if row["passed"] else AMBER)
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


def replay(root, cache, build, old, report, scenes, case, actor):
    from tools import stride_demo

    folder = root/"eval"
    original, = (r for r in report["episodes"] if (r["actor"], r["case"]) == (actor, case["case"]))
    row = dict(original)
    info = report["models"][actor]
    path = ev.model_path(root, old, actor)
    if actor in old["models"]:
        require(info["sha256"] == old["models"][actor]["sha256"], "Changed reference")
    else:
        manifest = path.parent/"manifest.json"
        check(manifest, info["manifest_sha256"])
        require(ev.read(manifest)["sha256"] == info["sha256"], "Changed candidate")
    require(info["meta_sha256"] == ev.prior.CONTROL_SHA, "Changed control metadata")
    (cache/actor).mkdir(exist_ok=True)
    model = cache/(actor+".onnx")
    for source, dest, digest in ((path, model, info["sha256"]),
                                 (folder/actor/"meta.txt", cache/actor/"meta.txt", info["meta_sha256"]),
                                 (folder/row["csv"], cache/row["csv"], row["csv_sha256"]),
                                 (folder/row["servo_file"], cache/row["servo_file"], row["servo_sha256"])):
        shutil.copyfile(source, dest)
        check(dest, digest)
    # The archived Relay command also logged the causal packet. Reproduce it in the scratch folder.
    captured = actor.startswith("relay_")
    if captured:
        trace = cache/row.pop("trace")
        check(folder/original["trace"], row.pop("trace_sha256"))
        row["flags"] = [*case["flags"], "--trace", str(trace)]
    view = dict(models={actor: dict(info, relative_path=model.name)}, episodes=[row])
    evidence, q, wall = stride_demo.replay(cache, build, cache, dict(case, flags=row["flags"]),
                                           scenes, {}, view, actor)
    if captured:
        check(trace, original["trace_sha256"])
        evidence.update(flags=case["flags"], trace=original["trace"], trace_sha256=original["trace_sha256"])
    require(all(evidence[k] == v for k, v in original.items()), "Replayed outcome changed")
    return evidence, q, wall


def run(root, build, fonts, out):
    from tools.showcase_media import Typeface

    summary, matrix = root/"eval/summary.json", root/"eval/matrix.json"
    identifier, digest = sha(summary), sha(matrix)
    report = ev.read(summary)
    require(report["complete"] and set(report["models"]) == set(ev.NAMES)
            and report["matrix_sha256"] == digest, "Incomplete campaign")
    cases = ev.matrix()
    ev.prior.stride.old.audit.check_order(report["episodes"], ev.NAMES, cases)
    items = candidates(report, cases)
    old, spec = ev.source_docs()
    font = Typeface(fonts)
    out.mkdir(parents=True, exist_ok=True)
    gif, manifest = out/"comparison.gif", out/"demo.json"
    require(not gif.exists() and not manifest.exists(), "Choose a new output path")
    with tempfile.TemporaryDirectory() as local, tempfile.TemporaryDirectory(dir=out) as stage:
        frames, target = Path(local), Path(stage)/gif.name
        scenes, frozen = ev.prepare(root, build, frames, old, spec)
        require(digest == frozen, "Matrix changed during staging")
        total, chapters, episodes = 0, [], []
        for n, pick in enumerate(choose(items), 1):
            case, = (c for c in cases if c["case"] == pick["case"])
            print(title(pick), pick, flush=True)
            names = [f"{role}_{pick['seed']}" for role in ROLES]
            tracks = [replay(root, frames, build, old, report, scenes, case, name) for name in names]
            scene = frames/(case["course"]+".mjb")
            gaps = scenes[case["course"]]["gaps_m"]
            count = render(scene, gaps, tracks, frames, total, n, pick, font)
            chapters.append(dict(title=title(pick), actors=names, results=[outcome(r) for r, _, _ in tracks],
                                 selection=pick, start_frame=total, frames=count, gaps_m=gaps))
            episodes.extend(r for r, _, _ in tracks)
            total += count
        verified = encode(frames, target, total)
        check(summary, identifier)
        check(matrix, digest)
        scripts = [Path(__file__), *(Path("tools")/f"{name}.py" for name in
                   ("eval_relay", "lead_demo", "fusion_demo", "stride_demo", "foothold_demo",
                    "showcase_render", "showcase_media"))]
        dump(Path(stage)/manifest.name, dict(
            roles=ROLES, labels=LABELS, selection_rule=RULE, selection_rule_zh=RULE_ZH,
            delta_order=["relay_minus_lead", "relay_minus_horizon"],
            relay_vs_lead=paired(items, 0), relay_vs_horizon=paired(items, 1),
            all_holdout_gaps={role: {k: sum(r[k][i] for r in items) for k in ("passed", "clean_pass")}
                              for i, role in enumerate(ROLES)},
            candidates=items, chapters=chapters,
            episodes=episodes, summary_sha256=identifier, matrix_sha256=digest,
            binaries=ev.read(matrix)["protocol"]["native"],
            scripts={p.name: sha(p) for p in scripts}, files={gif.name: sha(target)},
            fps=FPS, size=SIZE, frames=total, seconds=total/FPS, verification=verified,
            frame_rule="500 Hz qpos including t=0, every 50th sample. Hold each measured terminal pose.",
            tail_hold_s=TAIL/FPS, wall_rule="2 ms per tick with either foot touching a wall."))
        target.rename(gif)
        (Path(stage)/manifest.name).rename(manifest)
    print(gif, gif.stat().st_size, verified)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ev.ROOT)
    p.add_argument("--build-dir", type=Path, default=ev.BUILD)
    p.add_argument("--fonts", type=Path, default=Path("/mnt/c/Windows/Fonts"))
    p.add_argument("--output", type=Path, default=ev.REVIEW)
    args = p.parse_args()
    run(args.root, args.build_dir, args.fonts, args.output)
