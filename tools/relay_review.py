"""Build the Chinese Relay comparison page and reproducible, self-contained review archive."""
from __future__ import annotations

import argparse
import csv
from hashlib import sha256
from html import escape
import json
import math
from pathlib import Path
import re
import tempfile
from urllib.parse import quote
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from tools.horizon_review import evidence, require, truth


ARMS = ("lead", "horizon", "switch", "protect", "guard", "relay")
SEEDS = ("s1", "s2")


def cases():
    """Frozen Relay schedule, independent of the simulator and ML runtime."""
    holdout = ("gap207_offset-67_v81", "gap228_offset135_v78", "gap246_offset-131_v83",
               "gap264_offset58_v80", "gap273_offset-19_v82", "h6_x106_w32_v57", "flat_relay_v71")
    keys = [f"{c}_{p}" for c in holdout for p in ("clean", "combined", "noise")]
    keys.extend(["gap259_offset-155_v82_combined", "gap275_offset29_v80_clean", "gap275_offset29_v80_combined"])
    for name in keys:
        prefix, profile = name.rsplit("_", 1)
        course, speed = prefix.rsplit("_v", 1)
        scene = "gap" if course.startswith("gap") else "flat" if course.startswith("flat") else "stairs"
        split = "holdout" if prefix in holdout else "regression"
        yield dict(case=name, profile=profile, course=course, scene=scene, split=split, speed=int(speed))


def panel(rows):
    schedule = {c["case"]: c for c in cases()}
    groups = {}
    ticks = 0
    for row in rows:
        name = row["case"]
        actor, seed = row["actor"].rsplit("_", 1)
        spec = schedule.get(name)
        require(actor in ARMS and seed in SEEDS and spec and
                all(row[k] == spec[k] for k in ("profile", "split", "course", "scene")), "Unknown Relay trial")
        scores = groups.setdefault((name, seed), {})
        require(actor not in scores, "Duplicate trial")
        passed, fall, stop = (truth(row[k]) for k in ("passed", "fall", "stop"))
        n, end = int(row["ticks"]), float(row["end_x_m"])
        peak = float(row["peak_torque_request_over_limit"])
        fraction = float(row["saturated_joint_fraction"])
        require(n > 0 and math.isfinite(end) and not (passed and (fall or stop)), "Invalid episode")
        require(math.isfinite(peak) and peak >= 0 and 0 <= fraction <= 1, "Invalid torque metrics")
        ticks += n
        scores[actor] = dict(passed=passed, fall=fall, stop=stop, ticks=n, x=end, peak=peak, fraction=fraction)
        if row["scene"] == "gap":
            clean, wall, pit = (truth(row[k]) for k in ("clean_pass", "wall", "pit"))
            ms = int(row["wall_ms"])
            require(clean == (passed and not (wall or pit)) and 0 <= ms <= 2*n and ms % 2 == 0 and
                    wall == bool(ms), "Invalid gap scoring")
            scores[actor].update(clean=clean, wall_ms=ms, pit=pit)
            if "common_ms" in row:
                pre, full, observed = (int(row[k]) for k in ("common_clip_ms", "full_clip_ms", "common_ms"))
                require(0 <= pre <= min(full, observed) and max(full, observed) <= 2*n and observed > 0
                        and all(observed == v.get("observed", observed) for v in scores.values()),
                        "Incomplete common prefix")
                scores[actor].update(pre=pre, full=full, observed=observed)
                parts = [int(row[k+"_wall_clip_ms"]) for k in ("before", "on", "after")]
                require(min(parts) >= 0 and sum(parts) == full, "Unmatched wall interval")
                scores[actor].update(before=parts[0], on=parts[1], after=parts[2])
    require(len(groups) == 48 and all(set(d) == set(ARMS) for d in groups.values()), "Require all 288 trials")
    trials = []
    for name, spec in schedule.items():
        mode = "regression" if spec["split"] == "regression" else "noise" if spec["profile"] == "noise" else "primary"
        for seed in SEEDS:
            trials.append(dict(**spec, mode=mode, seed=seed, scores=groups[name, seed]))
    return dict(trials=trials, ticks=ticks, arms=ARMS)


def payload(files):
    summary = json.loads(files["summary.json"])
    proof = summary["audit"]
    require(proof["native_regenerated"] is True and proof["episodes"] == 288 and
            re.fullmatch("[a-f0-9]{64}", proof["summary_sha256"]) and summary["promote"] is False,
            "Invalid Relay audit or release status")
    require(sha256(files["scores.csv"]).hexdigest() == summary["scores_sha256"], "Changed score table")
    data = panel(csv.DictReader(files["scores.csv"].decode("utf-8-sig").splitlines()))
    require(proof["ticks"] == data["ticks"], "Unmatched physical tick count")
    for name, expected in summary.get("evidence", {}).items():
        require(name in files and sha256(files[name]).hexdigest() == expected, "Changed evidence "+name)
    if "timing.json" in files:
        timing = json.loads(files["timing.json"])
        replay = json.loads(files["replay.json"])
        require(timing["summary_sha256"] == replay["summary_sha256"] == proof["summary_sha256"],
                "Unexpected native replay")
        delays = []
        for label, key, record in (("按需执行", "relay", "relay_realtime.json"),
                                   ("每拍执行", "direct", "direct_realtime.json")):
            scheduler = json.loads(files[record])
            require(scheduler["raw_sha256"] == timing["raw_sha256"], "Different benchmark")
            for mode, condition in (("host", "宿主负载"), ("shared_cpu", "共享逻辑核")):
                t = timing["modes"][mode]["pooled"][key]
                m = scheduler["modes"][mode]["adaptive"]
                delays.append([condition, label, f'{t["p50_ms"]:.2f}', f'{t["p99_ms"]:.2f}',
                               f'{t["over_20ms"]} / {t["n"]}', f'{100*m["valid_coverage"]:.2f}%',
                               f'{m["stop_episodes"]} / {m["episodes"]}'])
        data["delays"] = delays
        data["replay"] = replay["overall"]
        if "divergence.json" in files:
            d = json.loads(files["divergence.json"])
            require(d["replay_sha256"] == sha256(files["replay.json"]).hexdigest(), "Stale divergence probe")
            data["probe"] = dict(time=d["timing"]["decision_ms"],
                                 angle=d["differences_vs_cpp"]["torch_batch"]["max_q_des_error_deg"])
        contact = json.loads(files["contact.json"])["validation"]["after_contact"]["mae_mm"]
        stress = json.loads(files["derating.json"])["by_arm"]["relay"]
        data["calibration"] = dict(contact=contact, stress=[
            [level+"%", entry["rejected"], entry["first_changed"], f'{100*entry["lift_retained_fraction"]:.2f}%']
            for level, entry in stress.items()])
    return dict(data, digest=proof["summary_sha256"])


def render(data, files):
    links = "".join(f'<a href="{quote(name)}" download>{escape(name)}</a>' for name in files)
    gifs = [name for name in files if name.lower().endswith(".gif")]
    gallery = "".join(f'<details><summary>播放仿真动图 · {escape(name)}</summary>'
                      f'<img loading="lazy" src="{quote(name)}" alt="仿真回放"></details>' for name in gifs)
    encoded = json.dumps(data, ensure_ascii=True, allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")
    return PAGE.replace("@@DATA@@", encoded).replace("@@GIF@@", gallery).replace("@@LINKS@@", links).encode()


def package(root, dest):
    files = {name: (root/name).read_bytes() for name in evidence(root)}
    require({"summary.json", "scores.csv"} <= files.keys(), "Missing Relay results")
    page = render(payload(files), files)
    entries = {"index.html": page, **files}
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as scratch:
        archive = Path(scratch)/"review.zip"
        with ZipFile(archive, "x") as z:
            for name, data in entries.items():
                z.writestr(ZipInfo(name), data, compress_type=ZIP_DEFLATED)
        with ZipFile(archive) as z:
            require(z.namelist() == list(entries) and all(z.read(k) == v for k, v in entries.items()),
                    "Invalid review archive")
        require(evidence(root) == list(files) and all((root/k).read_bytes() == v for k, v in files.items()),
                "Evidence changed while packaging")
        (root/"index.html").write_bytes(page)
        archive.replace(dest)
    digest = sha256(dest.read_bytes()).hexdigest()
    dest.with_name(dest.name+".sha256").write_bytes(f"{digest}  {dest.name}\n".encode())
    print(dest, digest)


PAGE = r"""<!doctype html>
<html lang="zh-CN"><head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>G1 Relay · 双沟落脚与力矩约束</title>
<style>
:root{--ink:#102e39;--muted:#546973;--line:#d5dfdf;--paper:#f3f6f5;--navy:#102f3d;--teal:#00705c;--sand:#ffeadb;--rust:#a14120;--mint:#d8f3e9}
*{box-sizing:border-box}
body{margin:0;background:var(--paper);color:var(--ink);font:15px/1.65 system-ui,"Microsoft YaHei",sans-serif;font-variant-numeric:tabular-nums}
h1,h2,h3,p{margin:0}h1{font-size:clamp(28px,4vw,46px);line-height:1.25;letter-spacing:-.03em}h2{font-size:clamp(21px,2.35vw,26px)}h3{font-size:17px}a{color:var(--teal);text-underline-offset:4px}
.wrap{width:min(1140px,93%);margin:auto}header{background:var(--navy);color:#fff}nav,.bar,.row,.tabs,.fields,.legend,.links{display:flex;align-items:center;gap:12px;flex-wrap:wrap}
nav,.bar{justify-content:space-between}nav{padding:18px 0;border-bottom:1px solid #395564}nav a{color:#c6e4e4;text-decoration:none;font-size:14px}nav a:hover{text-decoration:underline}
.brand,.kicker,.num{font:700 13px/1.5 Consolas,monospace;letter-spacing:.08em}.brand{color:#9fe7d1;display:flex;align-items:center;gap:10px}.kicker,.num{color:var(--teal)}.kicker{display:block;margin-bottom:3px}
.hero{padding:30px 0;gap:22px}.hero p{color:#c9e0e5;margin-top:11px}.badge{display:inline-block;margin-top:16px;background:#284955;color:#ffddad;border-left:3px solid #f8bf7c;padding:5px 12px;font-size:13px}
.facts{gap:24px}.facts strong{font-size:27px;display:block;line-height:1.3}.facts span{color:#c2d5da;font-size:13px}
section{margin:32px 0 38px;scroll-margin-top:12px}button,select{font:inherit;font-size:14px;border:1px solid #c3cecf;border-radius:7px;background:#fff;color:var(--ink);cursor:pointer;padding:7px 11px}button:hover,select:hover{border-color:var(--teal)}:focus-visible{outline:3px solid #e28c46;outline-offset:3px}
.tabs{padding:4px;gap:3px;border-radius:9px;background:#e4eae9}.tabs button{background:transparent;border-color:transparent;padding:6px 13px;font-weight:600}.tabs button[aria-pressed=true]{background:var(--navy);color:white}
label{display:inline-flex;align-items:center;gap:8px;font-size:14px;color:var(--muted)}.fields{gap:16px}.help{font-size:14px;color:var(--muted);margin-top:8px}.box,.table,.topics{background:#fff;border:1px solid var(--line);border-radius:12px;overflow:hidden;margin-top:15px}
.controls{padding:18px 22px}.controls h3{margin-top:14px}.cards,.topics{display:grid;grid-template-columns:repeat(4,minmax(0,1fr))}.cards{border-top:1px solid var(--line)}
.card,.topic{padding:17px 20px}.card+.card,.topic+.topic{border-left:1px solid var(--line)}.card b{font-size:32px;line-height:1.5}.card b span{font-size:17px;color:var(--muted);font-weight:400}.card small{display:block;color:var(--muted);font-size:13px}
.rail,.track{height:8px;background:#e6eceb;overflow:hidden;border-radius:3px}.rail{display:flex;margin:13px 0;gap:2px}.rail i,.track i{display:block;height:100%;background:#0a8973}.rail i.bad{background:#d16d3d}.rail i.neutral{background:#d9e2e0}
.exposure{padding:16px 20px}.exposure .rail{height:15px;margin:5px 0 10px;gap:0}.exposure .rail i.post{background:#536f91}.key{font-size:13px;color:var(--muted)}.key b{color:var(--ink);font-size:14px}.key span{display:inline-block;margin-right:12px}.key span:before{content:"";display:inline-block;width:10px;height:10px;background:var(--teal);margin-right:5px}.key span:nth-child(2):before{background:#d16d3d}.key span:nth-child(3):before{background:#536f91}
.legend{gap:6px;font-size:13px}.good,.poor,.tie{display:inline-block;padding:2px 7px;border-radius:4px;font-size:13px;white-space:nowrap}.good{color:#00634c;background:var(--mint)}.poor{color:var(--rust);background:var(--sand)}.tie{background:#edf1f0;color:var(--muted)}
.table{overflow-x:auto}table{width:100%;border-collapse:collapse;white-space:nowrap;text-align:right;font-size:14px}th,td{padding:11px 14px;border-bottom:1px solid #e5ebea}th{font-weight:500;background:#e9efee;color:#435c65}tr:last-child td{border:0}th:first-child,td:first-child{text-align:left}
.pick{border:none;background:transparent;padding:0 4px;font-weight:700;color:var(--teal);text-decoration:underline;text-underline-offset:3px}.chosen{background:#e2f5ed;box-shadow:inset 3px 0 var(--teal)}.ref{background:#f0f3f5}.note{color:var(--muted);font-size:12px;margin-left:8px}.pair{display:flex;align-items:center;gap:10px;justify-content:flex-end}.track{width:66px}.pair b{min-width:18px}
.topic h3{margin:6px 0}.topic p{font-size:14px;color:var(--muted)}.topic button{margin-top:13px;font-weight:600;color:var(--teal)}.topics{border-top:3px solid #338775}.links{margin-top:14px}.links a{border:1px solid var(--line);border-radius:6px;padding:5px 10px;text-decoration:none;background:white;overflow-wrap:anywhere}
summary{cursor:pointer;color:var(--teal);font-weight:600}details{margin-top:12px}details img{display:block;width:min(100%,920px);margin:12px auto;border-radius:10px}footer{border-top:1px solid var(--line);padding:18px 0 26px;font-size:13px;color:var(--muted);overflow-wrap:anywhere}
@media(max-width:880px){.cards,.topics{grid-template-columns:repeat(2,minmax(0,1fr))}.card:nth-child(3),.topic:nth-child(3){border-left:none}.card:nth-child(n+3),.topic:nth-child(n+3){border-top:1px solid var(--line)}.facts{gap:20px}.fields{gap:10px}}
@media(max-width:540px){.hero{padding:22px 0}.hero p{font-size:14px}nav{gap:8px}.card,.controls,.topic{padding:13px}.card b{font-size:26px}.card b span{font-size:14px}.card strong{font-size:14px}.cards{grid-template-columns:repeat(2,1fr)}.tabs button{padding:6px 9px}.facts{gap:16px}.facts strong{font-size:22px}.facts span{font-size:12px}.controls .fields label{display:grid;gap:3px}.controls .fields button{margin-top:24px}.controls .fields{gap:8px}.topics{grid-template-columns:1fr}.topic+.topic{border-left:none;border-top:1px solid var(--line)}.legend{gap:4px}.good,.poor,.tie{padding:2px 5px}section{margin:26px 0}td,th{padding:10px 12px}.fields select{padding:7px}}
</style></head>
<body><header><div class="wrap">
<nav><div class="brand"><svg width="33" height="28" viewBox="0 0 33 28" aria-hidden="true"><path d="M1 22h7v5h5v-5h7v5h5v-5h7" stroke="#9fe7d1" fill="none" stroke-width="2"/><path d="M2 16Q10 -2 17 16Q24 -2 31 16" fill="none" stroke="#ffd6a0" stroke-width="2.4"/></svg>G1 / RELAY</div>
<div class="row"><a href="#matrix">六组对照</a><a href="#log">逐场记录</a><a href="#design">验证方向</a><a href="#runtime">实时性</a><a href="#files">动图与证据</a></div></nav>
<div class="hero bar"><div><h1>双沟落脚与力矩约束</h1><p>选定两种策略，沿同一路线查看无碰通过、跌倒与执行器负荷。</p>
<span class="badge">仅限 MuJoCo 软件在环仿真 · 尚无真机验证 · 保留原默认策略</span></div>
<div class="facts row"><div><strong>288</strong><span>仿真场次</span></div><div><strong>24</strong><span>路线与工况组合</span></div><div><strong>2</strong><span>策略种子</span></div><div><strong>500 Hz</strong><span>物理步进</span></div></div></div></div></header>
<main class="wrap">
<noscript><p>交互比较需要 JavaScript，可直接查看 <a href="scores.csv">逐场评分</a>。</p></noscript>
<section id="compare">
<div class="bar"><div><span class="kicker">01 / PAIRED TRIALS</span><h2>双沟试验中的收益与退化</h2></div>
<div class="tabs" role="group" aria-label="试验分组"><button data-mode="primary">主试验</button><button data-mode="noise">感知噪声</button><button data-mode="regression">历史回归</button></div></div>
<p class="help" id="scope"></p>
<div class="box"><div class="controls">
<div class="bar"><div class="fields"><label>观察策略<select id="arm"></select></label><button id="swap" aria-label="交换观察与对照策略">⇄</button><label>对照策略<select id="ref"></select></label></div>
<span id="paired" class="num"></span></div><h3 aria-live="polite" id="summary"></h3></div>
<div class="cards" id="cards"></div></div>
<p class="help">同一工况和种子逐场配对。无碰通过要求成功跨越双沟，且双脚均未碰壁或触底。绿条表示改善，橙条表示退化，灰条表示持平。跌倒和停机越少越好。</p>
</section>
<section id="matrix">
<div class="bar"><div><span class="kicker">02 / POLICY COMPARISON</span><h2>六组策略的双沟结果</h2></div>
<label>比较指标<select id="metric"><option value="clean">无碰通过</option><option value="passed">通过</option><option value="fall">跌倒</option><option value="stop">停机</option></select></label></div>
<p class="help" id="compareNote"></p>
<div class="table" tabindex="0"><table><thead><tr><th>策略</th><th id="metricName">无碰通过</th><th>改善</th><th>退化</th><th>通过</th><th>跌倒</th><th>停机</th><th>峰值比</th><th>关节饱和占比</th></tr></thead><tbody id="arms"></tbody></table></div>
<p class="help" id="nonGap"></p>
</section>
<section id="torque">
<div class="bar"><div><span class="kicker">03 / TORQUE DEMAND</span><h2>双沟动作的力矩压力</h2></div>
<label><input type="checkbox" id="both">仅看双方均通过的场次</label></div>
<div class="table" tabindex="0"><table><thead><tr><th>指标</th><th id="refName"></th><th id="armName"></th><th>降低</th><th>升高</th><th>持平</th></tr></thead><tbody id="load"></tbody></table></div>
<p class="help" id="torqueNote"></p>
<p class="help">峰值比取请求力矩绝对值与对应关节限值之比的最大值，超过 1 表示请求超限。饱和占比按 29 个关节和全部物理步加权。以上均为仿真整场统计，跌倒可能缩短记录，不能据此推断实机负荷或安全裕度。</p>
<p class="help" id="matched"></p>
<div id="partition" class="box exposure" hidden>
<h3>超限发生在什么时候？</h3>
<p class="help">按各自的首次碰壁时刻分段，整场累计，单位为毫秒。未碰壁场次计入第一段。两条图使用同一刻度。</p>
<div id="bars"></div></div>
</section>
<section id="log">
<div class="bar"><div><span class="kicker">04 / TRIAL LOG</span><h2>逐场对照</h2></div>
<div class="fields"><label>场景<select id="scene"><option value="gap">双沟</option><option value="stairs">台阶</option><option value="flat">平地</option></select></label>
<label>筛选<select id="filter"><option value="all">全部</option><option value="changed">有变化</option><option value="better">改善</option><option value="worse">退化</option></select></label></div></div>
<p class="help" id="reading"></p>
<div class="table" tabindex="0"><table><thead><tr><th>路线 / 速度</th><th>工况</th><th>种子</th><th>结果变化</th><th>表现</th><th>碰壁时长 / ms</th><th>峰值比</th><th>关节饱和占比</th><th>终点 X / m</th></tr></thead><tbody id="rows"></tbody></table></div>
</section>
<section id="design"><span class="kicker">05 / ENGINEERING</span><h2>四个验证方向</h2>
<p class="help">Lead 和 Horizon 是历史对照。Relay 同时启用下列前三项，后端调度单独验证。点击单项可与 Horizon 配对查看。</p>
<div class="topics">
<div class="topic"><span class="num">01 · SWITCH</span><h3>接触切换模型</h3><p>根据首次承重的时间分布，在摆动、开始承重和后续承重阶段调整足底高度响应。参数只使用旧路线拟合。</p><button data-view="switch">对比 Switch</button></div>
<div class="topic"><span class="num">02 · PROTECT</span><h3>自适应风险控制</h3><p>保留抬脚动作。落脚预测出现分歧时，按风险减弱向前伸脚的幅度以及额外的响应补偿。</p><button data-view="protect">对比 Protect</button></div>
<div class="topic"><span class="num">03 · GUARD</span><h3>力矩约束 MPC</h3><p>检查髋、膝、踝两侧六个关节的力矩请求，为响应误差预留余量，筛去可能加重超限的候选动作。</p><button data-view="guard">对比 Guard</button></div>
<div class="topic"><span class="num">04 · SCHEDULING</span><h3>实时调度</h3><p>同时只处理一次推理，拒收过期结果。短暂缺帧时限时保持，连续失效后锁存停机。调度验证独立于这 288 场评分。</p></div>
</div>
<div id="calibration" hidden>
<p class="help" id="switchNote"></p>
<h3 style="margin-top:20px">可用力矩降低时，首拍动作会变吗？</h3>
<p class="help">固定旧仿真观测，按四档比例缩小力矩预算。每只脚的多条轨迹可能共享同一个首拍动作。抬脚保留率按修正角度总量计算。这项压力测试不计入六组闭环成绩。</p>
<div class="table" tabindex="0"><table><thead><tr><th>模拟可用力矩</th><th>Relay 筛掉候选数</th><th>改变首拍的脚次</th><th>抬脚保留率</th></tr></thead><tbody id="stress"></tbody></table></div>
</div></section>
<section id="runtime" hidden><span class="kicker">06 / RUNTIME</span><h2>20 毫秒的推理预算</h2>
<p class="help">同一套 Relay 权重分别按需执行和每拍执行修正模块。时延和超期数据来自本机单线程推理，后两列来自 C++ 调度器按记录时延回灌。两轮测量受宿主机负载影响，不能据此推断共享逻辑核能加速。</p>
<div class="table" tabindex="0"><table><thead><tr><th>逻辑核负载</th><th>修正模块</th><th>中位数 / ms</th><th>P99 / ms</th><th>超过 20 ms</th><th>有效覆盖</th><th>锁存停机</th></tr></thead><tbody id="latency"></tbody></table></div>
<p class="help">有效覆盖按每 2 毫秒轮询统计，含暂时保持旧动作。若动作年龄达到 60 毫秒且没有新结果可用，控制器进入锁存停机。测量不含传感、执行器和总线时间。</p>
<p class="help" id="verified"></p></section>
<section id="files"><span class="kicker">07 / EVIDENCE</span><h2>复核记录与附件</h2>
<p class="help">动图从 30 组三路新双沟对照中各选一例改善和退化，画面中通过者均有触壁。分数已嵌入页面，离线切换无需联网。请保留同目录附件以便播放动图和查看证据。</p>
@@GIF@@<div class="links">@@LINKS@@</div></section>
<footer id="audit"></footer>
</main><script>
"use strict";
const study=@@DATA@@;
if(study.delays){
  document.getElementById("runtime").hidden=false;
  for(const values of study.delays){
    const tr=document.createElement("tr");
    for(const value of values){const td=document.createElement("td");td.textContent=value;tr.append(td);}
    document.getElementById("latency").append(tr);
  }
  const r=study.replay;
  const c=study.calibration.contact;
  document.getElementById("calibration").hidden=false;
  document.getElementById("switchNote").textContent="旧路线按整条路线留出。接触后高度响应平均绝对误差为原模型 "+c.kernel.toFixed(3)+" mm、接触切换 "+c.switch.toFixed(3)+" mm、简单概率衰减 "+c.survival.toFixed(3)+" mm。新轨迹同一输入下，去掉接触切换会改变 "+r.switch_changed_feet+" 脚次的首拍动作，去掉力矩约束会改变 "+r.actuator_changed_feet+" 脚次。";
  for(const values of study.calibration.stress){
    const tr=document.createElement("tr");
    for(const value of values){const td=document.createElement("td");td.textContent=value;tr.append(td);}
    document.getElementById("stress").append(tr);
  }
  document.getElementById("verified").textContent="Relay 共复核 "+r.frames.toLocaleString("zh-CN")+" 个策略周期。与 PyTorch 批量重算对比，归一化动作误差超过 0.0001 的有 "+r.cross_runtime_frames+" 帧。";
  if(study.probe) document.getElementById("verified").textContent+="差异出现在第 "+study.probe.time+" 毫秒，批量与单帧计算选中了不同的左脚候选，关节目标最大相差 "+study.probe.angle.toFixed(5)+"°。ONNX 与 C++ 记录逐值一致。";
}
const $=id=>document.getElementById(id);
const titles={lead:"Lead",horizon:"Horizon",switch:"Switch",protect:"Protect",guard:"Guard",relay:"Relay"};
const metrics={clean:"无碰通过",passed:"通过",fall:"跌倒",stop:"停机"};
const profiles={clean:"理想链路",combined:"组合扰动",noise:"感知噪声"};
const scopes={primary:"5 条新双沟路线 × 理想链路与组合扰动 × 2 个种子。另有台阶和平地对照。",noise:"5 条新双沟路线 × 2 个种子。在组合扰动上增加感知噪声和扫描缺损，另有台阶和平地对照。",regression:"复查 2 条历史双沟路线的 3 种既有条件，各用 2 个种子。历史回归与新路线分开统计。"};
const label=(text,style="tie")=>'<span class="'+style+'">'+text+'</span>';
const count=(ts,a,key)=>ts.filter(t=>t.scores[a][key]).length;
const sign=k=>k==="clean"||k==="passed"?1:-1;
const delta=(t,a,b,k)=>sign(k)*(Number(t.scores[a][k])-Number(t.scores[b][k]));
function compare(ts,a,b,k){
  const diff=ts.map(t=>delta(t,a,b,k));
  const up=diff.filter(x=>x>0).length, down=diff.filter(x=>x<0).length;
  return {up,down,tie:ts.length-up-down,net:up-down};
}
const pct=x=>(100*x).toFixed(4)+"%";
const fixed=x=>x.toFixed(3)+" ×";
const peak=(ts,a)=>Math.max(...ts.map(t=>t.scores[a].peak));
function saturation(ts,a){
  const values=ts.map(t=>t.scores[a]);
  return values.reduce((v,x)=>v+x.fraction*x.ticks,0)/values.reduce((v,x)=>v+x.ticks,0);
}
const cells=arr=>'<tr>'+arr.map(x=>'<td>'+x+'</td>').join("")+'</tr>';
const outcome=(s,gap)=>s.fall?"跌倒":s.stop?"停机":!s.passed?"未通过":!gap?"通过":s.clean?"无碰通过":s.pit?"触底通过":"碰壁通过";
let mode="primary";
for(const id of ["arm","ref"])for(const role of study.arms)$(id).add(new Option(titles[role],role));
$("arm").value="relay";$("ref").value="horizon";
function selectPair(a,b){$("arm").value=a;$("ref").value=b;refresh()}
function refresh(){
  const a=$("arm").value,b=$("ref").value,k=$("metric").value;
  const ts=study.trials.filter(t=>t.mode===mode),g=ts.filter(t=>t.scene==="gap"),n=g.length;
  for(const btn of document.querySelectorAll("[data-mode]"))btn.setAttribute("aria-pressed",String(btn.dataset.mode===mode));
  $("scope").textContent=scopes[mode];
  $("paired").textContent=n+" 场配对 · "+titles[b]+" → "+titles[a];
  const clean=compare(g,a,b,"clean");
  $("summary").textContent=titles[a]+" 相比 "+titles[b]+"，无碰通过"+(clean.net===0?"总数持平":(clean.net>0?"净增 ":"净减 ")+Math.abs(clean.net)+" 场")+"，其中改善 "+clean.up+" 场、退化 "+clean.down+" 场。";
  $("cards").innerHTML=Object.entries(metrics).map(([key,name])=>{
    const d=compare(g,a,b,key);
    const bar=[["goodbar",d.up],["neutral",d.tie],["bad",d.down]].filter(z=>z[1]).map(z=>'<i class="'+z[0]+'" style="flex:'+z[1]+'"></i>').join("");
    return '<div class="card"><strong>'+name+'</strong><div><b>'+count(g,a,key)+'<span> / '+n+'</span></b></div><small>'+titles[b]+' · '+count(g,b,key)+' 场</small><div class="rail">'+bar+'</div><div class="legend">'+label("改善 "+d.up,"good")+label("退化 "+d.down,"poor")+'</div></div>';
  }).join("");
  $("metricName").textContent=metrics[k]+" / "+n;
  $("compareNote").textContent="改善与退化按“"+metrics[k]+"”相对 "+titles[b]+" 配对统计。点击策略名可更新观察策略。";
  $("arms").innerHTML=study.arms.map(id=>{
    const d=compare(g,id,b,k),v=count(g,id,k),role=id===a?"观察":id===b?"对照":"";
    const name='<button class="pick" data-arm="'+id+'">'+titles[id]+'</button><span class="note">'+role+'</span>';
    const track='<div class="pair"><div class="track"><i style="width:'+(100*v/n)+'%"></i></div><b>'+v+'</b></div>';
    return cells([name,track,label(d.up,"good"),label(d.down,"poor"),count(g,id,"passed"),count(g,id,"fall"),count(g,id,"stop"),fixed(peak(g,id)),pct(saturation(g,id))]).replace("<tr>",'<tr class="'+(id===a?"chosen":id===b?"ref":"")+'">');
  }).join("");
  $("nonGap").textContent=mode==="regression"?"历史回归组仅含双沟试验。":"非沟场景通过数（"+titles[b]+" → "+titles[a]+"）  "+["stairs","flat"].map(scene=>{
    const t=ts.filter(r=>r.scene===scene);
    return (scene==="stairs"?"台阶 ":"平地 ")+count(t,b,"passed")+" → "+count(t,a,"passed")+" / "+t.length;
  }).join("　·　");
  const q=$("both").checked?g.filter(t=>t.scores[a].passed&&t.scores[b].passed):g;
  $("armName").textContent=titles[a];$("refName").textContent=titles[b];
  $("load").innerHTML=q.length?[["最高峰值比","peak",peak,fixed],["关节饱和占比","fraction",saturation,pct]].map(([name,key,fn,fmt])=>{
    const d=compare(q,a,b,key);
    return cells([name,fmt(fn(q,b)),fmt(fn(q,a)),label(d.up+" 场","good"),label(d.down+" 场","poor"),d.tie+" 场"]);
  }).join(""):'<tr><td colspan="6">没有双方均通过的场次</td></tr>';
  $("torqueNote").textContent="纳入 "+q.length+" / "+n+" 场配对。降低、升高和持平分别统计观察策略相对对照策略的逐场变化。";
  const total=(arm,key)=>q.reduce((sum,t)=>sum+t.scores[arm][key],0);
  $("partition").hidden=!q.length||!q[0].scores[a].observed;
  if(!$("partition").hidden){
    const denom=Math.max(1,total(a,"full"),total(b,"full"));
    $("bars").innerHTML=[b,a].map(arm=>{
      const values=["before","on","after"].map(key=>total(arm,key));
      const legend=values.map((v,i)=>"<span>"+["首次碰壁前","正在触壁","首次碰壁后且已脱离"][i]+" <b>"+v+"</b></span>").join("");
      const bands=values.map((v,i)=>'<i class="'+["","bad","post"][i]+'" style="width:'+(100*v/denom)+'%"></i>').join("");
      return '<div class="bar" style="margin-top:12px"><strong>'+titles[arm]+' · '+total(arm,"full")+' ms</strong><div class="key">'+legend+'</div></div><div class="rail">'+bands+'</div>';
    }).join("");
  }
  $("matched").textContent=q.length&&q[0].scores[a].observed?
    "同一场按六组中最早的碰壁、触底、失稳、停机或记录结束截断。共同区间合计 "+(total(a,"observed")/1000).toFixed(3)+" 秒，任一关节请求超限的累计时间为 "+titles[b]+" "+total(b,"pre")+" ms → "+titles[a]+" "+total(a,"pre")+" ms。若计入整场则为 "+total(b,"full")+" ms → "+total(a,"full")+" ms。":"";
  for(const opt of $("scene").options)opt.disabled=mode==="regression"&&opt.value!=="gap";
  if(mode==="regression")$("scene").value="gap";
  const scene=$("scene").value,gap=scene==="gap",which=!gap&&k==="clean"?"passed":k;
  const selected=ts.filter(t=>t.scene===scene),filter=$("filter").value;
  const shown=selected.filter(t=>{
    const v=delta(t,a,b,which);return filter==="all"||filter==="changed"&&v!==0||filter==="better"&&v>0||filter==="worse"&&v<0;
  });
  $("reading").textContent="按“"+metrics[which]+"”判断变化，显示 "+shown.length+" / "+selected.length+" 场。各列顺序均为 "+titles[b]+" → "+titles[a]+"。沟宽和偏移量单位为 mm，速度单位为 cm/s。";
  $("rows").innerHTML=shown.map(t=>{
    const u=t.scores[b],v=t.scores[a],c=delta(t,a,b,which);
    const pair=fn=>fn(u)+" → "+fn(v);
    const route=gap?t.course.replace("gap","").replace("_offset"," / "):scene==="stairs"?"6 cm 台阶":"平地";
    return cells(['<span title="'+t.case+'">'+route+" · "+t.speed+'</span>',profiles[t.profile],t.seed,c>0?label("改善","good"):c<0?label("退化","poor"):label("持平"),
      pair(s=>outcome(s,gap)),gap?pair(s=>s.wall_ms):"—",pair(s=>fixed(s.peak)),pair(s=>pct(s.fraction)),pair(s=>s.x.toFixed(2))]);
  }).join("")||'<tr><td colspan="9">该条件下没有匹配记录</td></tr>';
}
for(const btn of document.querySelectorAll("[data-mode]"))btn.onclick=()=>{mode=btn.dataset.mode;refresh()};
for(const btn of document.querySelectorAll("[data-view]"))btn.onclick=()=>{selectPair(btn.dataset.view,"horizon");$("compare").scrollIntoView()};
$("arms").onclick=e=>{const id=e.target.dataset.arm;if(id)selectPair(id,id===$("ref").value?$("arm").value:$("ref").value)};
$("swap").onclick=()=>selectPair($("ref").value,$("arm").value);
for(const id of ["arm","ref"]){let last=$(id).value;$(id).onchange=()=>{
  const other=id==="arm"?"ref":"arm";if($(id).value===$(other).value)$(other).value=$(id).value===last?study.arms.find(a=>a!==last):last;refresh();
};$(id).onfocus=()=>{last=$(id).value}}
for(const id of ["metric","filter","scene","both"])$(id).onchange=refresh;
$("audit").textContent="原生仿真重复验证 · "+study.ticks.toLocaleString("zh-CN")+" 个物理步 · 试验摘要 SHA-256  "+study.digest;
refresh();
</script></body></html>
"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--review", type=Path, default=Path("review/g1-relay"))
    parser.add_argument("--output", type=Path, default=Path("runs/g1_relay/G1-Relay-Review.zip"))
    args = parser.parse_args()
    package(args.review, args.output)
