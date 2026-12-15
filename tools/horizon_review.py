"""Build the offline Horizon experiment viewer and reproducible review archive."""

from __future__ import annotations

import argparse
from collections import Counter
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

# Binary order: risk (4), residual (2), MPC (1). Base is outside the factorial.
ARMS = ("lead", "mpc", "resid", "dynmpc", "risk", "riskmpc", "riskresid", "horizon", "base")
REQUIRED = {"scores.csv", "summary.json", "replay.json", "residual.json", "uncertainty.json", "impulse.json"}
SIZES = {"primary": (20, 8, 4), "noise": (10, 4, 2), "regression": (20, 8, 4)}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def truth(text):
    require(text in ("True", "False"), "Invalid boolean in scores.csv")
    return text == "True"


def panel(rows):
    """Pair only the same case and seed. Validate all 720 rows before serialization."""
    trials, seen, specs = {}, set(), {}
    ticks = 0
    for r in rows:
        arm, seed = r["actor"].rsplit("_", 1)
        scene, split, profile = r["scene"], r["split"], r["profile"]
        course, case = r["course"], r["case"]
        require(arm in ARMS and seed in ("s1", "s2") and scene in ("gap", "flat", "stairs"), "Unknown actor or scene")
        require(split in ("holdout", "regression") and profile in ("clean", "combined", "noise")
                and not (split == "regression" and profile == "noise"), "Unknown stratum")
        require(re.fullmatch(r"[a-z0-9_-]+", course) and re.fullmatch(re.escape(course) + r"_v\d+_" + profile, case),
                "Invalid route identifier")
        mode = "regression" if split == "regression" else "noise" if profile == "noise" else "primary"
        spec = (scene, split, course, profile)
        require(specs.setdefault(case, spec) == spec, "Inconsistent route metadata")
        key = (seed, case)
        trial = trials.setdefault(key, dict(seed=seed, case=case, course=course, scene=scene,
                                            mode=mode, profile=profile, scores={}))
        require(arm not in trial["scores"], "Repeated actor on one trial")
        if scene == "gap":
            match = re.fullmatch(r"gap(\d+)_offset-?\d+", course)
            require(match, "Missing gap width")
            trial["width"] = int(match[1])
        passed, fell, stop, wall, pit, clean = (truth(r[k]) for k in
                                               ("passed", "fall", "stop", "wall", "pit", "clean_pass"))
        n, x, ms = int(r["ticks"]), float(r["end_x_m"]), int(r["wall_ms"]) if scene == "gap" else 0
        require(n > 0 and math.isfinite(x) and not (passed and (fell or stop)), "Impossible trial outcome")
        if scene == "gap":
            require(clean == (passed and not (wall or pit)) and 0 <= ms <= 2*n and ms % 2 == 0
                    and wall == bool(ms), "Inconsistent gap contact")
        ticks += n
        trial["scores"][arm] = dict(passed=passed, clean=clean, fell=fell, stop=stop, ms=ms, x=x)
    for t in trials.values():
        key = t["course"], t["profile"], t["seed"]
        require(set(t["scores"]) == set(ARMS) and key not in seen, "Missing arm or duplicated route")
        seen.add(key)
    require(len(trials) == 80 and len(specs) == 40, "Expected 40 cases and two seeds")
    for mode, sizes in SIZES.items():
        selected = [t for t in trials.values() if t["mode"] == mode]
        require(Counter(t["scene"] for t in selected) == dict(zip(("gap", "stairs", "flat"), sizes)),
                "Unexpected number of gap, stair or flat trials")
    combinations = {(t["course"], t["mode"], t["profile"]) for t in trials.values()}
    for course, mode, _ in combinations:
        expected = (("regression", "clean"), ("regression", "combined")) if mode == "regression" else (
            ("primary", "clean"), ("primary", "combined"), ("noise", "noise"))
        require({(m, p) for c, m, p in combinations if c == course} == set(expected), "Missing link or noise match")
    order = sorted(trials.values(), key=lambda t: (t.get("width", 0), t["case"], t["seed"]))
    return dict(arms=ARMS, trials=order, ticks=ticks)


def payload(root):
    def doc(name):
        return json.loads((root / (name + ".json")).read_bytes())

    summary, decision, demo, replay = (doc(k) for k in ("summary", "decision", "demo", "replay"))
    proof = summary["audit"]
    mapping = {arm: [int(bool(i & bit)) for bit in (4, 2, 1)] for i, arm in enumerate(ARMS[:-1])}
    require(summary["factors"] == mapping, "Unexpected factor ordering")
    require(REQUIRED <= decision["sha256"].keys() and decision["promote"] is False,
            "Missing evidence or changed deployment decision")
    for name, value in decision["sha256"].items():
        require(Path(name).name == name and digest(root / name) == value, "Changed study file " + name)
    require(proof["native_regenerated"] and proof["episodes"] == 720
            and proof["summary_sha256"] == demo["summary_sha256"] == replay["summary_sha256"],
            "Mismatched native campaign")
    require(demo["files"]["comparison.gif"] == digest(root / "comparison.gif"), "Unmatched GIF")
    with (root / "scores.csv").open(encoding="utf-8-sig", newline="") as stream:
        result = panel(csv.DictReader(stream))
    require(result["ticks"] == proof["ticks"], "Missing control ticks")
    result["screen"] = decision["further_validation"]
    require(set(result["screen"]) <= set(ARMS[1:8]), "Invalid screening decision")
    if "by_arm" in replay:
        fields = ("coverage", "high_coverage", "events", "high_events", "arx_rmse_mrad", "residual_rmse_mrad",
                  "divergent_frames", "frames")
        result["replay"] = {k: {f: v[f] for f in fields} for k, v in replay["by_arm"].items()}
        overall = replay["overall"]
        result["precision"] = dict(limit=decision["screen"]["max_action_error"],
                                   peak=overall["max_actor_error"], frames=overall["divergent_frames"],
                                   native=overall["max_onnx_error"], total=overall["frames"])
    for name in ("effort", "divergence", "pulse", "survival"):
        if (root / (name+".json")).exists():
            report = doc(name)
            require(report["summary_sha256"] == proof["summary_sha256"], "Mixed evaluation runs")
            if name in ("effort", "divergence"):
                require(report["csv_sha256"] == digest(root / (name+".csv")), "Changed paired table")
            if name == "survival":
                require(report["pulse_sha256"] == digest(root / "pulse.json"), "Changed pulse records")
            if name == "effort":
                result["effort"] = report["groups"]
    if (root / "timing.json").exists():
        timing = doc("timing")
        require(all(summary["models"][a] == value for a, value in timing["model_sha256"].items()),
                "Different policy version in timing results")
        result["timing"] = {mode: {a: values["pooled"][a] for a in ("lead", "horizon")}
                            for mode, values in timing["modes"].items()}
    return result


def evidence(root):
    return sorted(p.name for p in root.iterdir() if p.is_file() and not p.is_symlink()
                  and p.suffix.lower() in (".json", ".csv", ".gif"))


def render(data, files):
    encoded = json.dumps(data, ensure_ascii=True, allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")
    links = "".join(f'<a href="{quote(name)}" download>{escape(name)}</a>' for name in files)
    return PAGE.replace("@@DATA@@", encoded).replace("@@LINKS@@", links).encode()


def package(root, dest):
    data = payload(root)
    files = evidence(root)
    require("comparison.gif" in files and REQUIRED <= set(files), "Missing local evidence")
    page = render(data, files)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        archive = Path(tmp) / "review.zip"
        with ZipFile(archive, "x") as z:
            z.writestr(ZipInfo("index.html"), page, compress_type=ZIP_DEFLATED)
            for name in files:
                z.writestr(ZipInfo(name), (root / name).read_bytes(), compress_type=ZIP_DEFLATED)
        with ZipFile(archive) as z:
            require(z.testzip() is None and z.namelist() == ["index.html", *files], "Damaged archive")
            require(all(z.read(name) == (root / name).read_bytes() for name in files), "Study changed while packaging")
        (root / "index.html").write_bytes(page)
        archive.replace(dest)
    checksum = digest(dest)
    dest.with_name(dest.name + ".sha256").write_bytes(f"{checksum}  {dest.name}\n".encode())
    print(dest, checksum)


PAGE = r"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>G1 Horizon · 双沟落脚实验</title>
<style>
:root{color-scheme:light;--ink:#122d31;--soft:#4f6567;--teal:#006b5a;--sea:#d6eee6;--hot:#a44119;--sand:#fceade;--line:#d5dfdb;--paper:#f4f6f2;--white:#fff;--mono:ui-monospace,Consolas,monospace}
*{box-sizing:border-box}
body{margin:0;color:var(--ink);background:var(--paper);font:15px/1.6 system-ui,"Microsoft YaHei",sans-serif;font-variant-numeric:tabular-nums}
h1,h2,h3,p,figure{margin:0}h1{font-size:clamp(27px,3.4vw,44px);line-height:1.24;letter-spacing:-.035em}h2{font-size:clamp(20px,2vw,25px);line-height:1.35}h3{font-size:18px}a{color:var(--teal);text-underline-offset:4px}button,select{font:inherit;border:1px solid var(--line);background:var(--white);color:inherit;cursor:pointer;border-radius:7px;padding:8px 13px}button:hover,select:hover{border-color:var(--teal)}:focus-visible{outline:3px solid #e68940;outline-offset:3px}
.wrap{width:min(1140px,93%);margin:auto}.line,.row,nav,.switches,.pills,.meta,.facts,.legend{display:flex;gap:12px;align-items:center;flex-wrap:wrap}.line,nav{justify-content:space-between}.mono,.badge,small,.tag{font:600 12px/1.5 var(--mono);letter-spacing:.07em}header{background:#102d31;color:#f1faf6;padding-bottom:34px}nav{padding:20px 0;border-bottom:1px solid #385457;color:#9ee7cb}nav a{color:#d0e2dc;font-size:14px;text-decoration:none}nav a:hover{text-decoration:underline}.badge{display:flex;gap:12px;align-items:center;color:#c8f3e1}.logo{width:34px}.hero{padding-top:30px;align-items:flex-end;gap:20px}.hero p{color:#c9dad8;margin-top:10px}.facts{gap:26px}.facts b{font-size:26px;font-weight:600;line-height:1.3;display:block}.facts span{font-size:13px;color:#b7d3cf}.warning{border-left:2px solid #fed19e;padding-left:12px;font-size:13px;color:#ffe2c1;margin-top:17px}
section{margin:32px 0 38px;scroll-margin-top:14px}.tag{color:var(--teal);display:block;margin-bottom:6px}.help,figcaption{font-size:14px;color:var(--soft);margin:9px 0 0}.pills{gap:4px;background:#e4eae6;padding:4px;border-radius:9px}.pills button{font-weight:600;font-size:14px;border-color:transparent;background:transparent;padding:7px 14px}.pills button[aria-pressed=true]{background:var(--ink);color:var(--white)}.pills button[aria-pressed=false]:hover{background:#f9fbf9}
.controls{margin:17px 0 0;padding:20px 22px;background:var(--white);border:1px solid var(--line);border-radius:12px 12px 0 0}.switches{gap:9px}.switches button{display:flex;align-items:center;gap:10px;font-weight:600}.switches i{display:block;width:30px;border-radius:12px;background:#bcc7c4;padding:3px}.switches i:before{content:"";display:block;width:12px;height:12px;background:white;border-radius:50%}.switches button[aria-pressed=true]{background:#e2f4ed;border-color:#80bdb0;color:#005d4a}.switches button[aria-pressed=true] i{background:var(--teal)}.switches button[aria-pressed=true] i:before{transform:translateX(12px)}label{display:inline-flex;align-items:center;gap:9px;font-size:14px}#summary{margin-top:19px}.metrics{display:grid;grid-template-columns:repeat(3,1fr);background:var(--white);border:1px solid var(--line);border-top:0;border-radius:0 0 12px 12px}.metric{padding:17px 22px}.metric+.metric{border-left:1px solid var(--line)}.metric b{font:700 32px/1.3 var(--mono)}.metric b span{font-size:18px;color:var(--soft);font-weight:400}.metric strong{font-size:14px}.rail{margin:12px 0 14px;background:#e6ecea;height:6px;border-radius:4px}.rail div{height:100%;background:var(--teal);border-radius:inherit}.rail.warn div{background:#c56439}.spare{font-size:13px;color:var(--soft)}.up,.down,.same{font-size:13px;padding:3px 8px;border-radius:4px;white-space:nowrap}.up{color:#005846;background:var(--sea)}.down{color:var(--hot);background:var(--sand)}.same{background:#f1f4f2;color:var(--soft)}
.table{border-radius:10px;border:1px solid var(--line);background:white;overflow-x:auto;margin-top:14px}table{border-collapse:collapse;width:100%;text-align:right;font-size:14px;white-space:nowrap}th,td{padding:10px 16px;border-bottom:1px solid #e5ebe8}th{background:#e9efeb;font-weight:500;color:#455b5a}th:first-child,td:first-child{text-align:left}tr:last-child td{border-bottom:0}tr.focus{background:#e2f5ed;box-shadow:inset 3px 0 var(--teal)}tr.reference{background:#f0f3f2}.cmd{border:0;padding:2px;background:transparent;font-size:14px;font-weight:650;color:var(--teal);text-decoration:underline;text-decoration-thickness:1px;text-underline-offset:3px}.cmd:hover{text-decoration-thickness:2px}.dot{font:700 15px/1 var(--mono);color:#98a9a6}.dot.on{color:var(--teal)}.marker{font-weight:400;font-size:12px;color:var(--soft);margin-left:8px}.cell{display:flex;align-items:center;justify-content:flex-end;gap:12px}.cell .track{display:block;min-width:56px;width:62%;height:8px;background:#e2e9e6;border-radius:2px;overflow:hidden}.track i{display:block;background:#429686;height:100%}.cell strong{min-width:22px}.defs{display:grid;grid-template-columns:repeat(3,1fr);gap:18px;margin-top:16px}.defs div{padding:0 16px 0 0}.defs b{color:var(--teal)}.defs p{font-size:14px;color:var(--soft);margin-top:5px}
figure{margin-top:15px}img,canvas{width:100%;display:block;border-radius:10px;background:#102d31;height:auto}[hidden]{display:none!important}.legend{font-size:13px;color:var(--soft)}.legend b{font-family:var(--mono)}input[type=checkbox]{accent-color:var(--teal);width:16px;height:16px}.empty{text-align:center!important;padding:24px;color:var(--soft)}.docs{display:flex;flex-wrap:wrap;gap:9px 20px;font:14px/1.6 var(--mono);margin:18px 0}.docs a{overflow-wrap:anywhere}footer{padding:24px 0 36px;border-top:1px solid var(--line);font-size:14px;color:var(--soft)}.fallback{padding:24px;color:var(--hot)}
@media(max-width:860px){.metric{padding:14px}.metric .row{gap:6px}.metric b{font-size:26px}.metric b span{font-size:16px}.metric .line{gap:8px}.metric strong{width:100%}th,td{padding:9px}.facts b{font-size:22px}.defs{gap:11px}.controls{padding:16px}}
@media(max-width:650px){.metrics,.defs{grid-template-columns:1fr}.metric+.metric{border-left:0;border-top:1px solid var(--line)}.metric strong{width:auto}.metric .line{justify-content:space-between}.metric b{font-size:23px}.metric{padding:13px 15px}.rail{margin:7px 0 10px}.pills button{padding:7px 10px}.pills{width:100%;justify-content:space-between;gap:0}.pills button{flex:1}.switches{width:100%;gap:6px}.switches button{font-size:13px;flex:1;padding:8px 3px;gap:4px;flex-direction:column}.controls{padding:13px}.cell .track{display:none}.facts{gap:20px}.facts b{font-size:20px}section{margin:25px 0}.hero{padding-top:21px}.meta{gap:11px}.mono{font-size:11px}nav{padding:14px 0}header{padding-bottom:24px}nav a{font-size:13px}.table td:first-child,.table th:first-child{position:sticky;left:0;background:#f6f9f7}.table .focus td:first-child{background:#e2f5ed}td .marker{display:none}#summary{font-size:16px}}
#summary{text-wrap:balance}.effect{display:block;margin-top:10px;color:var(--teal);font-size:14px;font-weight:600}
@media(max-width:360px){.facts{display:grid;grid-template-columns:1fr 1fr;width:100%;gap:10px}.pills button{padding:7px 5px}}
</style>
</head>
<body id="top">
<header><div class="wrap">
<nav><span class="badge"><svg class="logo" viewBox="0 0 36 24" aria-hidden="true"><path d="M1 19h10V8h11v11h12M1 4h7m18 0h8" stroke="currentColor" stroke-width="3" fill="none"/></svg> SUPERMIMIC / G1 HORIZON</span>
<div class="meta"><a href="#matrix">组合对照</a><a href="#movie">动作回放</a><a href="#cases">逐场记录</a><a href="#data">数据</a></div></nav>
<div class="hero line"><div><h1>双沟落脚的三因素实验</h1><p>在相同路线上，比较风险估计、残差动力学与预测控制的不同组合。</p></div>
<div class="facts"><div><b>720</b><span>仿真场次</span></div><div><b>18</b><span>策略模型</span></div><div><b>500 Hz</b><span>物理步进</span></div><div><b>50 Hz</b><span>策略频率</span></div></div></div>
<p class="warning">仅限 MuJoCo 软件在环实验（SIL）。尚未进行真机验证，保留现有默认策略。</p>
</div></header>
<main class="wrap">
<noscript><p class="fallback">交互比较需要 JavaScript。可直接打开 <a href="scores.csv">逐场评分表</a> 或 <a href="comparison.gif">仿真动图</a>。</p></noscript>
<section id="compare">
<div class="line"><div><span class="tag">01 / PAIRED TRIALS</span><h2>哪些组合改变了通过结果？</h2></div>
<div class="pills" role="group" aria-label="试验分组"><button data-mode="primary">主试验</button><button data-mode="noise">感知噪声</button><button data-mode="regression">历史回归</button></div></div>
<p class="help" id="scope"></p>
<div class="controls">
<div class="line"><div class="switches" role="group" aria-label="候选的三个开关">
<button data-bit="4"><i></i>风险估计</button><button data-bit="2"><i></i>残差动力学</button><button data-bit="1"><i></i>预测控制</button>
</div><label>对照策略<select id="ref"><option value="lead">Lead</option><option value="base">Base</option></select></label></div>
<h3 id="summary" aria-live="polite"></h3>
</div>
<div class="metrics" id="metrics"></div>
<p class="help">按路线、工况、策略种子逐场比较。无碰通过要求成功跨越双沟，且双脚都没有碰壁或触底。每次切换只读取已有记录。</p>
</section>
<section id="matrix">
<div class="line"><div><span class="tag">02 / FACTORIAL</span><h2>八种开关组合与原始基准</h2></div><div class="legend"><span><b class="dot on">●</b> 开启</span><span><b class="dot">○</b> 关闭</span><span>点击策略名可切换</span></div></div>
<div class="table" tabindex="0" role="region" aria-label="所有策略评分"><table><thead><tr><th>策略</th><th>风险</th><th>残差</th><th>MPC</th><th id="pg">双沟通过</th><th>无碰通过</th><th>跌倒</th><th>停机</th><th id="pn">平地与楼梯通过</th></tr></thead><tbody id="arms"></tbody></table></div>
<p class="help">Lead 是三个因素都关闭时的策略。Base 独立于八种组合，作为外部基准。跌倒与停机只统计双沟场次。</p>
<div class="defs"><div><b>风险估计</b><p>根据落脚位置的误差半径和沟沿观测质量，缩小不确定时的修正量。</p><span class="effect" id="effect4"></span></div><div><b>残差动力学</b><p>用历史观测和控制指令预测伺服跟踪误差，修正落脚提前量。</p><span class="effect" id="effect2"></span></div><div><b>预测控制 · MPC</b><p>每只脚比较 49 组抬脚与前伸方案，预测未来 160 毫秒，每次执行前 20 毫秒。</p><span class="effect" id="effect1"></span></div></div>
<p class="help">上方三组数字显示单项开关从关到开时，双沟通过场数的增减。另两项保持当前选择。</p>
</section>
<section id="movie">
<div class="line"><div><span class="tag">03 / MOTION</span><h2>同一条双沟路线，三种策略</h2></div><div class="row"><button id="pause">暂停回放</button><a href="comparison.gif">打开动图</a></div></div>
<figure><img id="gif" alt="两组双沟仿真选例，依次对比 Lead、仅启用 MPC 和 Horizon 的足部动作" src="comparison.gif"><canvas id="still" aria-label="已暂停的仿真画面" hidden></canvas>
<figcaption>从 30 组留出双沟记录中事后选取两例，优先展示结果改善和退化。动图固定展示 Lead、MPC、Horizon，不随上方开关变化。<a href="demo.json">查看选例记录</a></figcaption></figure>
</section>
<section id="cases">
<div class="line"><div><span class="tag">04 / ROUTE LOG</span><h2>逐场核对收益与退化</h2></div>
<div class="row"><label>比较指标<select id="metric"><option value="passed">通过</option><option value="clean">无碰通过</option><option value="fell">跌倒</option></select></label><label><input type="checkbox" id="diff">只看变化</label></div></div>
<p class="help" id="details"></p><div class="table" tabindex="0" role="region" aria-label="逐场对照"><table><thead><tr><th>双沟宽度 mm</th><th>工况</th><th>种子</th><th id="left">对照</th><th id="right">候选</th><th>结果变化</th><th>触壁时长 ms</th><th>终点位置 m</th></tr></thead><tbody id="log"></tbody></table></div>
<p class="help">时长和位置均按“对照 → 候选”排列。每个物理步长为 2 毫秒，任一只脚触壁时记一次。未通过还可能与横向偏移、行进距离或速度有关。</p>
</section>
<section id="diagnostics" hidden><span class="tag">05 / CONTROL</span><h2 id="diagTitle"></h2>
<div class="defs">
<div><b>落脚误差区间</b><span class="effect" id="interval"></span><p id="coverage"></p></div>
<div><b>40 毫秒关节响应</b><span class="effect" id="rmse"></span><p id="rescore"></p></div>
<div><b>首次接触沟壁或坑底前</b><span class="effect" id="clipping"></span><p id="demand"></p></div>
</div>
<p class="help" id="numeric"></p>
<div id="timing" hidden><h3>主机推理延迟 · 固定对比 Lead 与 Horizon</h3>
<div class="table" tabindex="0" role="region" aria-label="CPU 推理时延"><table>
<thead><tr><th>CPU 环境</th><th>策略</th><th>中位数</th><th>P99</th><th>超过 20 ms</th></tr></thead>
<tbody id="latency"></tbody></table></div>
<p class="help">历史输入逐帧交叉回放，仅测单线程 CPU 上的 ONNX Runtime 推理。观测前端、通信、伺服和仿真未计入。共享核环境额外加入一个同核计算进程。</p></div>
</section>
<section id="data"><span class="tag">06 / EVIDENCE</span><h2>可复核的原始评分与报告</h2>
<p class="help" id="screen"></p>
<p class="help">每种组合含两个训练种子。相同路线上的多次试验共享场景，场次数不能当作独立路线数。解压完整文件夹后可离线查看。</p>
<div class="docs">@@LINKS@@</div></section>
</main>
<footer class="wrap line"><span class="mono" id="ticks"></span><a href="#top">返回顶部 ↑</a></footer>
<script>
"use strict";
const study=@@DATA@@;
const $=id=>document.getElementById(id);
const names=["Lead","MPC","Resid","DynMPC","Risk","RiskResid","RiskMPC","Horizon","Base"];
const profile={clean:"无附加延迟",combined:"组合扰动",noise:"感知噪声"};
const group={primary:"主试验 · 新路线，无附加延迟和组合扰动各一次",noise:"感知噪声 · 在新路线的组合扰动上增加噪声、缺测和遮挡",regression:"历史回归 · 旧路线，无附加延迟和组合扰动各一次"};
const label=arm=>names[study.arms.indexOf(arm)];
let mode="primary", mask=7;
const current=()=>study.arms[mask], reference=()=>$("ref").value;
const cohort=()=>study.trials.filter(t=>t.mode===mode);
const count=(rows,arm,key)=>rows.filter(t=>t.scores[arm][key]).length;
function compare(t,key){
  const d=Number(t.scores[current()][key])-Number(t.scores[reference()][key]);
  return key==="fell"?-d:d;
}
function changes(rows,key){
  return [rows.filter(t=>compare(t,key)>0).length,rows.filter(t=>compare(t,key)<0).length];
}
function metric(rows,key,title,gain,loss){
  const score=count(rows,current(),key), old=count(rows,reference(),key);
  const [up,down]=changes(rows,key);
  return '<div class="metric"><div class="line"><strong>'+title+'</strong><b>'+score+'<span> / '+rows.length+'</span></b></div>'+
    '<div class="rail '+(key==="fell"?"warn":"")+'"><div style="width:'+100*score/rows.length+'%"></div></div><div class="row">'+
    '<span class="spare">对照 '+old+'</span><span class="up">'+gain+' '+up+'</span><span class="down">'+loss+' '+down+'</span></div></div>';
}
function tableRow(arm,id,rows,other){
  const ext=id===8, selected=arm===current(), ref=arm===reference();
  const bits=[4,2,1].map(bit=>'<td>'+(ext?"—":(id&bit)?'<span class="dot on" aria-label="开启">●</span>':'<span class="dot" aria-label="关闭">○</span>')+'</td>').join("");
  const n=count(rows,arm,"passed");
  const tag=[selected?"候选":"",ref?"对照":""].filter(Boolean).join(" · ");
  return '<tr class="'+(selected?"focus":ref?"reference":"")+'"><td><button class="cmd" data-index="'+id+'" title="'+(ext?"设为对照":"设为候选")+'">'+names[id]+'</button><span class="marker">'+tag+'</span></td>'+bits+
    '<td><div class="cell"><span class="track"><i style="width:'+100*n/rows.length+'%"></i></span><strong>'+n+'</strong></div></td>'+
    ["clean","fell","stop"].map(key=>'<td>'+count(rows,arm,key)+'</td>').join("")+'<td>'+count(other,arm,"passed")+'</td></tr>';
}
function detail(){
  const key=$("metric").value;
  const rows=cohort().filter(t=>t.scene==="gap"&&(!$("diff").checked||compare(t,key)!==0));
  const a=current(), b=reference();
  $("left").textContent=label(b)+" · 对照";
  $("right").textContent=label(a)+" · 候选";
  $("details").textContent=group[mode]+"。当前显示 "+rows.length+" 组双沟配对。";
  const outcome=v=>key==="fell"?(v?"跌倒":"未跌倒"):key==="clean"?(v?"无碰通过":"未达标"):(v?"通过":"未通过");
  $("log").innerHTML=rows.map(t=>{
    const after=t.scores[a], before=t.scores[b], d=compare(t,key);
    const kind=d>0?"up":d<0?"down":"same", text=d>0?"改善":d<0?"退化":"不变";
    return '<tr><td>'+t.width+' / '+(t.width+40)+'</td><td>'+profile[t.profile]+'</td><td>'+t.seed.toUpperCase()+'</td><td>'+outcome(before[key])+'</td><td>'+outcome(after[key])+'</td><td><span class="'+kind+'">'+text+'</span></td><td>'+before.ms+' → '+after.ms+'</td><td>'+before.x.toFixed(2)+' → '+after.x.toFixed(2)+'</td></tr>';
  }).join("")||'<tr><td colspan="8" class="empty">当前配对在该指标下没有变化。</td></tr>';
}
function diagnose(){
  const active=current(), r=study.replay?.[active+"_"+mode], e=study.effort?.[mode]?.[active];
  const q=study.precision;
  if(!q)return;
  $("diagnostics").hidden=false;
  $("diagTitle").textContent=label(active)+" · 双沟控制诊断";
  const pct=x=>x==null?"无样本":(100*x).toFixed(1)+"%";
  $("interval").textContent=r?"实测覆盖 "+pct(r.coverage):"仅对新路线复算";
  $("coverage").textContent=r?"共 "+r.events+" 个有效承重窗口。半径超过 40 mm 的 "+r.high_events+" 个窗口覆盖 "+pct(r.high_coverage)+"。":"历史数据用于辨识和回归，未做此项新路线审计。";
  $("rmse").textContent=r?r.arx_rmse_mrad.toFixed(2)+" → "+r.residual_rmse_mrad.toFixed(2)+" mrad":"仅对新路线复算";
  $("rescore").textContent="按本组实际指令离线比较原模型与加入残差后的均方根误差，与上方残差开关是否开启无关。";
  $("clipping").textContent=e?"Lead "+e.prefix_lead.episodes_clipped+" 场 · "+label(active)+" "+e.prefix_candidate.episodes_clipped+" 场":"固定以 Lead 为参照";
  $("demand").textContent=e?"两条轨迹都截到首次碰撞、失稳或结束前，比较力矩请求超限。"+label(active)+" 合计 "+e.prefix_candidate.total_saturation_ms+" ms。":"选择其他组合可以比较力矩请求超过模拟上限的场数。";
  $("numeric").textContent="全部新路线审计共 "+q.total.toLocaleString("zh-CN")+" 个策略周期。C++ 与 ONNX 最大动作差为 "+q.native+"。PyTorch 批量重算有 "+q.frames+" 个周期超过 "+q.limit+"，最大差为 "+q.peak.toPrecision(4)+"。";
}
function refresh(){
  const all=cohort(), rows=all.filter(t=>t.scene==="gap"), other=all.filter(t=>t.scene!=="gap");
  document.querySelectorAll("[data-mode]").forEach(b=>b.setAttribute("aria-pressed",b.dataset.mode===mode));
  document.querySelectorAll("[data-bit]").forEach(b=>b.setAttribute("aria-pressed",Boolean(mask & +b.dataset.bit)));
  $("scope").textContent=group[mode]+"。每个策略合计 "+rows.length+" 场双沟、"+other.length+" 场平地与楼梯。";
  const [g,l]=changes(rows,"passed");
  $("summary").textContent=label(current())+" 对比 "+label(reference())+"，双沟通过场数"+(g===l?"持平":g>l?"净增 "+(g-l)+" 场":"净减 "+(l-g)+" 场");
  $("metrics").innerHTML=metric(rows,"passed","双沟通过","新增","失去")+metric(rows,"clean","无碰通过","新增","失去")+metric(rows,"fell","跌倒","避免","新增");
  $("pg").textContent="双沟通过 / "+rows.length;
  $("pn").textContent="平地与楼梯通过 / "+other.length;
  $("arms").innerHTML=[7,6,5,3,4,2,1,0,8].map(i=>tableRow(study.arms[i],i,rows,other)).join("");
  for(const bit of [4,2,1]){
    const off=mask & ~bit, on=mask | bit;
    const delta=rows.map(t=>Number(t.scores[study.arms[on]].passed)-Number(t.scores[study.arms[off]].passed));
    $("effect"+bit).textContent=names[off]+" → "+names[on]+"　+"+delta.filter(d=>d>0).length+" / −"+delta.filter(d=>d<0).length;
  }
  diagnose();
  detail();
}
document.querySelectorAll("[data-mode]").forEach(b=>b.onclick=()=>{mode=b.dataset.mode;refresh()});
document.querySelectorAll("[data-bit]").forEach(b=>b.onclick=()=>{mask^=+b.dataset.bit;refresh()});
$("arms").onclick=e=>{
  const b=e.target.closest("[data-index]");
  if(!b)return;
  const i=+b.dataset.index;
  if(i===8)$("ref").value="base";else mask=i;
  refresh();
  $("arms").querySelector('[data-index="'+i+'"]').focus({preventScroll:true});
};
$("ref").onchange=refresh;
$("metric").onchange=detail;
$("diff").onchange=detail;
$("ticks").textContent="G1 HORIZON   /   "+study.ticks.toLocaleString("zh-CN")+" 个控制周期";
$("screen").textContent=study.screen?.length?"满足下一阶段仿真筛选条件的组合为 "+study.screen.map(label).join("、")+"。":"本轮没有新增组合满足全部仿真筛选条件。";
const gif=$("gif"), still=$("still");
if(study.timing){
  $("timing").hidden=false;
  for(const [key,arms] of Object.entries(study.timing)){
    for(const [actor,t] of Object.entries(arms)){
      const tr=document.createElement("tr");
      for(const v of [key==="host"?"宿主负载":"共享逻辑核",label(actor),t.p50_ms.toFixed(2)+" ms",t.p99_ms.toFixed(2)+" ms",t.over_20ms+" / "+t.n]){
        const td=document.createElement("td");td.textContent=v;tr.append(td);
      }
      $("latency").append(tr);
    }
  }
}
function pause(){
  if(!gif.complete||!gif.naturalWidth)return;
  if(still.hidden){
    still.width=gif.naturalWidth;
    still.height=gif.naturalHeight;
    still.getContext("2d").drawImage(gif,0,0);
    gif.hidden=true;still.hidden=false;
    $("pause").textContent="恢复动图";
  }else{
    still.hidden=true;gif.hidden=false;
    $("pause").textContent="暂停回放";
  }
}
$("pause").onclick=pause;
if(window.matchMedia("(prefers-reduced-motion: reduce)").matches){
  if(gif.complete)pause();else gif.addEventListener("load",pause,{once:true});
}
refresh();
</script>
</body></html>
"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--review", type=Path, default=Path("review/g1-horizon"))
    parser.add_argument("--output", type=Path, default=Path("runs/g1_horizon/G1-Horizon-Review.zip"))
    args = parser.parse_args()
    package(args.review, args.output)
