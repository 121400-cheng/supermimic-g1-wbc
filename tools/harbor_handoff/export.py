"""Compact evidence for the handoff experiment, generated from portable receipts."""

import csv
import io
from itertools import groupby
from tools.harbor_handoff import probe, review as rr
from tools.harbor_expiry import review as expiry
from tools.harbor_handoff.protocol import OUT, raw, require


def export_csv(pairs):
    items = []
    for k, pair in pairs.items():
        baseline = pair["records"]["hwatch"]
        for mode, row in pair["records"].items():
            if mode == "hwatch" and pair["cohort"] == "retrospective":
                continue  # reference reused, not a new run
            first = (
                rr.first_reference("hpersist" if mode == "hexpire" else mode, baseline)
                or {}
            )
            audit = pair["audit"][mode]
            items.append(
                dict(
                    cohort=pair["cohort"],
                    key=k,
                    mode=mode,
                    first_grant_tick=first.get("tick"),
                    first_grant_local_ms=2 * first["local"] if first else None,
                    reference_target_ds=first.get("target"),
                    p_at_grant=first.get("p"),
                    release_tick=next(
                        (w["release"] for w in audit if w.get("release") is not None),
                        None,
                    ),
                    acted_ticks=sum(w["applied"] for w in audit),
                    after_horizon_ticks=sum(w["after_horizon"] for w in audit),
                    low_probability_ticks=sum(w["after_low"] for w in audit),
                    same_motion_as_watch=rr.same_motion(row, baseline),
                    **{
                        f: row[f]
                        for f in (
                            "passed",
                            "clean_pass",
                            "fall",
                            "stop",
                            "wall",
                            "pit",
                            "above950",
                            "window_rmse",
                            "end_x_m",
                        )
                    },
                    first_peak_n=row["windows"][0]["peak_n"]
                    if row["windows"] and row["windows"][0]["truth_count"] == 100
                    else None,
                    reads=len(row["events"]),
                    max_solve_us=max(
                        (e["solver_us"] for e in row["events"]), default=None
                    ),
                    over_10_ms=sum(e["solver_us"] > 10000 for e in row["events"]),
                    physical_csv=row["csv_sha256"],
                )
            )
    out = io.StringIO()
    writer = csv.DictWriter(out, fieldnames=items[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(items)
    return out.getvalue().encode()


def chart(pairs, retest):
    selected = [
        (k, p)
        for k, p in pairs.items()
        if p["cohort"] == "failure"
        or k.startswith("gap262_offset109_")
        or (k.startswith("gap223_offset105_") and k.endswith("/s1"))
    ]
    selected.extend((k, p) for k, p in retest.items() if p["cohort"] == "prospective")
    require(len(selected) == 12, "Case list")
    out = [
        """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1224 1040" role="img" aria-labelledby="title desc">
<title id="title">支撑交接的进入和退出时机</title>
<desc id="desc">按原控制器首次规划采纳后的时钟，对照预测、10 毫秒后的承重和首次卸载许可。右侧为各分支完整仿真结果。</desc>
<rect width="1224" height="1040" rx="12" fill="#f6f8f7"/>
<g font-family="system-ui,Microsoft YaHei,sans-serif" font-size="15" fill="#18353b">
<text x="28" y="39" font-size="23" font-weight="700">支撑交接 · 什么时候允许卸载？</text>
<text x="1194" y="38" text-anchor="end" fill="#587473">G1 HARBOR    /    MuJoCo SIL</text>
<rect x="29" y="61" width="24" height="9" fill="#2468a1"/><text x="61" y="71">预测 ≥ 0.50</text>
<rect x="196" y="61" width="24" height="9" fill="#108373"/><text x="228" y="71">目标时刻实际双支撑</text>
<circle cx="441" cy="66" r="5" fill="#c44836"/><text x="454" y="71">旧版首次许可</text>
<path d="M625 60l6 6 -6 6 -6 -6Z" fill="#5a3898"/><text x="638" y="71">连续 13 拍首次许可</text>
<text x="1194" y="70" text-anchor="end" fill="#587473">首窗决策时刻 / ms</text>
<text x="28" y="116">路线与策略</text>"""
    ]

    def pos(j):
        return 195 + 5 * j

    def title(x, y, t, color="#18353b"):
        out.append(
            f'<text x="{x}" y="{y}" text-anchor="middle" fill="{color}">{t}</text>'
        )

    for j in range(0, 97, 16):
        x = pos(j)
        out.append(f'<path d="M{x} 128V968" stroke="#cddbd9"/>')
        title(x, 116, 2 * j)
    for j, label in enumerate(("仅记录", "旧版", "仅延时", "持续复核", "到期恢复")):
        title(756 + j * 94, 116, label)

    def bars(v, y, color):
        for show, g in groupby(enumerate(v), key=lambda t: t[1]):
            if show:
                indices = [i for i, value in g]
                out.append(
                    f'<rect x="{pos(indices[0])}" y="{y}" width="{5 * len(indices)}" height="9" fill="{color}"/>'
                )

    for i, (key, p) in enumerate(selected):
        r = dict(p["records"])
        if key in retest:
            r["hexpire"] = retest[key]["records"]["hexpire"]
        y = 164 + 70 * i
        w = r["hwatch"]["windows"][0]
        width = key.split("_")[0][3:]
        suffix = {
            "new": "留出",
            "probe": "补测",
            "prospective": "验证",
            "failure": "回归",
        }[p["cohort"]]
        out.append(
            f'<path d="M24 {y - 35}H1200" stroke="#cddbd9"/><text x="28" y="{y + 5}">{width} mm · {key[-2:]} · {suffix}</text>'
        )
        bars([v >= 0.5 for v in w["probability"]], y - 11, "#2468a1")
        bars(rr.bits(w["truth"], w["truth_count"])[4:], y + 4, "#108373")
        for j, arm in enumerate(("hwatch", "hblend", "hwait", "hpersist", "hexpire")):
            if arm not in r:
                title(756 + j * 94, y + 5, "—")
                continue
            a = r[arm]
            result = (
                "跌倒"
                if a["fall"]
                else "停机"
                if a["stop"]
                else "净通过"
                if a["clean_pass"]
                else "通过"
                if a["passed"]
                else "未通过"
            )
            title(
                756 + j * 94,
                y + 5,
                result,
                {"跌倒": "#b13525", "净通过": "#067260"}.get(result, "#18353b"),
            )
            if arm == "hexpire":
                continue
            _, k = rr.decision(w["probability"], arm)
            if k is None:
                continue
            if arm == "hblend":
                out.append(
                    f'<circle cx="{pos(k)}" cy="{y - 17}" r="5" fill="#c44836"/>'
                )
            if arm == "hpersist":
                out.append(
                    f'<path d="M{pos(k)} {y - 23}l6 6 -6 6 -6 -6Z" fill="#5a3898"/>'
                )
    out.append("""<path d="M24 969H1200" stroke="#cddbd9"/>
<text x="28" y="998">时序来自仅记录分支。每列为 2 ms，绿条按预测目标对齐，即该列时刻往后 10 ms 的实际承重。</text>
<text x="28" y="1022">右侧是整场结果。仅延时将旧版许可推迟 20 ms。破折号表示该分支未跑，无紫色标记表示首窗未授权。</text>
</g></svg>
""")
    return "\n".join(out).encode()


def assets():
    require(
        rr.report() == raw(OUT / "summary.json")
        and probe.report() == raw(OUT / "probe-summary.json"),
        "Summary drift",
    )
    main, _ = rr.load()
    extra, _ = probe.load()
    require(expiry.report() == raw(expiry.OUT / "summary.json"), "Expiry summary drift")
    followup, _, _ = expiry.load()
    return {
        "scores.csv": export_csv({**main, **extra}),
        "expiry/scores.csv": export_csv(followup),
        "handoff.svg": chart({**main, **extra}, followup),
    }


if __name__ == "__main__":
    for name, data in assets().items():
        path = OUT / name
        if path.exists():
            require(path.read_bytes() == data, "Refuse to overwrite existing " + name)
        else:
            with path.open("xb") as f:
                f.write(data)
