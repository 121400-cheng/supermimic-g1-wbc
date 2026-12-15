"""Show every upper-bound miss in the novel panel, including vetoed switches."""

from csv import DictReader
from pathlib import Path
import re
from tools.harbor_risk import OUT


def render():
    with (OUT / "plan-scores.csv").open(encoding="utf8", newline="") as src:
        rows = [
            r
            for r in DictReader(src)
            if r["eligible"] == "True" and r["panel"] == "novel"
        ]
    misses = [r for r in rows if float(r["observed_mrad"]) > float(r["upper_mrad"])]
    if len(rows) != 30 or len(misses) != 3:
        raise ValueError("Chart population changed")
    elements = [
        """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1024 330" role="img" aria-labelledby="title desc">
<title id="title">新六路中跟踪误差增量超过经验上界的三个窗口</title>
<desc id="desc">横轴为 160 毫秒安装目标跟踪误差增量，单位毫弧度。圆圈代表估计值，红点代表对照仿真测量值。</desc>
<rect width="1024" height="330" rx="12" fill="#f4f6f3"/>
<g font-family="system-ui, Microsoft YaHei, sans-serif" fill="#17393d" font-size="16">
<text x="30" y="42" font-size="23" font-weight="700">误差增量超过经验上界的 3 个窗口</text>
<text x="30" y="72" fill="#53696b">新六路 · 30 个可比窗口 · 首次提前量 0 ms 相对 6 ms</text>
<circle cx="616" cy="38" r="6" fill="white" stroke="#126c68" stroke-width="3"/>
<text x="632" y="44">模型上界</text>
<circle cx="756" cy="38" r="6" fill="#ba4936"/><text x="772" y="44">仿真实测</text>
<text x="992" y="44" text-anchor="end">mrad</text>
<path d="M30 91H994" stroke="#c8d7d3"/>"""
    ]

    def at(value):
        return 258 + 86 * value

    for j in range(7):
        x = at(j)
        elements.append(
            f'<path d="M{x} 114V278" stroke="#cfdbd7"/><text x="{x}" y="304" text-anchor="middle" fill="#53696b">{j}</text>'
        )
    for i, r in enumerate(misses):
        match = re.fullmatch(
            r"gap(\d+)_offset-?\d+_v\d+_(stress|jitter)/(s[12])", r["key"]
        )
        width, kind, policy = match.groups()
        mode = "动态" if kind == "stress" else "抖动"
        upper = float(r["upper_mrad"])
        actual = float(r["observed_mrad"])
        y = 143 + 57 * i
        a, b = at(upper), at(actual)
        label = (
            "切换后丢失通过"
            if r["reason"] == "switch" and r["base_passed"] > r["risk_passed"]
            else "保留原动作"
        )
        color = "#a53929" if r["reason"] == "switch" else "#53696b"
        elements.append(f"""<text x="30" y="{y + 6}" font-weight="600">{width} mm · {mode} · {policy}</text>
<path d="M{a} {y}H{b}" stroke="#e09d89" stroke-width="5"/>
<circle cx="{a}" cy="{y}" r="6" fill="white" stroke="#126c68" stroke-width="3"/>
<circle cx="{b}" cy="{y}" r="6" fill="#ba4936"/>
<text x="{a - 14}" y="{y + 6}" text-anchor="end" fill="#126c68">{upper:.2f}</text>
<text x="{b + 14}" y="{y + 6}" fill="#a53929">{actual:.2f}</text>
<text x="990" y="{y + 6}" text-anchor="end" font-weight="600" fill="{color}">{label}</text>""")
    elements.append("</g></svg>\n")
    return "\n".join(elements).encode()


if __name__ == "__main__":
    Path(OUT, "misses.svg").write_bytes(render())
