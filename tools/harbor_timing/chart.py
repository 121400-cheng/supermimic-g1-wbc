"""Static physical-time chart, derived from the two reviewed paired contrasts."""

import csv
import xml.etree.ElementTree as et
from tools.bridge_review import require
from tools.harbor_timing.plan import OUT


def draw():
    def records(name):
        with (OUT / name).open(encoding="utf8") as f:
            return [r for r in csv.DictReader(f) if r["arm"] == "hexpire"]

    events = {r["width"]: r for r in records("events.csv")}
    starts = {
        (r["width"], r["metric"], float(r["cut"])): r for r in records("onsets.csv")
    }
    root = et.Element(
        "svg",
        xmlns="http://www.w3.org/2000/svg",
        viewBox="0 0 1140 660",
        width="1140",
        height="660",
        role="img",
    )
    et.SubElement(root, "title").text = "双项减幅相对不减幅的首次持续分化时间"
    et.SubElement(
        root, "style"
    ).text = "text{font-family:'Segoe UI','Microsoft YaHei','Noto Sans CJK SC',sans-serif;font-variant-numeric:tabular-nums}"
    ink = "#152d43"
    quiet = "#425b72"
    et.SubElement(root, "rect", width="1140", height="660", fill="#f7f9fc")

    def text(x, y, label, size=15, color=ink, weight=400, anchor="start"):
        et.SubElement(
            root,
            "text",
            x=str(x),
            y=str(y),
            fill=color,
            **{
                "text-anchor": anchor,
                "font-size": str(size),
                "font-weight": str(weight),
            },
        ).text = label

    def x(t):
        return round(185 + 0.26 * (int(t) - 1800), 2)

    def line(a, b, c, d, color, thickness=1):
        et.SubElement(
            root,
            "line",
            x1=str(a),
            y1=str(b),
            x2=str(c),
            y2=str(d),
            stroke=color,
            **{"stroke-width": str(thickness)},
        )

    text(28, 39, "第二次规划前，双脚何时开始偏离对照？", 25, ink, 700)
    text(
        28,
        68,
        "两项共同减幅与不减幅对照  ·  相同物理时刻  ·  单位 ms  ·  圆点标出连续三帧达到条件的第一帧",
        16,
        quiet,
    )
    for b, y in (("267", 107), ("262", 363)):
        e = events[b]
        text(28, y, b + " mm", 20, ink, 700)
        text(
            146,
            y,
            "首次相关写入 "
            + e["rx_write_ms"]
            + "     第二次发起 "
            + e["post_for_admit2_ms"]
            + "     采纳 "
            + e["admit2_ms"]
            + "     共同减幅首触 "
            + e["wall_ms"],
            16,
            ink,
            600,
        )
        text(
            1108,
            y,
            "对照无碰壁" if b == "267" else "对照 4662 碰壁后跌倒",
            15,
            "#9f412b",
            600,
            "end",
        )
        for t in range(2000, 5200, 500):
            line(x(t), y + 18, x(t), y + 195, "#d7e0eb")
            text(x(t), y + 216, str(t), 13, quiet, 400, "middle")
        for i, (label, k, cut, color) in enumerate(
            [
                ("右脚后缘", "R_x", 1, "#086d75"),
                ("右足俯仰", "R_pitch", 0.1, "#086d75"),
                ("左脚后缘", "L_x", 1, "#2856a4"),
                ("左足俯仰", "L_pitch", 0.1, "#2856a4"),
                ("支撑相位", "support", 0, "#844890"),
            ]
        ):
            r = starts[b, k, cut]
            t = r["sustained_ms"]
            h = y + 37 + 35 * i
            text(28, h + 5, label, 15, color, 600)
            line(x(e["rx_write_ms"]), h, x(r["stop_exclusive_ms"]), h, "#ccd7e3")
            et.SubElement(root, "circle", cx=str(x(t)), cy=str(h), r="5.5", fill=color)
            text(x(t) + 11, h - 5, t, 14, color, 700)
        for key, label, color in (
            ("rx_write_ms", "写入", "#425b72"),
            ("admit2_ms", "采纳", "#425b72"),
            ("wall_ms", "首触", "#ac4820"),
        ):
            a = x(e[key])
            line(a, y + 21, a, y + 193, color, 1.7)
            text(a, y + 235, label, 13, color, 600, "middle")
        if b == "262":
            line(x(4662), y + 21, x(4662), y + 193, "#ac4820")
            text(x(4662), y + 235, "对照首触", 13, "#ac4820", 600, "middle")
    text(
        28,
        633,
        "足后缘水平差 > 1 mm   ·   足俯仰差 > 0.1°   ·   支撑相位按双脚承重状态判别   ·   仅在两组较早首触前查找分化",
        15,
        quiet,
    )
    return et.tostring(root, encoding="utf-8", xml_declaration=True)


if __name__ == "__main__":
    p = OUT / "timeline.svg"
    data = draw()
    if p.exists():
        require(p.read_bytes() == data, "Chart changed")
    else:
        with p.open("xb") as f:
            f.write(data)
