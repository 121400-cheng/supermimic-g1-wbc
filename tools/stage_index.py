"""Generate the public stage index and a portable local video gallery."""

from pathlib import Path
import argparse
import json
from hashlib import sha256

ROOT = Path(__file__).resolve().parents[1]
# Slug, task, measurement, representative controller. No duplication of shared weights.
BASE = [
    (
        "omnidirectional_velocity_control",
        "全向速度跟踪",
        "velocity-rl/velocity.json",
        "velocity_rl",
    ),
    ("acrobatic_5skill_wm_ghost", "五技能与世界模型", "five-skills-eval.json", "joint"),
    (
        "loco4d_duck_walk_gate",
        "四维控制与低姿通行",
        "loco4d/loco4d_report.json",
        "loco4d",
    ),
    (
        "sim2sim_push_ice_recovery",
        "跨仿真推力与低摩擦测试",
        "sim2sim/sim2sim_report.json",
        "velocity_rl",
    ),
    (
        "opt2_delay_symmetry_comparison",
        "时延与左右对称性",
        "sim2real_opt2/opt2_report.json",
        "sim2real_4d",
    ),
    (
        "opt3_blind_terrain_traversal",
        "无视觉越障",
        "blind_terrain_opt3/opt3_report.json",
        "blind_terrain_4d",
    ),
    (
        "locomanip_upper_lower_decoupled",
        "上肢动作与下肢行走",
        "locomanip/locomanip_report.json",
        "locomanip",
    ),
    (
        "perceptive_15cm_stairs_gap",
        "地形感知与楼梯",
        "perceptive_wbc/perceptive_report.json",
        "perceptive",
    ),
    (
        "unified_flagship_all_in_one",
        "全身统一控制",
        "unified_flagship/unified_flagship_report.json",
        "unified_flagship",
    ),
    (
        "rma_payload_and_500N_push",
        "在线辨识与负载突变",
        "rma_sysid/rma_sysid_push_report.json",
        "unified_flagship",
    ),
]
STAGES = [
    ("showcase", "地形感知续训"),
    ("ascent", "楼梯和链路时延"),
    ("alignment", "采样与执行时钟对齐"),
    ("adaptation", "执行器扰动适应"),
    ("foothold", "落脚奖励与几何校验"),
    ("stride", "跨沟步幅规划"),
    ("step", "相位抬脚与落点修正"),
    ("fusion", "多帧沟沿估计"),
    ("lead", "提前落脚与响应补偿"),
    ("horizon", "不确定性和约束预测"),
    ("relay", "实时调度与后备策略"),
    ("rebound", "触壁后恢复"),
    ("pivot", "自适应阻抗与平衡预瞄"),
    ("cadence", "卸载和步态恢复"),
    ("foresight", "提前预测触壁"),
    ("arc", "摆腿重规划与逆动力学"),
    ("span", "全足轨迹与地形净空"),
    ("tide", "骨盆垂直运动预测"),
    ("reach", "执行器响应与落点净空"),
    ("anchor", "提前规划与落脚稳定"),
    ("landing", "首次摆腿补偿"),
    ("tempo", "首次补偿与有源接管"),
    ("strata", "全身时空联合规划"),
    ("pact", "接触动力学与收发协同"),
    ("accord", "支撑切换与安装响应"),
    ("pulse", "异步规划与收包反馈"),
]


def entries():
    for name, title, data, model in BASE:
        f = "results/gifs/" + name
        path = (
            "releases/g1-joint/"
            if model == "joint"
            else f"results/onnx/policy_{model}_g1.onnx"
        )
        yield dict(
            name=title,
            title=title,
            group="基础控制",
            model=path,
            kind="权重" if model == "joint" else "ONNX",
            data="results/" + data,
            mp4=f + ".mp4",
            gif=f + ".gif",
        )
    for i, (name, title) in enumerate(STAGES):
        prefix = "docs/media/stages/" + name
        review = "review/g1-" + name + "/"
        if i < 6:
            model = f"releases/g1-baselines/{name}.onnx"
            kind = "ONNX"
        elif i <= 10:
            model = f"releases/g1-{name}-v1/G1-{name.title()}.zip"
            kind = "模型包"
        else:
            model = "tools/" + name + "_rt/"
            kind = "控制器"
        if name == "step":
            prefix = "docs/media/comparison"
        yield dict(
            name=name.title(),
            title=title,
            group="训练与对齐" if i < 6 else "策略与预测" if i <= 10 else "控制与接触",
            model=model,
            kind=kind,
            report="cpp_deploy/" + name.upper() + ".md",
            data="review/g1-showcase.json"
            if name == "showcase"
            else review + "scores.csv",
            mp4="docs/media/g1.mp4" if name == "showcase" else prefix + ".mp4",
            gif=prefix + ".gif"
            if i <= 6 or name == "pulse"
            else review + "comparison.gif",
        )


def generate():
    rows = list(entries())
    for row in rows:
        for field in ("model", "report", "data", "mp4", "gif"):
            if field in row:
                f = ROOT / row[field]
                if not f.exists() or f.stat().st_size == 0 and not f.is_dir():
                    raise ValueError(f"Missing {f}")
    for media in ("mp4", "gif"):
        if len(set(r[media] for r in rows)) != len(rows):
            raise ValueError("Repeated clip")
    docs = [
        "# SuperMimic G1 · 36 组实验与演示",
        "",
        "[项目首页](README.md) · [逐阶段研究记录](RESEARCH.md) · [本地视频展厅](docs/index.html) · [六轴系统辨识参数](releases/g1-baselines/sysid/)",
        "",
        "每组列出代表材料。早期策略有多种消融分支，演示文件仅代表其中一组。Rebound 至 Pulse 复用 [Relay 主策略](releases/g1-relay-v1/G1-Relay.zip) 和 [Lead 后备策略](releases/g1-lead-v1/G1-Lead.zip)，各行链接指向相应的控制器与权重。不同试验组的策略组合和输入接口见分项报告。",
        "",
        "Fusion 至 Accord 的 MP4 按原始 GIF 帧和播放时长转码。Pulse 重新仿真四条轨迹并验证原记录摘要，提供 [选片与哈希](docs/media/stages/pulse.json)。RMA 的估计器由 [实验脚本](rma_sysid_push_recovery.py) 在线实验前拟合，表内链接为其行走策略。",
        "",
    ]
    for group in ("控制与接触", "策略与预测", "训练与对齐", "基础控制"):
        docs += [
            "## " + group,
            "",
            "| 项目与报告 | 数据 | 模型与实现 | 视频 | 动图 |",
            "|---|---|---|---|---|",
        ]
        for r in reversed(rows):
            if r["group"] != group:
                continue
            label = (
                f"[{r['name']} · {r['title']}]({r['report']})"
                if "report" in r
                else r["title"]
            )
            docs.append(
                f"| {label} | [结果]({r['data']}) | [{r['kind']}]({r['model']}) | [MP4]({r['mp4']}) | [GIF]({r['gif']}) |"
            )
        docs.append("")
    out = {"STAGES.md": "\n".join(docs)}
    html = (ROOT / "tools/stage_gallery.html").read_text(encoding="utf8")
    out["docs/index.html"] = html.replace(
        "__CLIPS__", json.dumps(rows[::-1], ensure_ascii=False, separators=(",", ":"))
    )
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    for name, data in generate().items():
        path = ROOT / name
        if args.verify:
            if path.read_bytes() != data.encode():
                raise ValueError(name)
        else:
            path.write_bytes(data.encode())
        print(name, sha256(path.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
