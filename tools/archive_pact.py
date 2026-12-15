"""Three fixed Pact trials, eight controllers each, for independent SIL."""

from __future__ import annotations

import argparse
import csv
from hashlib import sha256
from inspect import getsource
import json
import math
from pathlib import Path
import struct
import tempfile
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from tools import archive_strata as prior
from tools import eval_pact as ev
from tools.servo_stress import require
from tools.step_data import check, sha

OUTPUT = Path("runs/g1_pact/G1-Pact-SIL.zip")
TRIALS = (
    ("gap216_offset-97_v81_stress", "s1"),
    ("gap229_offset112_v80_primary", "s1"),
    ("gap256_offset-112_v82_stress", "s1"),
)
ARMS = ("strata", "contact", "cautious", "send", "listen", "duplex", "fusion", "pact")
FILES = ev.sim.FILES
planner = prior.planner
patch_scene = prior.patch_scene
drive_ok = prior.drive_ok


replay_authority = prior.replay_authority
instrument_wire = prior.instrument_wire


def replay_risk(row, header):
    """Independent scalar replay of the first-action charge from the frozen table."""
    text = header.read_text(encoding="ascii")

    def vector(name):
        section = text.split(name + "[]={", 1)[1].split("};", 1)[0]
        return [float(v) for v in section.split(",")]

    scale = vector("scale")
    h, prior = map(
        float, text.split("constexpr double h=", 1)[1].split(";", 1)[0].split(",prior=")
    )
    rows = text.split("samples[][19]={", 1)[1].split("};", 1)[0]
    samples = [
        [float(v) for v in line.strip(" {},").split(",")]
        for line in rows.strip().splitlines()
    ]

    def eval_x(names):
        x = [float(row[k]) for k in names.split()]
        x[-2] -= x[-1]
        m = b = prior
        f = g = c = prior * 0.5
        nearest = 0.0
        for sample in samples:
            distance = sum(
                ((a - z) / s) ** 2
                for a, z, s in zip(x, sample[:14], scale, strict=True)
            )
            k = math.exp(-0.5 * distance / (14 * h * h))
            nearest = max(nearest, k)
            w, u = k * sample[14], k * sample[15]
            m += w
            b += u
            f += w * sample[16]
            g += w * sample[17]
            c += u * sample[18]
        return f / m, g / m, c / b, 1.0 - nearest * (1.0 - prior / min(m, b))

    base = eval_x(
        "refFore drift_mm tilt_rad hazard slow next_risk vx600 pair_p initialZ refExt refRoll refPitch ref_rise ref_rise"
    )
    chosen = eval_x(
        "fore_mm drift_mm tilt_rad hazard slow next_risk vx600 pair_p chosenZ extension rot_r rot_p stance_rise rise"
    )
    return sum(
        w * max(0.0, v - u) for u, v, w in zip(base, chosen, vector("w"), strict=True)
    )


def signals(plant, diag, arm, header=None):
    """Verify the alarm and recovery decision, scope, and active packet delivery."""
    if arm not in (
        "strata",
        "contact",
        "cautious",
        "send",
        "listen",
        "duplex",
        "fusion",
        "pact",
    ):
        raise ValueError("Unexpected controller")
    with plant.open(encoding="ascii", newline="") as f:
        states = list(csv.DictReader(f))
    with diag.open(encoding="ascii", newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows or len(rows) != len(states):
        raise ValueError("Mismatched command stream")
    result = dict(
        alerts=0,
        confirmed=0,
        retries=0,
        plans=0,
        changed_plans=0,
        projected=0,
        vetoed=0,
        penalized=0,
        charged_plans=0,
        tx_shaped_ms=0,
        raw_ms=0,
        send_veto_axes=0,
        peak_raw_nm=0.0,
        mixed_plans=0,
        rx_bias_ms=0,
        rx_ff_ms=0,
        wire_ff_ms=0,
        corrected_ms=0,
        receiving_ms=0,
        repeated_correction_ms=0,
        reclip_axes=0,
        peak_delta_nm=0.0,
        peak_ff_nm=0.0,
        peak_bias_rad=0.0,
        peak_caution=0.0,
    )
    study = receiver = True
    search = 2
    sender = arm in ("send", "duplex", "fusion", "pact")
    newer = arm in ("listen", "duplex", "fusion", "pact")
    whole = arm in ("contact", "cautious", "fusion", "pact")
    safe = arm in ("cautious", "pact")
    state = {}
    latch = None
    packet = 0

    def values(row, prefix):
        return tuple(float(row[prefix + "_" + k]) for k in "hka")

    for i, (r, d) in enumerate(zip(states, rows, strict=True)):
        if (
            int(d["tick"]) != i
            or int(d["seq"]) != int(r["policy_seq"])
            or float(d["actuator_ms"]) != 8
        ):
            raise ValueError("Clock or budget mismatch")
        if not all(math.isfinite(float(v)) for v in d.values()):
            raise ValueError("Invalid telemetry")
        live = bool(int(d["enabled"]) and int(d["near"]))
        alert = int(d["adaptive"])
        eta = float(d["eta"])
        if (
            alert not in (-1, 0, 1)
            or not (eta == 0 if alert < 0 else 40 <= eta <= 120)
            or eta != float(d["chosen_eta"])
        ):
            raise ValueError("Unexpected alarm")
        trigger = planner(rows, i, "confirm", state, alert)
        retry = int(d["retry"])
        gate = int(d["gate"])
        if retry not in (0, 1) or (
            retry
            and (
                gate != 2
                or not live
                or eta - 8 < 46
                or float(d["policy_age_ms"]) + 8 >= 50
            )
        ):
            raise ValueError("Invalid recovery")
        if retry:
            trigger = alert
        if int(d["trigger"]) != trigger or int(d["compact"]) != 0:
            raise ValueError("Unexpected commitment")
        caution = float(d["caution"])
        risk = float(d["hazard"])
        tilt = float(d["tilt_rad"])
        drift = float(d["drift_mm"])
        if not (
            0 <= caution <= 1
            and 0 <= risk <= 1
            and 0 <= tilt <= 1.600001
            and abs(drift) <= 500.001
        ):
            raise ValueError("Invalid forecast")
        if alert < 0 and any((caution, risk, tilt, drift)):
            raise ValueError("Unauthorized forecast")
        motion = int(d["stage"]) > 0
        start = motion and float(d["elapsed"]) == 0
        progress, dx, vx, slow, pair, far = [
            float(d[k])
            for k in ("progress", "dx900", "vx600", "slow", "pair_p", "next_risk")
        ]
        if (not study or alert < 0) and any((progress, dx, vx, slow, pair, far)):
            raise ValueError("Unexpected tempo forecast")
        if not (
            -1.55 <= dx <= 2.56
            and -1.5 <= vx <= 2.5
            and all(0.0 <= v <= 1.0 for v in (progress, slow, pair, far))
        ):
            raise ValueError("Invalid tempo prediction")
        variant = int(d["variant"])
        tested, feasible = int(d["tested"]), int(d["feasible"])
        if (
            int(d["search"]) != search
            or int(d["use_rx"]) != int(receiver)
            or not (
                0 <= variant <= 11
                or whole
                and variant in (40, 41, 42, 44, 45, 46, 48, 49, 50)
            )
            or not 0 <= feasible <= tested <= (21 if whole else 12)
            or (
                variant
                and (
                    not feasible or float(d["chosenZ"]) + 0.05001 < float(d["initialZ"])
                )
            )
            or not 0 <= float(d["extension"]) <= 0.030001
            or max(abs(float(d[k])) for k in ("rot_r", "rot_p")) > 0.016001
        ):
            raise ValueError("Invalid search")
        projected = int(d["projected"])
        veto = int(d["wrenchVeto"]) + int(d["heightVeto"])
        penalized = int(d["penalized"])
        charge = float(d["riskCharge"])
        active_risk = bool(safe and result["plans"] == 0)
        if (
            int(d["wrenchOn"]) != int(whole)
            or int(d["newRx"]) != int(newer)
            or not 0 <= veto <= projected <= feasible * int(whole)
            or bool(int(d["riskOn"])) != active_risk
            or not 0 <= penalized <= feasible * int(active_risk)
            or not 0 <= charge <= int(penalized > 0)
        ):
            raise ValueError("Unauthorized candidate search")
        if active_risk and start and header is not None:
            risk_path = header.parent.parent / "pact_rt/risk.hpp"
            if abs(charge - replay_risk(d, risk_path)) > 1.0e-6:
                raise ValueError("Unmatched risk charge")
        result["projected"] += projected
        result["vetoed"] += veto
        result["penalized"] += penalized
        result["charged_plans"] += int(charge > 0 and start)
        if start != (trigger >= 0 and int(d["skip"]) == 0) or (
            start and int(d["leg"]) != trigger
        ):
            raise ValueError("Wrong intervention")
        mix, uncertainty = float(d["mix"]), float(d["uncertain"])
        ordinal = result["plans"] + int(start) if study and motion else 0
        if (
            int(d["ordinal"]) != ordinal
            or progress
            or int(d["held"])
            or int(d["constrained"])
        ):
            raise ValueError("Unexpected decision")
        if start:
            if int(d["candidate"]) < 0:
                raise ValueError("Missing IK solution")
            adaptive = ordinal == 1
            if adaptive:
                if not (0 <= mix <= 1 and 0 <= uncertainty <= 1):
                    raise ValueError("Invalid authority")
                if header is not None:
                    gain, u = replay_authority(d, header)
                    if max(abs(gain - mix), abs(u - uncertainty)) > 1.0e-6:
                        raise ValueError("Unmatched adaptive estimate")
                result["mixed_plans"] += int(mix < 1)
            elif (mix, uncertainty) != (float(study), 0):
                raise ValueError("Unauthorized authority")
            result["changed_plans"] += int(variant != 0)
            latch = (mix, uncertainty)
        if not motion:
            latch = None
        if (mix, uncertainty) != (latch if motion else (0.0, 0.0)):
            raise ValueError("Changed plan latch")
        compensated = live and motion
        if int(d["compensated"]) != int(compensated):
            raise ValueError("Wrong inverse path")
        ff = float(d["ff"])
        bias = float(d["bias"])
        if not (
            0 <= ff <= 4.00001
            and 0 <= bias <= 0.055001
            and 0 <= float(d["stance"]) <= 0.030001
            and 0 <= float(d["waist"]) <= 0.016001
        ):
            raise ValueError("Output bounds")
        if (ff or bias) and not (motion and live):
            raise ValueError("Unauthorized action")
        result["alerts"] += int(alert >= 0)
        result["confirmed"] += int(gate == 1)
        result["retries"] += retry
        result["plans"] += int(start)
        for k, v in (
            ("peak_bias_rad", bias),
            ("peak_ff_nm", ff),
            ("peak_caution", caution),
        ):
            result[k] = max(result[k], v)
        raw = values(d, "raw")
        sent = values(d, "send")
        shaped = bool(int(d["txActive"]))
        clipped = int(d["txVeto"])
        if (
            shaped != bool(sender and compensated and int(d["seq"]))
            or not 0 <= clipped <= 3 * int(shaped)
            or (not shaped and raw != sent)
            or any(
                (a * b < 0 or abs(b) > abs(a) + 1.01e-6 or abs(a) > limit + 1e-5)
                for a, b, limit in zip(raw, sent, (4.0, 4.0, 3.0), strict=True)
            )
        ):
            raise ValueError("Unauthorized shaping")
        result["tx_shaped_ms"] += 2 * int(raw != sent)
        result["send_veto_axes"] += clipped
        result["raw_ms"] += 2 * int(any(raw))
        result["peak_raw_nm"] = max(result["peak_raw_nm"], max(map(abs, raw)))
        if abs(max(map(abs, sent)) - ff) > 1.0e-7:
            raise ValueError("Wrong transmitted peak")
        q = int(r["packet_seq"])
        if (
            not packet <= q <= i + 1
            or int(d["packet"]) != q
            or int(d["fresh"]) != int(q != packet)
        ):
            raise ValueError("Wrong packet order")
        fresh = q != packet
        packet = q
        valid = bool(int(r["applied_seq"]) and not int(r["stop"]))
        age = 2 * (i + 1 - q)
        if valid and (
            q < 1
            or age > 24
            or int(r["send_age_us"]) != age * 1000
            or int(rows[q - 1]["seq"]) != int(r["applied_seq"])
        ):
            raise ValueError("Wrong packet timing")
        tx = rows[q - 1] if valid else None
        receiving = valid and receiver and int(tx["stage"]) > 0
        clipped = int(d["reclip"])
        if (
            int(d["arrival_ms"]) != (age if valid else -1)
            or int(d["receiving"]) != int(receiving)
            or not 0 <= clipped <= 3 * int(receiving)
        ):
            raise ValueError("Wrong receiver state")
        before, after = values(d, "in"), values(d, "out")
        if before != (values(tx, "send") if valid else (0.0, 0.0, 0.0)):
            raise ValueError("Unmatched sender")
        if (not receiving and before != after) or any(
            abs(b) > abs(a) + 1.01e-6 or a * b < 0
            for a, b in zip(before, after, strict=True)
        ):
            raise ValueError("Unauthorized torque correction")
        delta = max(abs(b - a) for a, b in zip(before, after, strict=True))
        result["peak_delta_nm"] = max(result["peak_delta_nm"], delta)
        result["reclip_axes"] += clipped
        result["receiving_ms"] += 2 * int(receiving)
        result["corrected_ms"] += 2 * int(bool(delta))
        result["repeated_correction_ms"] += 2 * int(bool(delta) and not fresh)
        result["wire_ff_ms"] += 2 * int(any(before))
        result["rx_ff_ms"] += 2 * int(any(after))
        result["rx_bias_ms"] += 2 * int(valid and float(tx["bias"]) > 0)
    return result


def verify_vectors(folder, plant, diag, arm):
    """Match raw IEEE-754 commands before transport, before install and in the plant."""

    def vectors(filename):
        return list(struct.iter_unpack("<29f", (folder / filename).read_bytes()))

    def declared(row, prefix, leg):
        raw = [0.0] * 29
        for j, k in zip((0, 3, 4), "hka", strict=True):
            value = float(row[prefix + "_" + k])
            if value and leg not in (0, 1):
                raise ValueError("Unexpected leg")
            if value:
                raw[leg * 6 + j] = value
        return struct.unpack("<29f", struct.pack("<29f", *raw))

    original = vectors("authorized.f32")
    sent = vectors("sent.f32")
    wire = vectors("wire.f32")
    applied = vectors("received.f32")
    with plant.open(encoding="ascii", newline="") as f:
        rows = list(csv.DictReader(f))
    with diag.open(encoding="ascii", newline="") as f:
        commands = list(csv.DictReader(f))
    zero = (0.0,) * 29
    raw_ms = shaped_ms = 0
    corrected = installed = arrived = 0
    for i, (r, d, raw, tx, rx, out) in enumerate(
        zip(rows, commands, original, sent, wire, applied, strict=True)
    ):
        if (
            raw != declared(d, "raw", int(d["leg"]))
            or any(
                (
                    not math.isfinite(a)
                    or abs(a) > 4.00001
                    or a * b < 0
                    or abs(b) > abs(a) + 1.01e-6
                )
                for a, b in zip(raw, tx, strict=True)
            )
            or (
                raw != tx
                and (
                    arm not in ("send", "duplex", "fusion", "pact")
                    or not int(d["txActive"])
                )
            )
        ):
            raise ValueError("Invalid pre-send vector")
        raw_ms += 2 * int(any(raw))
        shaped_ms += 2 * int(raw != tx)
        if tx != declared(d, "send", int(d["leg"])) or any(
            not math.isfinite(v) or abs(v) > 4.00001 for v in tx
        ):
            raise ValueError("Invalid sent vector")
        q = int(r["packet_seq"])
        valid = int(r["applied_seq"]) and not int(r["stop"])
        if valid and not 1 <= q <= i + 1:
            raise ValueError("Unknown packet")
        side = int(commands[q - 1]["leg"]) if valid else -1
        if rx != (sent[q - 1] if valid else zero) or rx != declared(d, "in", side):
            raise ValueError("Changed wire vector")
        if (
            out != declared(d, "out", side)
            or (
                out != rx
                and (
                    arm
                    not in (
                        "strata",
                        "contact",
                        "cautious",
                        "send",
                        "listen",
                        "duplex",
                        "fusion",
                        "pact",
                    )
                    or not int(d["receiving"])
                )
            )
            or any(
                not math.isfinite(v) or v * u < 0 or abs(v) > abs(u) + 1.01e-6
                for v, u in zip(out, rx, strict=True)
            )
        ):
            raise ValueError("Changed installed vector")
        arrived += 2 * int(any(rx))
        installed += 2 * int(any(out))
        corrected += 2 * int(out != rx)
    return dict(
        ticks=len(sent),
        raw_ms=raw_ms,
        tx_shaped_ms=shaped_ms,
        joint_samples=29 * len(sent),
        wire_ff_ms=arrived,
        rx_ff_ms=installed,
        corrected_ms=corrected,
    )


def instrument_sender(source):
    """Read all 29 controller axes before the proposed sender stage."""
    path = source / "tools/pact_rt/send.inc"
    hook = "        std::copy_n(out.tau_ff.begin(),12,e.authorizedFF.begin());"
    content = path.read_text(encoding="utf8")
    if content.count(hook) != 1:
        raise ValueError("Unexpected sender probe hook")
    code = (
        '        { static std::ofstream raw_log("authorized.f32",std::ios::binary);\n'
        "          raw_log.write(reinterpret_cast<const char*>(out.tau_ff.data()),29*sizeof(float));\n"
        '          if(!raw_log)throw std::runtime_error("presend log failed"); }\n'
    )
    path.write_text(content.replace(hook, code + hook), encoding="utf8")
    header = source / "tools/pact_rt/link.hpp"
    header.write_text(
        "#include <fstream>\n" + header.read_text(encoding="utf8"), encoding="utf8"
    )


def make_runner():
    runner = prior.RUNNER
    runner = (
        runner[: runner.index("def signals(")]
        + "\n\n".join(
            getsource(f)
            for f in (replay_risk, signals, verify_vectors, instrument_sender)
        )
        + "\n\n"
        + runner[runner.index("def instrument_wire(") :]
    )
    for before, after in (
        ("G1 Strata three-case seven-arm", "G1 Pact three-case eight-arm"),
        ('"tools/strata_rt"', '"tools/pact_rt"'),
        ("g1_strata_sim", "g1_pact_sim"),
        ("g1-strata-", "g1-pact-"),
        (
            'runner=build/"tempo/landing/anchor/runner"',
            'runner=build/"strata/tempo/landing/anchor/runner"',
        ),
        (
            "    instrument_wire(source)\n",
            "    instrument_wire(source)\n    instrument_sender(source)\n",
        ),
        (
            '("wire_ff_ms","rx_ff_ms","corrected_ms")',
            '("raw_ms","tx_shaped_ms","wire_ff_ms","rx_ff_ms","corrected_ms")',
        ),
        ("seven arms each, all 105", "eight arms each, all 120"),
    ):
        require(
            before in runner
            and (before == "g1_strata_sim" or runner.count(before) == 1),
            "Missing runner hook " + before,
        )
        runner = runner.replace(before, after)
    return runner


RUNNER = make_runner()

README = """# G1 Pact 三场独立复现

完整解压到 Linux 或 WSL 的 Linux 文件系统。环境需要 x86-64 Linux、Python 3.11+、
MuJoCo 4.0.1、ONNX Runtime 1.32.0、支持 C++20 的 g++、Ninja 和 CMake 3.20+。
进入目录后使用新输出路径执行

    python3 run_sil.py --output ~/pact-results

不指定输出目录时，复验完成后移除临时文件。安装依赖后无需原仓库、显示器或网络。
复现包含 s1 主策略和备用策略，三套 MJB 场景通过稀疏字节差存储，读取时还原并验证摘要。
两场压力条件使用包内的推理耗时回放。所有条件的控制器计划预算均为 8 ms。

| 条件 | 传感 / 执行 / 抖动，ms | 驱动 | 类别 |
|---|---|---|---|
| gap216_offset-97_v81_stress | 8 / 12 / 4 | 动态 | 历史回归 |
| gap229_offset112_v80_primary | 8 / 8 / 0 | 标称 | 历史回归 |
| gap256_offset-112_v82_stress | 8 / 12 / 4 | 动态 | 新路线 |

各场运行八组，均包含 Strata 的首段自适应前馈。以 strata 为对照。contact 加入支撑动力学，
cautious 再加首段候选风险约束。send、listen、duplex 分别修改发送端、接收端、双端。
fusion 结合支撑动力学与双端修正。pact 在 fusion 的基础上加入首段候选风险约束。

## 核对结果

results.json 以条件和控制器命名。每轮 24 条轨迹，核对物理、诊断、姿态、伺服和驱动共
120 份输出。共两轮，第二轮在 probe 下以修改后的临时源码加入探针。重新编译的可执行程序
摘要可随构建目录变化，全部输出要求逐字节匹配并保留失败。manifest.json 的 campaign
保存生成此包的完整试验输入和输出摘要，示例只用于复现固定样本。

trace.diag.csv 含首次动作的风险代价 riskCharge 和参与正惩罚的候选数 penalized。
风险项加入 0.00075 × riskCharge，原始和选中候选都用冻结样本表在 Python 独立复算。
先前的混合系数 mix 和不确定度 uncertain 也独立复算，误差限值 1e-6。

每 2 ms 核对全部 29 轴前馈。authorized.f32 是发送端修正前的授权，sent.f32 为入队，
wire.f32 为到达，received.f32 为接收端校正后交给物理引擎的量。用 packet_seq 减一定
位发送拍，检查命令时序、持包、方向、幅值和控制权限。以目标位置探针另行核对摆动腿、
支撑腿和腰部变化。仿真力矩另受 PD、限幅与电机响应影响。未执行真机试验。
"""


def validate(audit, matrix, data, campaign=None):
    plan = matrix["protocol"]
    require(
        (
            audit is not None
            and audit["native_regenerated"]
            and audit["historical_matches"]
            == sum(c["group"] in ("regression", "nongap") for c in plan["cases"])
            * len(set(ev.ARMS) & set(ev.prior_stage.ARMS))
            * len(ev.SEEDS)
            or audit is None
            and campaign is not None
        ),
        "Missing full Pact audit",
    )
    if campaign is None:
        campaign = audit
    require(
        (
            not audit
            or all(
                audit[k] == campaign[k]
                for k in ("episodes", "matrix_sha256", "ticks", "summary_sha256")
            )
        )
        and campaign["episodes"] == len(data["episodes"]) == 800
        and data["complete"]
        and data["matrix_sha256"] == campaign["matrix_sha256"]
        and campaign["ticks"] == sum(r["ticks"] for r in data["episodes"])
        and plan["cases"] == ev.matrix()
        and plan["arms"] == list(ev.ARMS)
        and plan["seeds"] == list(ev.SEEDS)
        and plan["screen"] == ev.SCREEN
        and plan["timing_sha256"] == ev.pv.old.RAW_SHA
        and plan["strata_sha256"] == ev.PRIOR
        and data["actors"] == ev.ACTORS,
        "Missing verified Pact campaign",
    )
    index = {(x["actor"], x["case"]): x for x in data["episodes"]}
    require(
        set(index) == {(a, c["case"]) for a in ev.ACTORS for c in plan["cases"]},
        "Incomplete campaign",
    )
    choices = []
    for name, seed in TRIALS:
        case = next(c for c in plan["cases"] if c["case"] == name)
        timed = not name.endswith("_primary")
        stress = name.endswith("_stress")
        flags = case["flags"]
        require(
            seed == "s1"
            and case["group"] == ("stress" if name == TRIALS[2][0] else "regression")
            and case["timed"] == case["dynamic"] == timed
            and case["budget_ms"] == 8
            and flags[flags.index("--sensor-ms") + 1] == "8"
            and flags[flags.index("--actuator-ms") + 1] == ("12" if stress else "8")
            and flags[flags.index("--jitter-ms") + 1] == ("4" if stress else "0"),
            "Wrong trial",
        )
        actors = [arm + "_" + seed for arm in ARMS]
        for actor in actors:
            record = index[actor, name]
            require(
                all(record[k] == v for k, v in case.items())
                and all(
                    record[k] == actor + "/" + name + ext for k, ext in FILES.items()
                ),
                "Mismatched trial",
            )
        choices.append((case, seed, actors))
    return choices, index


def collect(*, preflight=False):
    """Snapshot on completion. Publishing additionally requires the independent replay audit."""
    root = ev.ROOT
    digest = sha(root / "summary.json")
    data = ev.read(root / "summary.json")
    campaign = dict(
        summary_sha256=digest,
        matrix_sha256=data["matrix_sha256"],
        episodes=len(data["episodes"]),
        ticks=sum(r["ticks"] for r in data["episodes"]),
    )
    audit = None if preflight else ev.read(root.parent / "audit.json")
    check(root / "matrix.json", campaign["matrix_sha256"])
    matrix = ev.read(root / "matrix.json")
    plan = matrix["protocol"]
    choices, index = validate(audit, matrix, data, campaign)
    files = {"README.md": README.encode()}

    def put(name, path, digest=None):
        require(
            not path.is_symlink()
            and name not in files
            and not Path(name).is_absolute()
            and ".." not in Path(name).parts
            and ":" not in name
            and "\\" not in name,
            "Bad archive name",
        )
        raw = path.read_bytes()
        if digest:
            require(sha256(raw).hexdigest() == digest, "Input changed " + name)
        files[name] = raw

    for name, digest in plan["sources"].items():
        if name.startswith(
            (
                "cpp_deploy/",
                "tools/pivot_rt/",
                "tools/relay_rt/",
                "tools/cadence_rt/",
                "tools/foresight_rt/",
                "tools/arc_rt/",
                "tools/span_rt/",
                "tools/span_future/",
                "tools/tide_rt/",
                "tools/tide_pose/",
                "tools/reach_rt/",
                "tools/landing_rt/",
                "tools/tempo_rt/",
                "tools/strata_rt/",
                "tools/pact_rt/",
                "tools/anchor_rt/",
                "tools/reach_priority/",
            )
        ) and name.endswith(
            (
                "/overlay.py",
                ".hpp",
                ".inc",
                ".cpp",
                ".h",
                "CMakeLists.txt",
                "runtime.cmake",
            )
        ):
            put(name, Path(name), digest)
    # CMake also resolves source paths for unbuilt targets at configure time.
    for unit in (
        "src/main_benchmark",
        "src/main_replay",
        "tests/stride_replay",
        "tests/test_realtime_controller",
        "tests/test_sdk2_offline",
        "tests/test_sensor_frontend",
        "tests/test_servo_stress",
    ):
        path = Path("cpp_deploy") / (unit + ".cpp")
        put(path.as_posix(), path)
    put("LICENSE", Path("LICENSE"))
    put(
        "meta.txt",
        ev.pv.old.OLD / "relay_s1/meta.txt",
        ev.pv.old.relay.prior.CONTROL_SHA,
    )
    trained = ev.read(ev.prior_stage.REVIEW / "adapt.json")
    risk = ev.read(ev.REVIEW / "risk.json")
    history = {
        k: plan["sources"][k]
        for k in (
            "review/g1-tempo/dose.json",
            "review/g1-landing/choice.json",
            "review/g1-strata/arrival.json",
        )
    }
    for name, digest in history.items():
        check(Path(name), digest)
    require(
        plan["sources"]["tools/strata_rt/adapt.hpp"] == trained["header_sha256"]
        and trained["summary_sha256"] == ev.prior_stage.PRIOR
        and plan["sources"]["tools/pact_rt/risk.hpp"] == risk["header_sha256"]
        and risk["summary_sha256"] == ev.PRIOR
        and trained["dose_sha256"] == history["review/g1-tempo/dose.json"],
        "Adaptive model provenance mismatch",
    )
    for mode, filename in (("relay", "policy.onnx"), ("lead", "fallback.onnx")):
        model = mode + "_s1"
        put(
            filename,
            Path("runs/g1_" + mode) / "models" / model / "perceptive.onnx",
            plan["models"][model],
        )
    trials = []
    timing = ev.pv.old.timings()
    for case, seed, actors in choices:
        name = case["case"]
        scene = matrix["scenes"][case["course"]]
        path = root / (case["course"] + ".mjb")
        edits = []
        if "scene.mjb" not in files:
            put("scene.mjb", path, scene["sha256"])
        else:
            import numpy as np

            primary = files["scene.mjb"]
            other = path.read_bytes()
            require(
                len(primary) == len(other)
                and sha256(other).hexdigest() == scene["sha256"],
                "Scene changed",
            )
            edits = [
                [int(i), other[i]]
                for i in np.flatnonzero(
                    np.frombuffer(primary, dtype=np.uint8)
                    != np.frombuffer(other, dtype=np.uint8)
                )
            ]
            require(
                patch_scene(primary, edits) == other, "Scene reconstruction mismatch"
            )
        profile = "dynamic" if case["dynamic"] else "nominal"
        if case["timed"]:
            schedule = ev.pv.old.schedule(timing, "timed", seed, case)
            files[name + ".ns"] = "".join(f"{x} {y}\n" for x, y in schedule).encode(
                "ascii"
            )
        refs = {}
        for actor in actors:
            r = index[actor, name]
            for k, h in ev.HASHES.items():
                check(root / r[k], r[h])
            drive = ev.read(root / r["drive_file"])
            require(
                drive_ok(drive, r["ticks"], profile),
                "Bad drive summary",
            )
            refs[actor] = dict(
                dynamic_clipped=drive["dynamic_clipped"],
                signals=signals(
                    root / r["csv"],
                    root / r["diag"],
                    actor[:-3],
                    Path("tools/strata_rt/adapt.hpp"),
                ),
                sha256={k: r[h] for k, h in ev.HASHES.items()},
                score={
                    k: r[k]
                    for k in (
                        "passed",
                        "fall",
                        "stop",
                        "ticks",
                        "end_x_m",
                        "max_lateral_m",
                    )
                },
            )
        trials.append(
            dict(
                case=name,
                seed=seed,
                actors=actors,
                reference=refs,
                scene_sha256=scene["sha256"],
                edits=edits,
                drive=profile,
                timed=case["timed"],
                outputs=FILES,
                gaps_m=scene["gaps_m"],
                duration_s=case["duration_s"],
                speed_cm_s=case["speed_cm_s"],
                flags=case["flags"],
            )
        )
    spec = dict(
        campaign=campaign,
        risk_sha256=risk["header_sha256"],
        trials=trials,
        selection="Fixed two historical regressions and one stress condition. No ranking by outcome.",
        strata_sha256=plan["strata_sha256"],
        adapt_sha256=trained["header_sha256"],
        history=history,
        timing_sha256=plan["timing_sha256"],
        native=plan["native"],
        mujoco=plan["mujoco"],
        onnxruntime=plan["ort"],
        files={k: sha256(v).hexdigest() for k, v in files.items()},
    )
    files["manifest.json"] = (
        json.dumps(spec, sort_keys=True, indent=2) + "\n"
    ).encode()
    files["run_sil.py"] = RUNNER.replace(
        "@@MANIFEST@@", sha256(files["manifest.json"]).hexdigest()
    ).encode()
    compile(files["run_sil.py"], "run_sil.py", "exec")
    check(root / "summary.json", campaign["summary_sha256"])
    check(root / "matrix.json", campaign["matrix_sha256"])
    return files


def archive(out):
    write_archive(collect(), out)


def write_archive(files, out):
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as temp:
        path = Path(temp) / "experiment.zip"
        with ZipFile(path, "x") as z:
            for name in sorted(files):
                z.writestr(
                    ZipInfo(name),
                    files[name],
                    compress_type=ZIP_DEFLATED,
                    compresslevel=3,
                )
        with ZipFile(path) as z:
            require(
                z.namelist() == sorted(files)
                and all(z.read(k) == files[k] for k in files),
                "ZIP verification failed",
            )
        digest = sha(path)
        if out.exists():
            check(out, digest)
        else:
            path.rename(out)
        out.with_name(out.name + ".sha256").write_bytes(
            f"{digest}  {out.name}\n".encode()
        )
    print(out, out.stat().st_size, digest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    archive(parser.parse_args().output)
