"""Package one audited G1 Reach case for seven-way, offline, packet-level reproduction."""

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
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

from tools import archive_arc as previous
from tools import eval_reach as ev
from tools.servo_stress import require
from tools.step_data import check, sha

OUTPUT = Path("runs/g1_reach/G1-Reach-SIL.zip")
ARMS = ("relay", "tide", "pose", "track", "early", "place", "reach")
FILES = ev.prior_stage.prior_stage.FILES
README = """# G1 Reach 单场复现

完整解压到 Linux 或 WSL 的 Linux 文件系统，进入解压目录后运行

    python3 run_sil.py

如需保留日志和 results.json，可指定尚未创建的输出目录

    python3 run_sil.py --output ~/reach-results

环境为 x86-64 Linux、Python 3.11+、CMake 3.20+、Ninja、支持 C++20 的 g++、
MuJoCo 4.0.1 和 ONNX Runtime 1.32.0。依赖就绪后无需原仓库、训练数据、GPU、显示器或网络。

## 配对与选取

本例首沟宽 {width_mm} mm，偏移 {offset_mm} mm，目标速度 {speed_cm_s} cm/s，策略种子 {seed}。
控制频率 500 Hz，传感器和执行器链路各延迟 8 ms，含 4 ms 电机时间常数、2 mrad 回差和被动摩擦。
采用标称驱动，未启用加速热过程、推理回放或链路抖动。

| 方案 | 触壁预警 | 控制 | 逆动力学前馈 |
|---|---|---|---|
| relay | 旁路记录 | 无叠加 | 无 |
| tide | 自适应 | 参考控制器 | Tide |
| pose | 自适应 | 非线性关节预测 | Tide |
| track | 自适应 | 加入执行器响应评估 | Tide |
| early | 自适应及提前预警 | 同 track | Tide |
| place | 自适应及提前预警 | 加入纵向落脚目标 | Tide |
| reach | 自适应及提前预警 | 加入支撑腿和腰部协调 | Tide |

七组均记录两种预警。原自适应预警与提前预警同拍触发时，原预警优先。
按种子和路线的预设顺序选择首个达到十七项覆盖的 8+8 ms 主试验。
除旁路外，六组各要有非零目标偏置和非零前馈指令送达。三组采用提前预警的控制器各要至少
接受一次提前触发的规划，Reach 还要有支撑腿和腰部的偏置送达。按诊断和实际包序号计算。
如无全覆盖则取覆盖最多的首组。此次达到 {coverage}/17 项。通过、跌倒和触壁时长均未参与选择。
该单场用于演示指令传输。完整表现与回归需查看全部 560 次仿真。

## 逐拍核验

先在临时目录构建原始程序并运行七组。逐组核对 5 份输出摘要和重算的通过判据。
然后只在临时源副本中添加记录点，分别位于叠加控制之前、指令入队之前和 MuJoCo 接收端计算电机力矩之前。
重新编译再跑七组，要求所有 35 份研究输出与首次运行及原实验均逐字节一致。程序同时核对
每拍发送的 29 个有符号 tau_ff 分量及其绝对峰值、脚侧、接收端包序号与原向量。
接收端另核对各轴前馈不超过本轴力矩限值的 6% 和 4 N·m 两者中的较小值。初始化或
停机时接收向量应为零。若保留输出，probe 下各方案的 sent.f32、received.f32 为小端，
每行 29 个单精度数，步长 2 ms。rx_ff_ms 是实际收到非零前馈指令的持续时间。
另记录叠加修正前的 baseline.f32、发送端 target_sent.f32 与接收端 target_received.f32，
逐轴检查目标位置修正的权限、峰值以及有效包内 29 个目标位置。实际关节目标变化按单精度
向量相减计数，接近舍入误差的请求可能没有引起目标变化。初始化和停机时不比较位置。
逆动力学前馈会与 PD 相加，之后还有饱和和电机滤波，因此这些向量不能代表最终关节力矩。

PASS 表示两轮仿真和收发核验一致。已复现的失败轨迹同样计入。构建目录和编译环境可能影响 ELF 摘要，
因此不要求重编译的二进制哈希相同。更换 CPU 或数值库可能改变轨迹。此包仅用于软件在环分析。
"""


def signals(plant, diag, arm):
    """Check controller permissions, output provenance and packet timing."""
    with plant.open(encoding="ascii", newline="") as f:
        state = list(csv.DictReader(f))
    with diag.open(encoding="ascii", newline="") as f:
        commands = list(csv.DictReader(f))
    if not state or len(state) != len(commands):
        raise ValueError("Mismatched command trace")
    legacy = arm == "relay"
    full = arm != "relay"
    lock = full
    if arm not in ("relay", "tide", "pose", "track", "early", "place", "reach"):
        raise ValueError("Unknown case")
    terms = dict(
        lift=0.006001,
        lead=0.006001,
        residual=0.003001,
        bias=0.055001 if full else 0.040001,
        ff=4.00001,
        stance=0.030001,
        waist=0.016001,
        request=0.055001 if full else 0.040001,
        rate=2.06301 if full else 1.71001,
        accel=127.1001 if full else 120.0001,
    )
    counts = {k + "_ms": 0 for k in terms}
    counts.update(
        pulses=0,
        triggers=0,
        rx_bias_ms=0,
        rx_ff_ms=0,
        rx_waist_ms=0,
        rx_stance_ms=0,
        advanced_plans=0,
        peak_ff_nm=0.0,
        plans=0,
        blocks=0,
        rejected=0,
    )
    last = 0
    last_early = -50
    for i, (r, d) in enumerate(zip(state, commands, strict=True)):
        if (
            int(d["tick"]) != i
            or int(r["policy_seq"]) != int(d["seq"])
            or float(d["actuator_ms"]) != 8.0
            or int(d["pulse"]) not in (-1, 0, 1)
            or int(d["stage"]) not in (0, 1, 2, 3)
            or int(d["leg"]) not in (-1, 0, 1)
            or not 52.0 <= float(d["window"]) <= 108.0
        ):
            raise ValueError("Wrong controller timing")
        for k, t in (("fixed", "fixed_eta"), ("adaptive", "eta")):
            hit = int(d[k])
            eta = float(d[t])
            if hit not in (-1, 0, 1) or not (eta == 0 if hit < 0 else 40 <= eta <= 120):
                raise ValueError("Bad onset timing")
        advance = arm in ("early", "place", "reach")
        optimized = arm in ("track", "early", "place", "reach")
        adaptive = int(d["adaptive"])
        early = int(d["long_hit"])
        early_eta = float(d["long_eta"])
        score = [float(d["early_l"]), float(d["early_r"])]
        chosen = float(d["chosen_eta"])
        if early not in (-1, 0, 1) or not (
            early_eta == 0.0 if early < 0 else 100 <= early_eta <= 160
        ):
            raise ValueError("Wrong early warning time")
        if not all(0 <= v <= 1 for v in score):
            raise ValueError("Invalid warning score")
        if early >= 0:
            if i - last_early < 50 or i == 0:
                raise ValueError("Early cooldown or confirmation violated")
            for row in commands[i - 1 : i + 1]:
                scores = [float(row["early_l"]), float(row["early_r"])]
                if (
                    scores[early] < 0.89 - 1.0e-7
                    or scores[early] - scores[1 - early] < 0.08 - 1.0e-7
                    or int(row["enabled"]) != 1
                    or int(row["near"]) != 1
                ):
                    raise ValueError("Early confirmation violated")
            last_early = i
        use = advance and adaptive < 0 and early >= 0
        source = early if use else adaptive
        expected = -1 if legacy else source
        if chosen != (early_eta if use else float(d["eta"])):
            raise ValueError("Wrong chosen ETA")
        if int(d["trigger"]) != expected:
            raise ValueError("Wrong trigger source")
        segments = int(d["segments"])
        signed = float(d["dz_mm"])
        old = float(d["old_dz_mm"])
        second = float(d["second"])
        if (
            segments not in range(9)
            or not 0 <= second <= 0.018001
            or not abs(signed) <= 90.0001
            or not abs(old) <= 45.0001
            or (source < 0 and signed)
            or (adaptive < 0 and old)
            or not math.isfinite(float(d["bound_mm"]))
            or (legacy and (segments or second))
        ):
            raise ValueError("Invalid vertical or sweep telemetry")
        choice = int(d["candidate"])
        candidate_values = [
            float(d[k])
            for k in ("model_mm", "seed_mm", "fore_mm", "place_mm", "path_delta")
        ]
        if (
            not all(map(math.isfinite, candidate_values))
            or not 0 <= float(d["place_mm"]) <= 18.0001
            or not 0 <= float(d["path_delta"]) <= 0.110001
            or not -1 <= choice <= (10 if arm in ("place", "reach") else 6)
            or (float(d["place_mm"]) and arm not in ("place", "reach"))
            or (
                (not optimized or expected < 0 or choice < 0)
                and (choice >= 0 or any(candidate_values))
            )
        ):
            raise ValueError("Invalid candidate telemetry")
        if not math.isfinite(float(d["support_z"])) or (
            arm != "reach"
            and any(float(d[k]) for k in ("stance", "waist", "support_z"))
        ):
            raise ValueError("Support on wrong arm")
        counts["pulses"] += int(int(d["pulse"]) >= 0)
        counts["triggers"] += int(expected >= 0)
        in_motion = int(d["stage"]) > 0
        if in_motion and (legacy or int(d["leg"]) < 0):
            raise ValueError("Unexpected swing")
        start = in_motion and float(d["elapsed"]) == 0
        skip = int(d["skip"])
        locked = int(d["locked"])
        epoch = int(d["epoch"])
        if (
            skip not in range(6)
            or locked not in (0, 1)
            or (not lock and locked)
            or (skip and expected < 0)
            or (skip == 5 and (not locked or in_motion or epoch < 1))
            or (start and (locked or expected != int(d["leg"]) or (full and epoch < 1)))
            or ((expected >= 0 and skip == 0) != start)
        ):
            raise ValueError("Inconsistent intervention or lock")
        if start and optimized and choice < 0:
            raise ValueError("Missing response choice")
        counts["advanced_plans"] += int(start and use)
        counts["plans"] += int(start)
        counts["blocks"] += int(skip == 5)
        counts["rejected"] += int(skip > 0)
        counts["peak_ff_nm"] = max(counts["peak_ff_nm"], float(d["ff"]))
        for name, cap in terms.items():
            value = float(d[name])
            if not 0 <= value <= cap:
                raise ValueError("Invalid correction")
            if value > 0:
                if int(d["near"]) != 1 or int(d["enabled"]) != 1:
                    raise ValueError("Unauthorized correction")
                if arm == "relay" or (
                    not legacy
                    and (not in_motion or name in ("lead", "lift", "residual"))
                ):
                    raise ValueError("Unexpected correction")
                counts[name + "_ms"] += 2
        if (
            not legacy
            and float(d["bias"])
            > max(float(d[k]) for k in ("request", "waist", "stance")) + 1.0e-7
        ):
            raise ValueError("Amplified request")
        packet = int(r["packet_seq"])
        if not last <= packet <= i + 1:
            raise ValueError("Invalid packet sequence")
        last = packet
        if int(r["applied_seq"]) and not int(r["stop"]):
            if (
                packet < 1
                or int(r["send_age_us"]) != (i + 1 - packet) * 2000
                or int(commands[packet - 1]["seq"]) != int(r["applied_seq"])
            ):
                raise ValueError("Mismatched packet")
            for k in ("bias", "ff", "stance", "waist"):
                counts["rx_" + k + "_ms"] += 2 * int(float(commands[packet - 1][k]) > 0)
    if not legacy and (counts["bias_ms"] or counts["ff_ms"]) and not counts["triggers"]:
        raise ValueError("Untriggered plan")
    return counts


def verify_vectors(folder, plant, diag, arm):
    """Inspect receiver values directly rather than inferring torque from a pose."""

    def vectors(name):
        return list(struct.iter_unpack("<29f", (folder / name).read_bytes()))

    sent = vectors("sent.f32")
    received = vectors("received.f32")
    with plant.open(encoding="ascii", newline="") as f:
        state = list(csv.DictReader(f))
    with diag.open(encoding="ascii", newline="") as f:
        commands = list(csv.DictReader(f))
    zero = (0.0,) * 29
    active = 0
    for r, d, tx, rx in zip(state, commands, sent, received, strict=True):
        if not all(math.isfinite(v) for v in tx + rx):
            raise ValueError("Non-finite feedforward")
        peak = max(map(abs, tx))
        if abs(peak - float(d["ff"])) > 1.0e-7 or peak > 4.00001:
            raise ValueError("Diagnostic feedforward mismatch")
        for axis, value in enumerate(tx):
            if value and (
                arm not in ("tide", "pose", "track", "early", "place", "reach")
                or axis // 6 != int(d["leg"])
                or axis % 6 not in (0, 3, 4)
            ):
                raise ValueError("Feedforward outside swing leg")
        packet = int(r["packet_seq"])
        live = int(r["applied_seq"]) and not int(r["stop"])
        if live and not 1 <= packet <= len(sent):
            raise ValueError("Unknown receiver packet")
        if rx != (sent[packet - 1] if live else zero):
            raise ValueError("Changed received feedforward")
        active += 2 * int(max(map(abs, rx)) > 0)
    return dict(ticks=len(sent), joint_samples=29 * len(sent), rx_ff_ms=active)


def verify_positions(folder, plant, diag, arm):
    """Inspect signed q_des before the correction, at enqueue, and at receipt."""

    def vectors(name):
        return list(struct.iter_unpack("<29f", (folder / name).read_bytes()))

    reference = vectors("baseline.f32")
    sent = vectors("target_sent.f32")
    received = vectors("target_received.f32")
    with plant.open(encoding="ascii", newline="") as f:
        state = list(csv.DictReader(f))
    with diag.open(encoding="ascii", newline="") as f:
        commands = list(csv.DictReader(f))
    arm_count = dict(swing=0, stance=0, waist=0)
    changes = []
    links = 0
    for d, r, a, b, c in zip(commands, state, reference, sent, received, strict=True):
        if not all(map(math.isfinite, a + b + c)):
            raise ValueError("Nonfinite target")
        leg = int(d["leg"])
        delta = [abs(x - y) for x, y in zip(a, b, strict=True)]
        peaks = dict(swing=0.0, stance=0.0, waist=0.0)
        for j, u in enumerate(delta):
            if not u:
                continue
            if arm == "relay" or leg < 0 or not int(d["stage"]):
                raise ValueError("Unplanned target change")
            if j // 6 == leg and j % 6 in (0, 3, 4):
                name = "swing"
            elif arm == "reach" and j // 6 == 1 - leg and j % 6 in (0, 3, 4):
                name = "stance"
            elif arm == "reach" and j in (13, 14):
                name = "waist"
            else:
                raise ValueError("Target outside planned axes")
            peaks[name] = max(peaks[name], u)
        if abs(max(delta) - float(d["bias"])) > 3.0e-7 or any(
            abs(peaks[k] - float(d[k])) > 3.0e-7 for k in ("stance", "waist")
        ):
            raise ValueError("Target peak disagrees with diagnostics")
        changes.append(peaks)
        if int(r["applied_seq"]) and not int(r["stop"]):
            j = int(r["packet_seq"]) - 1
            if not 0 <= j < len(changes) or sent[j] != c:
                raise ValueError("Changed received target")
            for k in arm_count:
                arm_count[k] += 2 * int(changes[j][k] > 0.0)
            links += 1
    return dict(
        target_links=links, target_joint_samples=29 * links, actual_rx_ms=arm_count
    )


def instrument_positions(source):
    """Insert q_des probes into the temporary replay copy after torque instrumentation."""

    def insert(location, changes):
        path = source / location
        code = path.read_text(encoding="utf8")
        for token, addition in changes:
            if code.count(token) != 1:
                raise ValueError("Unexpected target probe location")
            code = code.replace(token, addition + "\n" + token)
        path.write_text(code, encoding="utf8")

    def output(name, expr):
        return (
            '{ static std::ofstream pos_audit("'
            + name
            + '",std::ios::binary); '
            + "pos_audit.write(reinterpret_cast<const char*>(("
            + expr
            + ").data()),29*sizeof(float)); "
            + 'if(!pos_audit) throw std::runtime_error("target log failed"); }'
        )

    insert(
        "tools/pivot_rt/pivot.hpp",
        [
            ("        Effect e;", "        auto reach_reference=out.q_des;"),
            ("            e = reflex_.step(", "            reach_reference=out.q_des;"),
            (
                "        if (live_) stamps_[tick_].finished = ns();",
                output("baseline.f32", "fault_?out.q_des:reach_reference"),
            ),
        ],
    )
    insert(
        "cpp_deploy/src/main_cpp_sim.cpp",
        [
            (
                "    const auto& rx = transport.push(",
                output("target_sent.f32", "out.q_des"),
            )
        ],
    )
    hook = "  saturated_joints_ = 0;\n  peak_demand_ratio_ = 0;\n  for (int i = 0; i < kNumJoints; ++i) {"
    insert(
        "cpp_deploy/src/mujoco_backend.cpp",
        [(hook, output("target_received.f32", "cmd.q_des"))],
    )


instrument = previous.instrument


def make_runner():
    base = previous.RUNNER
    start = base.index("def signals(")
    stop = base.index("def instrument(", start)
    common = (
        base[:start]
        + "\n\n".join(
            getsource(f)
            for f in (signals, verify_vectors, verify_positions, instrument_positions)
        )
        + "\n\n"
        + base[stop:]
    )
    for name, target in (
        ("G1 Arc", "G1 Reach"),
        ("g1_arc_sim", "g1_reach_sim"),
        ("tools/arc_rt", "tools/reach_rt"),
        ("g1-arc-", "g1-reach-"),
        (
            "    instrument(source)\n",
            "    instrument(source)\n    instrument_positions(source)\n",
        ),
        (
            "        if probe and (vectors",
            '        if probe:\n            vectors.update(verify_positions(base,paths["csv"],paths["diag"],actor[:-3]))\n        if probe and (vectors',
        ),
        ("six-arm", "seven-arm"),
        ("six arms and all 30", "seven arms and all 35"),
    ):
        require(name in common, "Missing runner hook " + name)
        common = common.replace(name, target)
    return common


RUNNER = make_runner()


def validate(audit, matrix, data):
    plan = matrix["protocol"]
    require(
        audit["native_regenerated"]
        and audit["episodes"] == len(data["episodes"]) == 560
        and audit["historical_matches"] == 24
        and data["complete"]
        and data["matrix_sha256"] == audit["matrix_sha256"]
        and audit["ticks"] == sum(r["ticks"] for r in data["episodes"])
        and plan["cases"] == ev.matrix()
        and plan["arms"] == list(ev.ARMS)
        and plan["seeds"] == list(ev.SEEDS)
        and plan["screen"] == ev.SCREEN
        and plan["tide_sha256"] == ev.PRIOR
        and plan["pose_sha256"] == ev.POSE
        and data["actors"] == ev.ACTORS,
        "Missing verified Reach campaign",
    )
    index = {(x["actor"], x["case"]): x for x in data["episodes"]}
    require(
        set(index) == {(a, c["case"]) for a in ev.ACTORS for c in plan["cases"]},
        "Incomplete campaign",
    )
    cases = [c for c in plan["cases"] if c["group"] == "primary"]
    require(len(cases) == 5, "Expected five primary profiles")
    for c in cases:
        flags = c["flags"]
        require(
            c["profile"] == "combined"
            and c["budget_ms"] == 8
            and not c["timed"]
            and not c["dynamic"]
            and all(
                flags[flags.index(k) + 1] == v
                for k, v in (
                    ("--sensor-ms", "8"),
                    ("--actuator-ms", "8"),
                    ("--jitter-ms", "0"),
                )
            ),
            "Expected nominal 8+8 ms case",
        )
        for actor in ev.ACTORS:
            r = index[actor, c["case"]]
            require(
                all(r[k] == value for k, value in c.items())
                and all(
                    r[k] == actor + "/" + c["case"] + ext for k, ext in FILES.items()
                ),
                "Wrong paired condition",
            )
    return cases, index


def coverage(counters, seed):
    def values(arm):
        return counters[arm + "_" + seed]

    return {
        **{
            a + "_rx_bias": bool(values(a)["triggers"] and values(a)["rx_bias_ms"])
            for a in ARMS[1:]
        },
        **{
            a + "_rx_ff": bool(values(a)["rx_ff_ms"])
            for a in ("tide", "pose", "track", "early", "place", "reach")
        },
        **{
            a + "_advanced": bool(values(a)["advanced_plans"])
            for a in ("early", "place", "reach")
        },
        **{
            "reach_" + k: bool(values("reach")["rx_" + k + "_ms"])
            for k in ("stance", "waist")
        },
    }


def decide(root, cases, index):
    best = None
    highest = -1
    for seed in ev.SEEDS:
        actors = [a + "_" + seed for a in ARMS]
        for case in cases:
            counters = {}
            for actor in actors:
                r = index[actor, case["case"]]
                for field in ("csv", "diag"):
                    check(root / r[field], r[ev.HASHES[field]])
                counters[actor] = signals(root / r["csv"], root / r["diag"], actor[:-3])
            covered = coverage(counters, seed)
            count = sum(covered.values())
            if count > highest:
                best = case, actors, counters, seed, covered
                highest = count
            if count == len(covered):
                return best
    require(best is not None, "No primary profiles")
    return best


def collect():
    root = ev.ROOT
    audit = ev.read(root.parent / "audit.json")
    check(root / "summary.json", audit["summary_sha256"])
    check(root / "matrix.json", audit["matrix_sha256"])
    data = ev.read(root / "summary.json")
    matrix = ev.read(root / "matrix.json")
    plan = matrix["protocol"]
    cases, index = validate(audit, matrix, data)
    case, actors, counters, seed, covered = decide(root, cases, index)
    scene = matrix["scenes"][case["course"]]
    files = {
        "README.md": README.format(
            width_mm=case["width_mm"],
            offset_mm=case["offset_mm"],
            speed_cm_s=case["speed_cm_s"],
            seed=seed,
            coverage=sum(covered.values()),
        ).encode()
    }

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
            )
        ) and name.endswith((".hpp", ".cpp", ".h", "CMakeLists.txt", "runtime.cmake")):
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
    put("scene.mjb", root / (case["course"] + ".mjb"), scene["sha256"])
    put(
        "meta.txt",
        ev.pv.old.OLD / "relay_s1/meta.txt",
        ev.pv.old.relay.prior.CONTROL_SHA,
    )
    put(
        "policy.onnx",
        Path("runs/g1_relay/models") / ("relay_" + seed) / "perceptive.onnx",
        plan["models"]["relay_" + seed],
    )
    check(
        ev.prior_stage.prior_stage.prior_stage.REVIEW / "fit.json", plan["fit_sha256"]
    )
    fit = ev.read(ev.REVIEW / "early.json")
    for src, key in (
        ("tools/reach_rt/early.hpp", "header_sha256"),
        ("tools/reach_rt/early_weights.hpp", "weights_sha256"),
    ):
        require(plan["sources"][src] == fit[key], "Changed early predictor")
    refs = {}
    for actor in actors:
        r = index[actor, case["case"]]
        for k, h in ev.HASHES.items():
            check(root / r[k], r[h])
        drive = ev.read(root / r["drive_file"])
        require(
            drive["profile"] == "nominal"
            and drive["dynamic_clipped"] == 0
            and drive["joint_ticks"] == 29 * r["ticks"]
            and drive["invalid_inputs"] == 0
            and 0 <= drive["peak_output_ratio"] <= 1.000001,
            "Bad drive summary",
        )
        refs[actor] = dict(
            signals=counters[actor],
            sha256={k: r[h] for k, h in ev.HASHES.items()},
            score={
                k: r[k]
                for k in ("passed", "fall", "stop", "ticks", "end_x_m", "max_lateral_m")
            },
        )
    spec = dict(
        case=case["case"],
        actors=actors,
        drive="nominal",
        budget_ms=case["budget_ms"],
        selection="First maximum coverage primary profile in seed-major order. No score or termination selection.",
        coverage=covered,
        tide_sha256=plan["tide_sha256"],
        early_sha256=fit["weights_sha256"],
        pose_sha256=plan["pose_sha256"],
        seed=seed,
        audit=audit,
        reference=refs,
        gaps_m=scene["gaps_m"],
        fit_sha256=plan["fit_sha256"],
        duration_s=case["duration_s"],
        speed_cm_s=case["speed_cm_s"],
        flags=case["flags"],
        native=plan["native"],
        mujoco=plan["mujoco"],
        onnxruntime=plan["ort"],
        outputs=FILES,
        files={k: sha256(v).hexdigest() for k, v in files.items()},
    )
    files["manifest.json"] = (
        json.dumps(spec, sort_keys=True, indent=2) + "\n"
    ).encode()
    files["run_sil.py"] = RUNNER.replace(
        "@@MANIFEST@@", sha256(files["manifest.json"]).hexdigest()
    ).encode()
    compile(files["run_sil.py"], "run_sil.py", "exec")
    check(root / "summary.json", audit["summary_sha256"])
    check(root / "matrix.json", audit["matrix_sha256"])
    return files


def archive(out):
    files = collect()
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
