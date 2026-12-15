"""Three fixed Strata trials, seven controllers each, for independent SIL."""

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

from tools import archive_tempo as prior
from tools import eval_strata as ev
from tools.servo_stress import require
from tools.step_data import check, sha

OUTPUT = Path("runs/g1_strata/G1-Strata-SIL.zip")
TRIALS = (
    ("gap218_offset114_v81_primary", "s1"),
    ("gap239_offset117_v81_primary", "s1"),
    ("gap255_offset89_v79_stress", "s1"),
)
ARMS = ("landing", "adapt", "phase", "body", "receive", "coupled", "strata")
FILES = ev.sim.FILES
planner = prior.planner
patch_scene = prior.patch_scene
drive_ok = prior.drive_ok


def replay_authority(row, header):
    """Recompute the latched gain from the diagnostic query and frozen C++ table."""
    text = header.read_text(encoding="ascii")
    names = "fore_mm drift_mm tilt_rad hazard slow next_risk vx600 pair_p".split()
    query = [float(row[k]) for k in names]
    scale = [
        float(v) for v in text.split("unit[]={", 1)[1].split("};", 1)[0].split(",")
    ]
    h, prior = map(
        float,
        text.split("constexpr double h=", 1)[1].split(";", 1)[0].split(", prior="),
    )
    table = text.split("samples[][15]={", 1)[1].split("};", 1)[0]
    mass = disagreement = prior
    losses = [0.5 * prior, 0.5 * prior]
    for line in table.strip().splitlines():
        vector = [float(v) for v in line.strip(" {},").split(",")]
        distance = sum(
            ((x - y) / s) ** 2 for x, y, s in zip(query, vector[:8], scale, strict=True)
        )
        weight = vector[8] * math.exp(-distance / (16 * h * h))
        mass += weight
        for group, importance in ((vector[9:12], 0.75), (vector[12:15], 0.25)):
            disagreement += weight * importance * (max(group) - min(group))
            for j in range(2):
                losses[j] += weight * importance * group[j]
    uncertainty = disagreement / mass
    score = (
        4.5
        - 5.5 * losses[1] / mass
        - 7.0 * (losses[1] - losses[0]) / mass
        - 1.5 * uncertainty
    )
    return 1.0 / (1.0 + math.exp(-score)), uncertainty


def signals(plant, diag, arm, header=None):
    """Verify the alarm and recovery decision, scope, and active packet delivery."""
    if arm not in ("landing", "adapt", "phase", "body", "receive", "coupled", "strata"):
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
    study = arm != "landing"
    receiver = arm in ("receive", "coupled", "strata")
    search = 1 if arm == "phase" else 2 if arm in ("body", "coupled", "strata") else 0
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
            or not 0 <= variant <= 11
            or not 0 <= feasible <= tested <= 12
            or (not search and tested)
            or (search == 1 and (variant % 4 or tested > 3))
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
            adaptive = arm in ("adapt", "strata") and ordinal == 1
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
        sent = values(d, "send")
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

    sent = vectors("sent.f32")
    wire = vectors("wire.f32")
    applied = vectors("received.f32")
    with plant.open(encoding="ascii", newline="") as f:
        rows = list(csv.DictReader(f))
    with diag.open(encoding="ascii", newline="") as f:
        commands = list(csv.DictReader(f))
    zero = (0.0,) * 29
    corrected = installed = arrived = 0
    for i, (r, d, tx, rx, out) in enumerate(
        zip(rows, commands, sent, wire, applied, strict=True)
    ):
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
                    arm not in ("receive", "coupled", "strata")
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
        joint_samples=29 * len(sent),
        wire_ff_ms=arrived,
        rx_ff_ms=installed,
        corrected_ms=corrected,
    )


def instrument_wire(source):
    path = source / "cpp_deploy/src/main_cpp_sim.cpp"
    hook = "    const auto& applied = rx.cmd;"
    content = path.read_text(encoding="utf8")
    if content.count(hook) != 1 or "#include <fstream>" not in content:
        raise ValueError("Unexpected wire instrumentation point")
    log = (
        '    { static std::ofstream wire_log("wire.f32",std::ios::binary);\n'
        "      wire_log.write(reinterpret_cast<const char*>(rx.cmd.tau_ff.data()),29*sizeof(float));\n"
        '      if(!wire_log) throw std::runtime_error("wire log failed"); }\n'
    )
    path.write_text(content.replace(hook, log + hook), encoding="utf8")


def make_runner():
    runner = prior.RUNNER
    runner = (
        runner[: runner.index("def signals(")]
        + "\n\n".join(
            getsource(f)
            for f in (replay_authority, signals, verify_vectors, instrument_wire)
        )
        + "\n\n"
        + runner[runner.index("def verify_positions(") :]
    )
    for before, after in (
        ("G1 Tempo", "G1 Strata"),
        (
            'counts = signals(paths["csv"], paths["diag"],actor[:-3])',
            'counts = signals(paths["csv"], paths["diag"],actor[:-3],ROOT/"tools/strata_rt/adapt.hpp")',
        ),
        ("tools/tempo_rt", "tools/strata_rt"),
        ("g1_tempo_sim", "g1_strata_sim"),
        ("g1-tempo-", "g1-strata-"),
        (
            'runner=build/"landing/anchor/runner"',
            'runner=build/"tempo/landing/anchor/runner"',
        ),
        (
            "    instrument(source)\n",
            "    instrument(source)\n    instrument_wire(source)\n",
        ),
        (
            'vectors["rx_ff_ms"]!=counts["rx_ff_ms"]',
            'any(vectors[k]!=counts[k] for k in ("wire_ff_ms","rx_ff_ms","corrected_ms"))',
        ),
    ):
        require(
            before in runner
            and (before == "g1_tempo_sim" or runner.count(before) == 1),
            "Missing standalone hook " + before,
        )
        runner = runner.replace(before, after)
    return runner


RUNNER = make_runner()
README = """# G1 Strata 三场独立复现

完整解压至 Linux 或 WSL 的 Linux 文件系统，进入解压目录后执行

    python3 run_sil.py --output ~/strata-results

输出目录应为新路径。不提供 --output 时，结束后清理所有临时日志。所需环境为 x86-64 Linux、
Python 3.11+、CMake 3.20+、Ninja、支持 C++20 的 g++、MuJoCo 4.0.1 和 ONNX Runtime
1.32.0。依赖就绪后无需原仓库、网络、训练数据或显示设备。

## 固定配对

三场均使用 s1 策略和 8 ms 计划预算。前两场是已知问题的回归条件，第三场为预先选定的新路线
压力条件。本包只核验复现性，综合通过率和迁移表现需看全矩阵。

| 名称 | 传感 / 执行 / 抖动配置，ms | 驱动 | 推理耗时回放 |
|---|---|---|---|
| gap218_offset114_v81_primary | 8 / 8 / 0 | 标称 | 关 |
| gap239_offset117_v81_primary | 8 / 8 / 0 | 标称 | 关 |
| gap255_offset89_v79_stress | 8 / 12 / 4 | 动态 | 开 |

每场运行七组，原始观测场景按二进制 MJB 存储。后两场仅存相对于第一场的字节差异，
运行前校验还原后的 SHA-256。主策略、回退模型和一份推理时间表均包含在包内。

| 组别 | 首段逆解权重 | 搜索 | 收包修正 |
|---|---|---|---|
| landing | 1 | 无 | 关 |
| adapt | 自适应 | 无 | 关 |
| phase | 1 | 时相 | 关 |
| body | 1 | 时相与姿态 | 关 |
| receive | 1 | 无 | 开 |
| coupled | 1 | 时相与姿态 | 开 |
| strata | 自适应 | 时相与姿态 | 开 |

## 查看结果

results.json 首轮与探针轮均按场景名和控制组索引。相应目录例如
gap255_offset89_v79_stress/strata_s1，探针轮多一层 probe 目录。每轮 21 条轨迹，核对
物理 CSV、诊断 CSV、姿态二进制、伺服与驱动报告共 105 份文件的摘要。原有跌倒须一并重现。
重新构建的程序可能因目录和编译环境不同而改变二进制摘要，输出文件要求逐字节一致。

诊断日志 trace.diag.csv 中 mix 是自适应组首次动作中锁存的 Landing 逆解权重，
余量由 Tide 前馈提供。uncertain 是历史样本不确定度。复演时用预警拍日志和冻结表单独重算
两项，校验误差不超过 1e-6。variant 为选取的候选编号。
新搜索只在落脚触发时进行。收包端通过 packet 定位发送拍，fresh 为包序号是否变化，
arrival_ms 为有效包年龄，receiving 标识修正通道工作。修正实际改变前馈的时间见
corrected_ms，其中重用包发生修正的时间见 repeated_correction_ms。每条日志间隔为 2 ms。

探针仅修改临时源码副本，记录全部 29 轴前馈的发送、链路到达及实际交给物理引擎的值，
核对原始包与发送拍、授权关节、收包修正方向和幅值，并独立核对位置目标。执行力矩仍受
PD、饱和及电机响应影响。接收端元数据依赖本试验的软件链路。本包只验证软件在环。
"""


def validate(audit, matrix, data):
    plan = matrix["protocol"]
    require(
        audit["native_regenerated"]
        and audit["episodes"] == len(data["episodes"]) == 800
        and audit["historical_matches"]
        == sum(c["group"] in ("regression", "nongap") for c in plan["cases"])
        * len(set(ev.ARMS) & set(ev.prior_stage.ARMS))
        * len(ev.SEEDS)
        and data["complete"]
        and data["matrix_sha256"] == audit["matrix_sha256"]
        and audit["ticks"] == sum(r["ticks"] for r in data["episodes"])
        and plan["cases"] == ev.matrix()
        and plan["arms"] == list(ev.ARMS)
        and plan["seeds"] == list(ev.SEEDS)
        and plan["screen"] == ev.SCREEN
        and plan["timing_sha256"] == ev.pv.old.RAW_SHA
        and plan["tempo_sha256"] == ev.PRIOR
        and data["actors"] == ev.ACTORS,
        "Missing verified Strata campaign",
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
            and case["group"] == ("stress" if stress else "regression")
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


def collect():
    root = ev.ROOT
    audit = ev.read(root.parent / "audit.json")
    check(root / "summary.json", audit["summary_sha256"])
    check(root / "matrix.json", audit["matrix_sha256"])
    data = ev.read(root / "summary.json")
    matrix = ev.read(root / "matrix.json")
    plan = matrix["protocol"]
    choices, index = validate(audit, matrix, data)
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
    trained = ev.read(ev.REVIEW / "adapt.json")
    history = {
        k: plan["sources"][k]
        for k in ("review/g1-tempo/dose.json", "review/g1-landing/choice.json")
    }
    for name, digest in history.items():
        check(Path(name), digest)
    require(
        plan["sources"]["tools/strata_rt/adapt.hpp"] == trained["header_sha256"]
        and trained["summary_sha256"] == ev.PRIOR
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
        audit=audit,
        trials=trials,
        selection="Fixed two historical regressions and one stress condition. No ranking by outcome.",
        tempo_sha256=plan["tempo_sha256"],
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
