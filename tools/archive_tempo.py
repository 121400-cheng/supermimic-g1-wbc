"""Three fixed Tempo trials, seven controllers each, for independent SIL."""

from __future__ import annotations

import argparse
import csv
from hashlib import sha256
from inspect import getsource
import json
import math
from pathlib import Path
import tempfile
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from tools import archive_anchor as prior
from tools import eval_tempo as ev
from tools.servo_stress import require
from tools.step_data import check, sha

OUTPUT = Path("runs/g1_tempo/G1-Tempo-SIL.zip")
TRIALS = (
    ("gap239_offset117_v81_primary", "s1"),
    ("gap269_offset-102_v80_both", "s1"),
    ("gap257_offset-121_v79_stress", "s1"),
)
ARMS = ("balance", "landing", "guard", "smooth", "blend", "pace", "tempo")
FILES = ev.sim.FILES
planner = prior.planner


def signals(plant, diag, arm):
    """Verify the alarm and recovery decision, scope, and active packet delivery."""
    if arm not in ("balance", "landing", "guard", "smooth", "blend", "pace", "tempo"):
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
        retry_plans=0,
        penalized_plans=0,
        rx_retry_ms=0,
        rx_penalized_ms=0,
        rx_bias_ms=0,
        rx_ff_ms=0,
        rx_compensated_ms=0,
        held_plans=0,
        constrained_plans=0,
        progress_plans=0,
        rx_held_ms=0,
        rx_constrained_ms=0,
        rx_progress_ms=0,
        peak_progress=0.0,
        peak_ff_nm=0.0,
        peak_bias_rad=0.0,
        peak_caution=0.0,
    )
    study = arm not in ("balance", "landing")
    state = {}
    active = []
    flags = None
    packet = 0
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
        # Far-horizon slowdown is internal. Its missing value bounds the
        # permitted cost from above using only the telemetry that was logged.
        bound = min(1.0, max(0.0, (slow - 0.25) / 0.5)) * max(
            1.0 - pair, far, min(1.0, max(0.0, (0.70 - vx) / 0.25))
        )
        if progress > bound + 1.0e-6 or (progress and arm not in ("pace", "tempo")):
            raise ValueError("Unauthorized progress cost")
        result["peak_progress"] = max(progress, result["peak_progress"])
        if start != (trigger >= 0 and int(d["skip"]) == 0) or (
            start and int(d["leg"]) != trigger
        ):
            raise ValueError("Wrong intervention")
        if start:
            held = bool(
                study
                and arm != "smooth"
                and result["plans"] == 0
                and float(d["fore_mm"]) < 0
                and (abs(drift) >= 60.0 or tilt >= 0.24 or risk >= 0.20)
            )
            constrained = arm in ("smooth", "blend", "tempo") and not held
            flags = (bool(retry), bool(caution), held, constrained, bool(progress))
            result["held_plans"] += int(held)
            result["constrained_plans"] += int(constrained)
            result["progress_plans"] += int(progress > 0.0)
            if int(d["candidate"]) < 0:
                raise ValueError("Missing IK solution")
        if not motion:
            flags = None
        if motion and flags is None:
            raise ValueError("Action without start")
        entry = flags or (False,) * 5
        active.append(entry)
        ordinal = result["plans"] + int(start) if study and motion else 0
        if (int(d["ordinal"]), int(d["held"]), int(d["constrained"])) != (
            ordinal,
            int(entry[2]),
            int(entry[3]),
        ):
            raise ValueError("Changed plan latch")
        compensated = (arm == "landing" or (study and not entry[2])) and live and motion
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
        result["retry_plans"] += int(start and retry)
        result["penalized_plans"] += int(start and caution > 0)
        for k, v in (
            ("peak_bias_rad", bias),
            ("peak_ff_nm", ff),
            ("peak_caution", caution),
        ):
            result[k] = max(result[k], v)
        q = int(r["packet_seq"])
        if not packet <= q <= i + 1:
            raise ValueError("Wrong packet order")
        packet = q
        if int(r["applied_seq"]) and not int(r["stop"]):
            if (
                q < 1
                or int(r["send_age_us"]) != (i + 1 - q) * 2000
                or int(rows[q - 1]["seq"]) != int(r["applied_seq"])
            ):
                raise ValueError("Wrong packet timing")
            tx = rows[q - 1]
            rx_ff = float(tx["ff"]) > 0
            rx_bias = float(tx["bias"]) > 0
            result["rx_bias_ms"] += 2 * int(rx_bias)
            result["rx_ff_ms"] += 2 * int(rx_ff)
            if rx_ff or rx_bias:
                result["rx_retry_ms"] += 2 * int(active[q - 1][0])
                result["rx_penalized_ms"] += 2 * int(active[q - 1][1])
                for j, channel in enumerate(("held", "constrained", "progress"), 2):
                    result["rx_" + channel + "_ms"] += 2 * int(active[q - 1][j])
            result["rx_compensated_ms"] += 2 * int(rx_ff and int(tx["compensated"]))
    return result


def patch_scene(scene, edits):
    """Rebuild a second MuJoCo binary with sparse byte replacements."""
    raw = bytearray(scene)
    prev = -1
    for i, value in edits:
        if (
            type(i) is not int
            or type(value) is not int
            or not prev < i < len(raw)
            or not 0 <= value < 256
        ):
            raise ValueError("Invalid scene edit")
        raw[i] = value
        prev = i
    return bytes(raw)


def drive_ok(d, ticks, profile):
    """The dynamic model deliberately applies temperature and speed limits."""
    thermal, speed, total = (d[k + "_clipped"] for k in ("thermal", "speed", "dynamic"))
    return (
        d["profile"] == profile
        and profile in ("dynamic", "nominal")
        and (profile == "dynamic" or total == 0)
        and d["joint_ticks"] == 29 * ticks
        and d["invalid_inputs"] == 0
        and 0 <= d["peak_output_ratio"] <= 1.000001
        and 0 <= max(thermal, speed) <= total <= min(thermal + speed, 29 * ticks)
        and min(thermal, speed) >= 0
    )


def make_runner():
    # Reuse the signed, per-axis Anchor probes. All seven controllers operate on
    # the same allowed swing, stance and waist axes as Short.
    runner = prior.RUNNER
    runner = (
        runner[: runner.index("def planner(")]
        + "\n\n".join(getsource(f) for f in (patch_scene, drive_ok, planner, signals))
        + "\n\n"
        + runner[runner.index("def verify_vectors(") :]
    )
    start = runner.index(
        "                arm\n                not in (",
        runner.index("def verify_vectors"),
    )
    stop = runner.index("                or axis // 6", start)
    runner = (
        runner[:start]
        + "                arm not in "
        + repr(ARMS)
        + "\n"
        + runner[stop:]
    )
    for before, after in (
        ("G1 Anchor nine-arm experiment", "G1 Tempo three-case seven-arm study"),
        ("import argparse", "import argparse\nimport sys"),
        ("g1_anchor_sim", "g1_tempo_sim"),
        ("tools/anchor_rt", "tools/tempo_rt"),
        ("g1-anchor-", "g1-tempo-"),
        ('runner=build/"runner"', 'runner=build/"landing/anchor/runner"'),
        (
            '"-DCMAKE_BUILD_TYPE=Release"',
            '"-DPY="+sys.executable, "-DCMAKE_BUILD_TYPE=Release"',
        ),
        (
            "    original = reproduce(spec,work,runner,False)",
            """    path=ROOT/"scene.mjb"
    for trial in spec["trials"]:
        scene=work/(trial["case"]+".mjb")
        scene.write_bytes(patch_scene(path.read_bytes(),trial["edits"]))
        check(scene,trial["scene_sha256"])
        trial["scene"]=scene
    original = reproduce(spec,work,runner,False)""",
        ),
        (
            '    for actor in spec["actors"]:',
            """    for trial in spec["trials"]:
        directory=work/trial["case"]
        directory.mkdir()
        results[trial["case"]]=simulate(trial,directory,build,probe)
    return results


def simulate(spec,work,build,probe):
    results={}
    failed=[]
    for actor in spec["actors"]:""",
        ),
        (
            'ROOT/"scene.mjb", ROOT/"policy.onnx"',
            'spec["scene"], ROOT/"policy.onnx"',
        ),
        ('ROOT/"policy.ns"', 'ROOT/(spec["case"]+".ns")'),
        (
            'drive["dynamic_clipped"] or drive["invalid_inputs"]',
            'not drive_ok(drive,outcome["ticks"],spec["drive"])',
        ),
        ("nine arms and all 45", "three cases, seven arms each, all 105"),
    ):
        require(
            before in runner
            and (before == "g1_anchor_sim" or runner.count(before) == 1),
            "Missing standalone hook " + before,
        )
        runner = runner.replace(before, after)
    return runner


RUNNER = make_runner()

README = """# G1 Tempo 三场独立复现

完整解压至 Linux 或 WSL 的 Linux 文件系统，进入解压目录后执行

    python3 run_sil.py --output ~/tempo-results

输出目录应为新路径。不提供 --output 时，结束后清理所有临时日志。所需环境为 x86-64 Linux、
Python 3.11+、CMake 3.20+、Ninja、支持 C++20 的 g++、MuJoCo 4.0.1 和 ONNX Runtime
1.32.0。依赖就绪后无需原仓库、网络、训练数据或显示设备。

## 固定配对

三场均使用 s1 策略和 8 ms 计划预算。前两场是已知问题的回归条件，第三场为预先选定的新路线
压力条件。本包只核验复现性，综合通过率和迁移表现需看全矩阵。

| 名称 | 传感 / 执行 / 抖动配置，ms | 驱动 | 推理耗时回放 |
|---|---|---|---|
| gap239_offset117_v81_primary | 8 / 8 / 0 | 标称 | 关 |
| gap269_offset-102_v80_both | 8 / 8 / 0 | 动态 | 开 |
| gap257_offset-121_v79_stress | 8 / 12 / 4 | 动态 | 开 |

每场运行七组，原始观测场景按二进制 MJB 存储。后两场仅存相对于第一场的字节差异，
运行前校验还原后的 SHA-256。主策略、回退模型和两份推理时间表均包含在包内。

| 组别 | 首次保护 | 平滑约束 | 推进代价 | 补偿 |
|---|---|---|---|---|
| balance | 无 | 无 | 无 | Tide 前馈 |
| landing | 无 | 无 | 无 | Landing 逆模型 |
| guard | 有 | 无 | 无 | 保护触发时用 Tide，其余用 Landing |
| smooth | 无 | 有 | 无 | 受约束逆模型 |
| blend | 有 | 有 | 无 | 保护触发时用 Tide，其余受约束 |
| pace | 有 | 无 | 有 | 同 guard |
| tempo | 有 | 有 | 有 | 同 blend |

首次保护只在首个启动方案后移且漂移、倾角或风险越界时启用。每个动作的选择保持至结束。
推进代价使用两个未来时间窗的信息，不要求前送方案必然获胜。

## 查看结果

results.json 首轮与探针轮均按场景名和控制组索引。相应目录例如
gap269_offset-102_v80_both/tempo_s1，探针轮多一层 probe 目录。每轮 21 条轨迹，核对
物理 CSV、诊断 CSV、姿态二进制、伺服与驱动报告共 105 份文件的摘要。原有跌倒须一并重现。
重新构建的程序可能因目录和编译环境不同而改变二进制摘要，输出文件要求逐字节一致。

诊断日志 trace.diag.csv 中 ordinal 为当次动作序号，held 代表本动作绕开新逆模型，
constrained 表示启用受约束逆模型，progress 为对后移追加的代价系数。预警拍以 vx600、
slow 和 pair_p 记录预计接触后 600 ms 的末段速度、平均降速概率和双脚承载更新概率，
dx900 和 next_risk 记录 +900 ms 的前移和累计失稳概率。未来状态估计不是实测值。
日志未单列远期降速概率，故独立检查只重算可由日志确定的代价上界。
补偿开关或代价系数本身并不能证明改变了轨迹。

程序只对临时源码副本增加探针。每个有效接收包以 trace.csv 中 packet_seq 减一定位发送拍，
对比全部 29 轴目标位置与前馈，检查修正幅度、授权轴和每个动作的保护选项。实际力矩还要经过
PD 叠加、限幅和电机滤波。本包仅用于软件在环，不能替代实机测试。
"""


def validate(audit, matrix, data):
    plan = matrix["protocol"]
    require(
        audit["native_regenerated"]
        and audit["episodes"] == len(data["episodes"]) == 630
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
        and plan["landing_sha256"] == ev.PRIOR
        and data["actors"] == ev.ACTORS,
        "Missing verified Tempo campaign",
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
    trained = ev.read(ev.REVIEW / "pred.json")
    for name, key in (
        ("forecast.hpp", "header_sha256"),
        ("forecast_weights.hpp", "weights_sha256"),
    ):
        require(
            plan["sources"]["tools/tempo_rt/" + name] == trained[key],
            "Changed forecast",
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
                signals=signals(root / r["csv"], root / r["diag"], actor[:-3]),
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
        landing_sha256=plan["landing_sha256"],
        weights_sha256=trained["weights_sha256"],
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
