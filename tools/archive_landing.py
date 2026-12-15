"""Two fixed Landing regression trials, six controllers each, for independent SIL."""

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
from tools import eval_landing as ev
from tools.servo_stress import require
from tools.step_data import check, sha

OUTPUT = Path("runs/g1_landing/G1-Landing-SIL.zip")
TRIALS = (
    ("gap226_offset-123_v81_combined_both", "s2"),
    ("gap244_offset104_v80_combined_both", "s1"),
)
ARMS = ("short", "lite", "gate", "rescue", "balance", "landing")
FILES = ev.sim.FILES
planner = prior.planner


def signals(plant, diag, arm):
    """Verify the alarm and recovery decision, scope, and active packet delivery."""
    if arm not in ("short", "lite", "gate", "rescue", "balance", "landing"):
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
        peak_ff_nm=0.0,
        peak_bias_rad=0.0,
        peak_caution=0.0,
    )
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
        mode = "short" if arm == "short" else "confirm"
        trigger = planner(rows, i, mode, state, alert)
        retry = int(d["retry"])
        gate = int(d["gate"])
        if retry not in (0, 1) or (
            retry
            and (
                arm not in ("rescue", "balance", "landing")
                or gate != 2
                or not live
                or eta - 8 < 46
                or float(d["policy_age_ms"]) + 8 >= 50
            )
        ):
            raise ValueError("Invalid recovery")
        if retry:
            trigger = alert
        if int(d["trigger"]) != trigger or int(d["compact"]) != int(
            arm == "lite" and gate == 1
        ):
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
        if (alert < 0 and any((caution, risk, tilt, drift))) or (
            caution and arm not in ("balance", "landing")
        ):
            raise ValueError("Unauthorized forecast")
        motion = int(d["stage"]) > 0
        start = motion and float(d["elapsed"]) == 0
        compensated = int(d["compensated"])
        if compensated != int(arm == "landing" and live and motion):
            raise ValueError("Wrong inverse path")
        if start != (trigger >= 0 and int(d["skip"]) == 0) or (
            start and int(d["leg"]) != trigger
        ):
            raise ValueError("Wrong intervention")
        if start:
            flags = (bool(retry), bool(caution))
            if int(d["candidate"]) < 0:
                raise ValueError("Missing IK solution")
        if not motion:
            flags = None
        if motion and flags is None:
            raise ValueError("Action without start")
        active.append(flags or (False, False))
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


def toggle(base, delta):
    """An exact, reversible representation of two same-size ONNX weight files."""
    if len(base) != len(delta):
        raise ValueError("Model length mismatch")
    return (int.from_bytes(base, "little") ^ int.from_bytes(delta, "little")).to_bytes(
        len(base), "little"
    )


def drive_ok(d, ticks):
    """The dynamic model deliberately applies temperature and speed limits."""
    thermal, speed, total = (d[k + "_clipped"] for k in ("thermal", "speed", "dynamic"))
    return (
        d["profile"] == "dynamic"
        and d["joint_ticks"] == 29 * ticks
        and d["invalid_inputs"] == 0
        and 0 <= d["peak_output_ratio"] <= 1.000001
        and 0 <= max(thermal, speed) <= total <= min(thermal + speed, 29 * ticks)
        and min(thermal, speed) >= 0
    )


def make_runner():
    # Reuse the signed, per-axis Anchor probes. All six controllers operate on
    # the same allowed swing, stance and waist axes as Short.
    runner = prior.RUNNER
    runner = (
        runner[: runner.index("def planner(")]
        + "\n\n".join(
            getsource(f) for f in (patch_scene, toggle, drive_ok, planner, signals)
        )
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
        ("G1 Anchor nine-arm experiment", "G1 Landing two-case six-arm study"),
        ("import argparse", "import argparse\nimport sys"),
        ("g1_anchor_sim", "g1_landing_sim"),
        ("tools/anchor_rt", "tools/landing_rt"),
        ("g1-anchor-", "g1-landing-"),
        ('runner=build/"runner"', 'runner=build/"anchor/runner"'),
        (
            '"-DCMAKE_BUILD_TYPE=Release"',
            '"-DPY="+sys.executable, "-DCMAKE_BUILD_TYPE=Release"',
        ),
        (
            "    original = reproduce(spec,work,runner,False)",
            """    path=ROOT/"scene.mjb"
    for trial in spec["trials"]:
        scene=work/(trial["seed"]+".mjb")
        scene.write_bytes(patch_scene(path.read_bytes(),trial["edits"]))
        check(scene,trial["scene_sha256"])
        trial["scene"]=scene
        model_dir=work/"models"/trial["seed"]
        model_dir.mkdir(parents=True)
        for filename,digest in trial["models"].items():
            base=(ROOT/"s2"/filename).read_bytes()
            if trial["seed"]=="s1":
                base=toggle(base,(ROOT/"s1"/(filename+".xor")).read_bytes())
            restored=model_dir/filename
            restored.write_bytes(base)
            check(restored,digest)
        trial["folder"]=model_dir
    original = reproduce(spec,work,runner,False)""",
        ),
        (
            '    for actor in spec["actors"]:',
            """    for trial in spec["trials"]:
        results.update(simulate(trial,work,build,probe))
    return results


def simulate(spec,work,build,probe):
    results={}
    failed=[]
    for actor in spec["actors"]:""",
        ),
        (
            'ROOT/"scene.mjb", ROOT/"policy.onnx"',
            'spec["scene"], spec["folder"]/"policy.onnx"',
        ),
        ('ROOT/"policy.ns"', 'ROOT/spec["seed"]/"policy.ns"'),
        ('ROOT/"fallback.onnx"', 'spec["folder"]/"fallback.onnx"'),
        (
            'drive["dynamic_clipped"] or drive["invalid_inputs"]',
            'not drive_ok(drive,outcome["ticks"])',
        ),
        ("nine arms and all 45", "two cases, six arms each, all 60"),
    ):
        require(
            before in runner
            and (before == "g1_anchor_sim" or runner.count(before) == 1),
            "Missing standalone hook " + before,
        )
        runner = runner.replace(before, after)
    return runner


RUNNER = make_runner()

README = """# G1 Landing 两场回归复现

完整解压到 Linux 或 WSL 的 Linux 文件系统，进入解压目录，运行

    python3 run_sil.py --output ~/landing-results

输出目录须为新路径。若省略参数，临时文件随程序退出而清理。环境为 x86-64 Linux、
Python 3.11+、CMake 3.20+、Ninja、支持 C++20 的 g++、MuJoCo 4.0.1 和 ONNX Runtime
1.32.0。依赖就绪后无需原仓库、网络、训练数据或显示器。

## 固定复现条件

两场均来自上轮已定位问题的配置，按场景和种子预选。不是独立留出或总体通过率样本。
第一场 gap226_offset-123_v81_combined_both 用 s2，第二场 gap244_offset104_v80_combined_both 用 s1。
两场均使用动态驱动和冻结的推理耗时序列、主策略及回退模型。每场持续至 7 秒或提前终止。
场景文件大小相同，第二场只存相对于第一场的字节差异。两种子同名 ONNX 模型也按位异或存储差异。\n程序还原两个 MJB 和四个 ONNX 模型后逐一核对 SHA-256。
试验输出保留原始传感、执行、驱动、调度和随机参数。

| 组别 | 触发与控制 |
|---|---|
| short | 短窗预警直接评估 |
| lite | 长窗准备、短窗确认，缩小搜索集 |
| gate | 两阶段确认，使用完整候选集 |
| rescue | 对缺少预备候选的预警进行受限重试 |
| balance | 在 rescue 基础上加入落脚后风险代价 |
| landing | 在 balance 基础上再启用新的执行器补偿 |

## 核对结果

首次编译按主试验原样运行。第二次仅在临时源码内增加探针，逐拍比对发送和接收两端
的 29 维前馈与目标关节位置，核验允许修正的轴和限幅。动态模型允许按温度及速度限幅并核验其原始记录。实际使用前馈还要合并 PD、
饱和和电机滤波。探针采集的前馈不等于最终关节力矩。每轮 12 条轨迹的物理 CSV、
诊断 CSV、姿态序列、伺服报告、驱动报告共 60 份，均须和封存主试验逐字节一致。

具体结果见 results.json。原始轨迹按组别及种子放在相应目录（如 landing_s2），探针日志在
probe 下对应目录。按 trace.diag.csv 的 tick 乘以 2 得到毫秒数。retry 表示补救入口，
skip=0 且 stage 非零、elapsed=0 才表示实际启动。caution 为施加到规划代价的系数。
hazard、drift_mm、tilt_rad 为预估接触时刻后 600 ms 的预测。compensated 标记新补偿路径
在运行，无法单凭此标记断言改变了实际力矩或改善了动作。trace.csv 中有效 packet_seq
减一定位发送拍。PASS 表示复现成功，原始失败轨迹也应重现。可执行文件受构建目录等因素
影响，只报告二进制摘要，严格判据为物理与诊断等输出。此包仅供软件在环验证。
"""


def validate(audit, matrix, data):
    plan = matrix["protocol"]
    require(
        audit["native_regenerated"]
        and audit["episodes"] == len(data["episodes"]) == 600
        and audit["historical_matches"] == 40
        and data["complete"]
        and data["matrix_sha256"] == audit["matrix_sha256"]
        and audit["ticks"] == sum(r["ticks"] for r in data["episodes"])
        and plan["cases"] == ev.matrix()
        and plan["arms"] == list(ev.ARMS)
        and plan["seeds"] == list(ev.SEEDS)
        and plan["screen"] == ev.SCREEN
        and plan["timing_sha256"] == ev.pv.old.RAW_SHA
        and plan["anchor_sha256"] == ev.PRIOR
        and plan["trace_sha256"] == ev.TRACE
        and plan["replication_sha256"] == ev.REPLICATION
        and data["actors"] == ev.ACTORS,
        "Missing verified Landing campaign",
    )
    index = {(x["actor"], x["case"]): x for x in data["episodes"]}
    require(
        set(index) == {(a, c["case"]) for a in ev.ACTORS for c in plan["cases"]},
        "Incomplete campaign",
    )
    choices = []
    for name, seed in TRIALS:
        case = next(c for c in plan["cases"] if c["case"] == name)
        require(
            case["group"] == "regression"
            and case["timed"]
            and case["dynamic"]
            and case["budget_ms"] == 8,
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
        ("landing.hpp", "header_sha256"),
        ("landing_weights.hpp", "weights_sha256"),
    ):
        require(
            plan["sources"]["tools/landing_rt/" + name] == trained[key],
            "Changed forecast",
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
        models = {}
        for mode, filename in (("relay", "policy.onnx"), ("lead", "fallback.onnx")):
            model = mode + "_" + seed
            put(
                seed + "/" + filename,
                Path("runs/g1_" + mode) / "models" / model / "perceptive.onnx",
                plan["models"][model],
            )
            models[filename] = plan["models"][model]
            if seed == "s1":
                raw = files.pop(seed + "/" + filename)
                files[seed + "/" + filename + ".xor"] = toggle(
                    files["s2/" + filename], raw
                )
        schedule = ev.pv.old.schedule(timing, "timed", seed, case)
        files[seed + "/policy.ns"] = "".join(f"{x} {y}\n" for x, y in schedule).encode(
            "ascii"
        )
        refs = {}
        for actor in actors:
            r = index[actor, name]
            for k, h in ev.HASHES.items():
                check(root / r[k], r[h])
            drive = ev.read(root / r["drive_file"])
            require(
                drive_ok(drive, r["ticks"]),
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
                models=models,
                scene_sha256=scene["sha256"],
                edits=edits,
                drive="dynamic",
                timed=True,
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
        selection="Fixed regression case/seed pairs. No ranking by outcome.",
        anchor_sha256=plan["anchor_sha256"],
        trace_sha256=plan["trace_sha256"],
        replication_sha256=plan["replication_sha256"],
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
