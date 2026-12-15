"""Package one verified G1 Foresight timing contrast, with an offline five-arm runner."""

from __future__ import annotations

import argparse
import csv
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
import tempfile
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

from tools import eval_foresight as ev
from tools.servo_stress import require
from tools.step_data import check, sha

OUTPUT = Path("runs/g1_foresight/G1-Foresight-SIL.zip")
ARMS = ("relay", "predict", "compensate", "combined", "foresight")
README = """# G1 Foresight 预测触壁与时延补偿单场对照

本包只运行 MuJoCo 软件在环仿真。无需原仓库、训练数据、PyTorch、GPU 或显示器。
使用 x86-64 Linux 或 WSL、Python 3.11+、支持 C++20 的 g++、CMake 3.20+、Ninja、
MuJoCo 4.0.1、ONNX Runtime 1.32.0。先安装上述依赖，完整解压至 Linux 文件系统，进入解压目录运行

    python3 run_sil.py

默认在临时目录编译并执行。如需保留日志和 results.json，可传入尚未创建的目录

    python3 run_sil.py --output ~/foresight-results

## 选取规则

在新主试验中按策略种子和预设路线顺序，选择第一个对应修正均实际发出且接收了
非零合成偏置的工况。选例不查看通过、跌倒或触壁时长，不代表总体成功率。

本例首沟宽 {width_mm} mm，偏移 {offset_mm} mm，目标速度 {speed_cm_s} cm/s，种子 {seed}。
沿用相同 Relay 步行策略，传感与指令各延迟 8 ms。控制器使用 8 ms 的传输预算。
基础链路还含 4 ms 电机时间常数、2 mrad 回差和被动摩擦。本例使用标称执行器，
无动态热降额、链路抖动和异步推理。物理步长为 2 ms，时长上限 7 秒。

| 方案 | 预测抬脚 | 时延补偿 | 事件残差 |
|---|---|---|---|
| relay | 关闭 | 关闭 | 关闭 |
| predict | 开启 | 关闭 | 关闭 |
| compensate | 关闭 | 开启 | 关闭 |
| combined | 开启 | 开启 | 关闭 |
| foresight | 开启 | 开启 | 开启 |

预测器每组均在后台计算。signals 中 pulses 统计全部预报，lift_ms、lead_ms、residual_ms
分别按投影前的请求幅值统计，不能视为独立执行时间。rx_bias_ms 只统计接收端有非零
合成目标偏置的时长。主策略序号和 500 Hz 指令包序号分别校验。

## 验证

程序先逐项核对清单和输入哈希，重新编译并运行五组原生仿真。逐组校验物理 CSV、
控制诊断 CSV、位姿 BIN、伺服 JSON、执行器 JSON 的 SHA-256，重算通过判据和修正计数。
编译产物的摘要仅辅助核查环境。任一试验输出或指标不同都会使程序返回非零。

PASS 表示五次运行及 25 个输出文件均与研究记录一致，包含其中可能出现的失败轨迹。
不同 CPU 或数值库可能导致轨迹字节差异。本包不包含硬件接口测试和真机数据。
"""


def signals(plant, diag):
    """Jointly reconstruct requested and received target corrections."""
    with plant.open(encoding="ascii", newline="") as f:
        state = list(csv.DictReader(f))
    with diag.open(encoding="ascii", newline="") as f:
        commands = list(csv.DictReader(f))
    if not state or len(state) != len(commands):
        raise ValueError("Mismatched command trace")
    terms = {"lift": 0.006001, "lead": 0.006001, "residual": 0.003001, "bias": 0.009001}
    counts = {name + "_ms": 0 for name in terms}
    counts.update(pulses=0, rx_bias_ms=0)
    last = 0
    for i, (r, d) in enumerate(zip(state, commands, strict=True)):
        if (
            int(d["tick"]) != i
            or int(r["policy_seq"]) != int(d["seq"])
            or float(d["actuator_ms"]) != 8.0
            or int(d["pulse"]) not in (-1, 0, 1)
        ):
            raise ValueError("Wrong controller timing")
        counts["pulses"] += int(int(d["pulse"]) >= 0)
        for name, cap in terms.items():
            v = float(d[name])
            if not 0 <= v <= cap:
                raise ValueError("Invalid correction")
            if v > 1e-8:
                if int(d["near"]) != 1 or int(d["enabled"]) != 1:
                    raise ValueError("Unauthorized correction")
                counts[name + "_ms"] += 2
        packet = int(r["packet_seq"])
        if not last <= packet <= i + 1:
            raise ValueError("Invalid packet ID")
        last = packet
        if int(r["applied_seq"]) and not int(r["stop"]):
            if (
                packet < 1
                or int(r["send_age_us"]) != (i + 1 - packet) * 2000
                or int(commands[packet - 1]["seq"]) != int(r["applied_seq"])
            ):
                raise ValueError("Mismatched packet")
            if float(commands[packet - 1]["bias"]) > 1e-8:
                counts["rx_bias_ms"] += 2
    return counts


def active(arm, values):
    expected = {
        "relay": (False, False, False),
        "predict": (True, False, False),
        "compensate": (False, True, False),
        "combined": (True, True, False),
        "foresight": (True, True, True),
    }[arm]
    found = tuple(values[k + "_ms"] > 0 for k in ("lift", "lead", "residual"))
    return (
        found == expected
        and (values["rx_bias_ms"] > 0) == any(expected)
        and (values["bias_ms"] > 0) == any(expected)
        and (not expected[0] or values["pulses"] > 0)
    )


RUNNER = '''"""Run the archived G1 Foresight five-arm experiment, entirely offline."""
import argparse
import csv
from hashlib import file_digest
import importlib
import json
import math
from pathlib import Path
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parent


def sha(path):
    with path.open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


def check(path, digest):
    if path.is_symlink() or not path.is_file() or sha(path) != digest:
        raise ValueError("Missing or modified file " + str(path))


def score(path, spec):
    with path.open(encoding="ascii", newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError("Empty output")
    for i, row in enumerate(rows, 1):
        if not all(math.isfinite(float(v)) for v in row.values()) or abs(float(row["t"])-i/500) > 1e-8:
            raise ValueError("Invalid simulation time or sample")
    drift = max(abs(float(r["y"])) for r in rows)
    speed = sum(float(r["vx_heading"]) for r in rows[500:])/(len(rows)-500) if len(rows) > 500 else None
    clear = all(float(r["trailing_ankle_x"]) > spec["gaps_m"][-1][-1] for r in rows[-500:])
    fell = any(int(r["survived"]) == 0 for r in rows)
    stopped = any(int(r["stop"]) for r in rows)
    wall_ms = 2*sum(bool(int(r["left_wall"]) or int(r["right_wall"])) for r in rows)
    end = float(rows[-1]["x"])
    v = spec["speed_cm_s"]/100
    duration = spec["duration_s"]
    passed = (len(rows) == 500*duration and not fell and not stopped and clear
              and drift <= .25 and abs(speed-v) <= .15 and end >= .70*duration*v)
    return dict(ticks=len(rows), passed=passed, fall=fell, stop=stopped, end_x_m=end,
                wall_ms=wall_ms, max_lateral_m=drift, mean_vx_after_1s=speed)


@@SIGNALS@@
@@ACTIVE@@

def run(work):
    check(ROOT/"manifest.json", "@@MANIFEST@@")
    spec = json.loads((ROOT/"manifest.json").read_bytes())
    for name, digest in spec["files"].items():
        check(ROOT/name, digest)
    wheels = {}
    for name in ("mujoco", "onnxruntime"):
        mod = importlib.import_module(name)
        if mod.__version__ != spec[name]:
            raise ValueError(f"Expected {name} {spec[name]}, found {mod.__version__}")
        wheels[name] = Path(mod.__file__).resolve().parent
    build = work/"build"
    subprocess.run(["cmake", "-S", ROOT/"tools/foresight_rt", "-B", build, "-G", "Ninja",
                    "-DCMAKE_BUILD_TYPE=Release", "-DMUJOCO_DIR="+str(wheels["mujoco"]),
                    "-DORT_LIB_DIR="+str(wheels["onnxruntime"]/"capi")], check=True)
    subprocess.run(["cmake", "--build", build, "--target", "g1_foresight_sim", "-j", "3"], check=True)
    native = {k: sha(build/k if k=="g1_foresight_sim" else build/"base"/k) for k in spec["native"]}
    print("Build hashes (informational)", native)
    results = {}
    failed = []
    for actor in spec["actors"]:
        base = work/actor
        base.mkdir()
        paths = {kind: base/("trace"+ext) for kind, ext in spec["outputs"].items()}
        args = [build/"g1_foresight_sim", ROOT/"scene.mjb", ROOT/"policy.onnx", ROOT/"meta.txt",
                str(spec["duration_s"]), str(spec["speed_cm_s"]/100), "0", "0", "0.73", paths["csv"],
                *spec["flags"], "--response", actor[:-3]+"@8", "--diagnostics", paths["diag"],
                "--pose-log", paths["pose"], "--servo-report", paths["servo_file"],
                "--drive-profile", "nominal", "--drive-report", paths["drive_file"]]
        subprocess.run(args, check=True, cwd=base, timeout=180)
        expected = spec["reference"][actor]
        actual = {k: sha(v) for k, v in paths.items()}
        outcome = score(paths["csv"], spec)
        counts = signals(paths["csv"], paths["diag"])
        drive = json.loads(paths["drive_file"].read_bytes())
        mismatch = [k for k, digest in actual.items() if digest != expected["sha256"][k]]
        if counts != expected["signals"] or not active(actor[:-3],counts):
            mismatch.append("signals")
        if any(outcome[key] != val for key, val in expected["score"].items()):
            mismatch.append("score")
        if (drive["profile"] != "nominal" or drive["joint_ticks"] != 29*outcome["ticks"]
                or drive["dynamic_clipped"] or drive["invalid_inputs"] or not 0 <= drive["peak_output_ratio"] <= 1.000001):
            mismatch.append("drive_summary")
        if mismatch:
            failed.append(actor)
        results[actor] = dict(score=outcome, signals=counts, sha256=actual, differences=mismatch, drive=drive)
        print(actor, json.dumps(results[actor]))
    (work/"results.json").write_text(json.dumps(dict(native=native, results=results), indent=2)+"\\n")
    if failed:
        raise SystemExit("DIFFERENT: " + ", ".join(failed))
    print("PASS: reproduced five SIL runs and all 25 output digests. No hardware test.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.output:
        folder = args.output.resolve()
        folder.mkdir(parents=True, exist_ok=False)
        run(folder)
    else:
        with tempfile.TemporaryDirectory(prefix="g1-foresight-") as tmp:
            run(Path(tmp))
'''.replace("@@SIGNALS@@", getsource(signals)).replace("@@ACTIVE@@", getsource(active))


def validate(audit, matrix, data):
    plan = matrix["protocol"]
    require(
        audit["native_regenerated"]
        and audit["episodes"] == len(data["episodes"]) == 492
        and audit["historical_matches"] == 20
        and data["complete"]
        and data["matrix_sha256"] == audit["matrix_sha256"]
        and audit["ticks"] == sum(r["ticks"] for r in data["episodes"])
        and plan["cases"] == ev.matrix()
        and plan["arms"] == list(ev.ARMS)
        and plan["seeds"] == list(ev.SEEDS)
        and plan["screen"] == ev.SCREEN
        and plan["cadence_sha256"] == ev.HISTORY
        and data["actors"] == ev.ACTORS,
        "Missing verified Foresight campaign",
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
                    r[k] == actor + "/" + c["case"] + ext for k, ext in ev.FILES.items()
                ),
                "Wrong paired condition",
            )
    return cases, index


def decide(root, cases, index):
    for seed in ev.SEEDS:
        actors = [a + "_" + seed for a in ARMS]
        for case in cases:
            counters = {}
            for actor in actors:
                r = index[actor, case["case"]]
                for field in ("csv", "diag"):
                    check(root / r[field], r[ev.HASHES[field]])
                counters[actor] = signals(root / r["csv"], root / r["diag"])
                if not active(actor[:-3], counters[actor]):
                    break
            else:
                return case, actors, counters, seed
    raise ValueError("No primary profile exercising all corrections")


def collect():
    root = ev.ROOT
    audit = ev.read(root.parent / "audit.json")
    check(root / "summary.json", audit["summary_sha256"])
    check(root / "matrix.json", audit["matrix_sha256"])
    data = ev.read(root / "summary.json")
    matrix = ev.read(root / "matrix.json")
    plan = matrix["protocol"]
    cases, index = validate(audit, matrix, data)
    case, actors, counters, seed = decide(root, cases, index)
    scene = matrix["scenes"][case["course"]]
    files = {
        "README.md": README.format(
            width_mm=case["width_mm"],
            offset_mm=case["offset_mm"],
            speed_cm_s=case["speed_cm_s"],
            seed=seed,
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
    check(ev.REVIEW / "fit.json", plan["fit_sha256"])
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
        selection="first primary profile in seed-major matrix order exercising each correction with a received bias",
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
        outputs=ev.FILES,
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
