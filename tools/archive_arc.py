"""Package one audited G1 Arc case for six-way, offline, packet-level reproduction."""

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

from tools import eval_arc as ev
from tools.servo_stress import require
from tools.step_data import check, sha

OUTPUT = Path("runs/g1_arc/G1-Arc-SIL.zip")
ARMS = ("relay", "combined", "fixed", "swing", "powered", "arc")
README = """# G1 Arc 单场复现

完整解压到 Linux 或 WSL 的 Linux 文件系统，进入解压目录后运行

    python3 run_sil.py

如需保留日志和 results.json，可指定尚未创建的输出目录

    python3 run_sil.py --output ~/arc-results

环境为 x86-64 Linux、Python 3.11+、CMake 3.20+、Ninja、支持 C++20 的 g++、
MuJoCo 4.0.1 和 ONNX Runtime 1.32.0。依赖就绪后无需原仓库、训练数据、GPU、显示器或网络。

## 配对与选取

本例首沟宽 {width_mm} mm，偏移 {offset_mm} mm，目标速度 {speed_cm_s} cm/s，策略种子 {seed}。
控制频率 500 Hz，传感器和执行器链路各延迟 8 ms，含 4 ms 电机时间常数、2 mrad 回差和被动摩擦。
采用标称驱动，未启用加速热过程、推理回放或链路抖动。

| 方案 | 触壁预警 | 控制 | 逆动力学前馈 |
|---|---|---|---|
| relay | 旁路记录 | 无叠加 | 无 |
| combined | 原 16–40 ms | 小幅抬脚与时延补偿 | 无 |
| fixed | 长窗，固定中心 80 ms | 足尖轨迹 | 无 |
| swing | 长窗，自适应中心 | 足尖轨迹 | 无 |
| powered | 长窗，固定中心 80 ms | 足尖轨迹 | 有 |
| arc | 长窗，自适应中心 | 足尖轨迹 | 有 |

在八组完整主矩阵内按种子、路线的预设顺序选择首个满足以下六项覆盖的组合。
四个长窗方案各有触发且实际收到非零目标偏置，两个含前馈的方案各有非零前馈量送达。
如未出现全覆盖则选覆盖最多的第一组。此次达到 {coverage}/6 项。未用通过、跌倒或接触时长选择。
本包保留上述六组，另外两组 predict、cue 仅在完整研究中评估。

## 逐拍核验

先在临时目录构建原始程序并运行六组。逐组核对 5 份输出摘要和重算的通过判据。
然后只在临时源副本中添加两个记录点，分别位于指令入队之前和 MuJoCo 接收端计算电机力矩之前。
重新编译再跑六组，要求所有 30 份研究输出与首次运行及原实验均逐字节一致。程序同时核对
每拍发送的 29 个有符号 tau_ff 分量及其绝对峰值、脚侧、接收端包序号与原向量。
接收端另核对各轴前馈不超过本轴力矩限值的 6% 和 4 N·m 两者中的较小值。初始化或
停机时接收向量应为零。若保留输出，probe 下各方案的 sent.f32、received.f32 为小端，
每行 29 个单精度数，步长 2 ms。rx_ff_ms 是实际收到非零前馈指令的持续时间。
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
    legacy = arm in ("relay", "combined")
    if arm not in ("relay", "combined", "fixed", "swing", "powered", "arc"):
        raise ValueError("Unknown case")
    terms = dict(
        lift=0.006001,
        lead=0.006001,
        residual=0.003001,
        bias=0.009001 if legacy else 0.040001,
        ff=4.00001,
        request=0.040001,
        rate=1.71001,
        accel=120.0001,
    )
    counts = {k + "_ms": 0 for k in terms}
    counts.update(
        pulses=0, triggers=0, rx_bias_ms=0, rx_ff_ms=0, peak_ff_nm=0.0, plans=0
    )
    last = 0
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
        expected = (
            -1
            if legacy
            else int(d["fixed" if arm in ("fixed", "powered") else "adaptive"])
        )
        if int(d["trigger"]) != expected:
            raise ValueError("Wrong trigger source")
        counts["pulses"] += int(int(d["pulse"]) >= 0)
        counts["triggers"] += int(expected >= 0)
        in_motion = int(d["stage"]) > 0
        if in_motion and (legacy or int(d["leg"]) < 0):
            raise ValueError("Unexpected swing")
        counts["plans"] += int(in_motion and float(d["elapsed"]) == 0)
        counts["peak_ff_nm"] = max(counts["peak_ff_nm"], float(d["ff"]))
        for name, cap in terms.items():
            value = float(d[name])
            if not 0 <= value <= cap:
                raise ValueError("Invalid correction")
            if value > 1.0e-8:
                if int(d["near"]) != 1 or int(d["enabled"]) != 1:
                    raise ValueError("Unauthorized correction")
                if name == "ff" and arm not in ("powered", "arc"):
                    raise ValueError("Wrong feedforward arm")
                if arm == "relay" or (
                    not legacy
                    and (not in_motion or name in ("lead", "lift", "residual"))
                ):
                    raise ValueError("Unexpected correction")
                counts[name + "_ms"] += 2
        if not legacy and float(d["bias"]) > float(d["request"]) + 1.0e-7:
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
            for k in ("bias", "ff"):
                counts["rx_" + k + "_ms"] += 2 * int(
                    float(commands[packet - 1][k]) > 1.0e-8
                )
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
                arm not in ("arc", "powered")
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
        active += 2 * int(max(map(abs, rx)) > 1.0e-8)
    return dict(ticks=len(sent), joint_samples=29 * len(sent), rx_ff_ms=active)


def instrument(source):
    """Patch a temporary source copy. CMake regenerates the driver on rebuild."""
    for file, hook, expression, name in (
        ("main_cpp_sim.cpp", "    const auto& rx = transport.push(", "out", "sent.f32"),
        (
            "mujoco_backend.cpp",
            "  saturated_joints_ = 0;\n  peak_demand_ratio_ = 0;\n  for (int i = 0; i < kNumJoints; ++i) {",
            "cmd",
            "received.f32",
        ),
    ):
        path = source / "cpp_deploy/src" / file
        content = path.read_text(encoding="utf-8")
        if content.count(hook) != 1 or "#include <fstream>" not in content:
            raise ValueError("Ambiguous receiver instrumentation point")
        log = (
            '  { static_assert(kNumJoints==29); static std::ofstream ff_audit("'
            + name
            + '", std::ios::binary);\n'
            + "    ff_audit.write(reinterpret_cast<const char*>("
            + expression
            + ".tau_ff.data()),29*sizeof(float));\n"
            + '    if(!ff_audit) throw std::runtime_error("feedforward log failed"); }\n'
        )
        if expression == "cmd":
            log += (
                "  for(int j=0;j<29;++j) if(!(std::abs(cmd.tau_ff[j])<=std::min(4.,.06*limits_[j])+1.e-5))\n"
                '    throw std::runtime_error("Receiver feedforward over joint limit");\n'
            )
        path.write_text(content.replace(hook, log + hook), encoding="utf-8")


RUNNER = (
    '''"""Run the archived G1 Arc six-arm experiment, entirely offline."""
import argparse
import csv
from hashlib import file_digest
import importlib
import json
import math
from pathlib import Path
import shutil
import struct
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
@@VECTORS@@
@@INSTRUMENT@@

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
    source = work/"source"
    for name, digest in spec["files"].items():
        if name.startswith(("tools/", "cpp_deploy/")):
            dst=source/name
            dst.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(ROOT/name,dst)
            check(dst,digest)
    build = work/"build"
    subprocess.run(["cmake", "-S", source/"tools/arc_rt", "-B", build, "-G", "Ninja",
                    "-DCMAKE_BUILD_TYPE=Release", "-DMUJOCO_DIR="+str(wheels["mujoco"]),
                    "-DORT_LIB_DIR="+str(wheels["onnxruntime"]/"capi")], check=True)
    subprocess.run(["cmake", "--build", build, "--target", "g1_arc_sim", "-j", "3"], check=True)
    native = {k: sha(build/k if k=="g1_arc_sim" else build/"base"/k) for k in spec["native"]}
    print("Build hashes (informational)", native)
    original = reproduce(spec,work,build,False)
    instrument(source)
    subprocess.run(["cmake", "--build", build, "--target", "g1_arc_sim", "-j", "3"], check=True)
    measured = reproduce(spec,work/"probe",build,True)
    (work/"results.json").write_text(json.dumps(dict(native=native, original=original, probe=measured),indent=2)+"\\n")
    print("PASS: six arms and all 30 output digests reproduced twice, including per-joint feedforward probe. No hardware test.")


def reproduce(spec,work,build,probe):
    work.mkdir(exist_ok=True)
    results = {}
    failed = []
    for actor in spec["actors"]:
        base = work/actor
        base.mkdir()
        paths = {kind: base/("trace"+ext) for kind, ext in spec["outputs"].items()}
        args = [build/"g1_arc_sim", ROOT/"scene.mjb", ROOT/"policy.onnx", ROOT/"meta.txt",
                str(spec["duration_s"]), str(spec["speed_cm_s"]/100), "0", "0", "0.73", paths["csv"],
                *spec["flags"], "--response", actor[:-3]+"@8", "--diagnostics", paths["diag"],
                "--pose-log", paths["pose"], "--servo-report", paths["servo_file"],
                "--drive-profile", "nominal", "--drive-report", paths["drive_file"]]
        subprocess.run(args, check=True, cwd=base, timeout=180)
        expected = spec["reference"][actor]
        actual = {k: sha(v) for k, v in paths.items()}
        outcome = score(paths["csv"], spec)
        counts = signals(paths["csv"], paths["diag"],actor[:-3])
        vectors = verify_vectors(base,paths["csv"],paths["diag"],actor[:-3]) if probe else None
        if probe and (vectors["rx_ff_ms"]!=counts["rx_ff_ms"] or vectors["ticks"]!=outcome["ticks"]):
            raise ValueError("Feedforward count mismatch")
        drive = json.loads(paths["drive_file"].read_bytes())
        mismatch = [k for k, digest in actual.items() if digest != expected["sha256"][k]]
        if counts != expected["signals"]:
            mismatch.append("signals")
        if any(outcome[key] != val for key, val in expected["score"].items()):
            mismatch.append("score")
        if (drive["profile"] != "nominal" or drive["joint_ticks"] != 29*outcome["ticks"]
                or drive["dynamic_clipped"] or drive["invalid_inputs"] or not 0 <= drive["peak_output_ratio"] <= 1.000001):
            mismatch.append("drive_summary")
        if mismatch:
            failed.append(actor)
        results[actor] = dict(score=outcome, signals=counts, sha256=actual, differences=mismatch, drive=drive, vectors=vectors)
        print(actor, json.dumps(results[actor]))
    if failed:
        raise SystemExit("DIFFERENT: " + ", ".join(failed))
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.output:
        folder = args.output.resolve()
        folder.mkdir(parents=True, exist_ok=False)
        run(folder)
    else:
        with tempfile.TemporaryDirectory(prefix="g1-arc-") as tmp:
            run(Path(tmp))
'''.replace("@@SIGNALS@@", getsource(signals))
    .replace("@@VECTORS@@", getsource(verify_vectors))
    .replace("@@INSTRUMENT@@", getsource(instrument))
)


def validate(audit, matrix, data):
    plan = matrix["protocol"]
    require(
        audit["native_regenerated"]
        and audit["episodes"] == len(data["episodes"]) == 640
        and audit["historical_matches"] == 24
        and data["complete"]
        and data["matrix_sha256"] == audit["matrix_sha256"]
        and audit["ticks"] == sum(r["ticks"] for r in data["episodes"])
        and plan["cases"] == ev.matrix()
        and plan["arms"] == list(ev.ARMS)
        and plan["seeds"] == list(ev.SEEDS)
        and plan["screen"] == ev.SCREEN
        and plan["foresight_sha256"] == ev.PRIOR
        and data["actors"] == ev.ACTORS,
        "Missing verified Arc campaign",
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


def coverage(counters, seed):
    def values(arm):
        return counters[arm + "_" + seed]

    return {
        **{
            a + "_rx_bias": bool(values(a)["triggers"] and values(a)["rx_bias_ms"])
            for a in ("fixed", "swing", "powered", "arc")
        },
        **{a + "_rx_ff": bool(values(a)["rx_ff_ms"]) for a in ("powered", "arc")},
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
    check(ev.REVIEW / "geometry.json", plan["geometry_sha256"])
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
        geometry_sha256=plan["geometry_sha256"],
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
