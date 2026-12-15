"""Build a self-contained Cadence SIL 2x2 experiment from the audited campaign."""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import tempfile
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

from tools import eval_cadence as ev
from tools.servo_stress import require
from tools.step_data import check, sha

OUTPUT = Path("runs/g1_cadence/G1-Cadence-SIL.zip")
CASE = "gap242_offset36_v81_combined_dynamic"
ACTORS = ("pivot_s1", "stagger_s1", "filtered_s1", "cadence_s1")
README = """# G1 Cadence 动态执行器单场复现实验

本包只运行 MuJoCo 离线软件在环仿真，无需原仓库、训练数据、PyTorch、GPU 或显示器。
使用 x86-64 Linux 或 WSL，Python 3.11+、支持 C++20 的 g++、CMake 3.20+、Ninja、
MuJoCo 4.0.1、ONNX Runtime 1.32.0。原验证环境为 Ubuntu 和 GCC 13.3。
在安装了上述依赖的环境中，完整解压至 Linux 文件系统，进入解压目录运行

    python3 run_sil.py

默认在临时目录编译和执行。若要保留每组的逐步轨迹和汇总，请指定一个尚不存在的目录

    python3 run_sil.py --output ~/cadence-242-results

## 四组对照

同一 Relay 主策略和种子 s1，首沟宽 242 mm，偏移 36 mm，目标速度 0.81 m/s，
物理步长 2 ms，时长上限 7 s。传感与执行链路各延迟 8 ms，加入电机时间常数、
回差、被动摩擦以及动态执行器模型。四次均使用同步策略推理。

| 组别 | 二级触壁筛选 | 卸载与平衡预瞄 |
| --- | --- | --- |
| pivot_s1 | 关闭 | 同时允许 |
| stagger_s1 | 关闭 | 分时接力 |
| filtered_s1 | 开启 | 同时允许 |
| cadence_s1 | 开启 | 分时接力 |

时序与筛选为两个独立实验因素。动态执行器考虑摩擦、带宽与负载相关降额，
热状态用加速的归一化代理表示，未经目标设备标定。单一工况无法估计总体通过率或真机性能。

## 核验方式

程序先校验输入文件与清单，重新编译 C++ 控制器并运行闭环。每组独立核对物理状态 CSV、
指令诊断 CSV、姿态 BIN、伺服 JSON 和动态执行器 JSON 的 SHA-256，
再从实际物理日志重算通过判据，检查关节步数、无效输入计数与输出峰值比例。
四组共 20 个输出摘要。包中仅含源码、场景、模型、元数据和预期摘要，未附原始逐步记录。

最后出现 PASS 表示仿真输出与原研究精确一致，也包括其中可能失败的轨迹。
若编译器、CPU 或数值库不同，轨迹可能出现差异。编译产物的哈希只辅助核查环境，
评分或任一输出内容不同都会返回非零。完整矩阵和异步时序测量请查阅展示包。
"""

RUNNER = '''"""Run the archived G1 Cadence four-arm experiment, entirely offline."""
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
    subprocess.run(["cmake", "-S", ROOT/"tools/cadence_rt", "-B", build, "-G", "Ninja",
                    "-DCMAKE_BUILD_TYPE=Release", "-DMUJOCO_DIR="+str(wheels["mujoco"]),
                    "-DORT_LIB_DIR="+str(wheels["onnxruntime"]/"capi")], check=True)
    subprocess.run(["cmake", "--build", build, "--target", "g1_cadence_sim", "-j", "3"], check=True)
    native = {k: sha(build/k if k=="g1_cadence_sim" else build/"base"/k) for k in spec["native"]}
    print("Build hashes (informational)", native)
    results = {}
    failed = []
    for actor in spec["actors"]:
        base = work/actor
        base.mkdir()
        paths = {kind: base/("trace"+ext) for kind, ext in spec["outputs"].items()}
        args = [build/"g1_cadence_sim", ROOT/"scene.mjb", ROOT/"relay_s1.onnx", ROOT/"meta.txt",
                str(spec["duration_s"]), str(spec["speed_cm_s"]/100), "0", "0", "0.73", paths["csv"],
                *spec["flags"], "--response", actor[:-3], "--diagnostics", paths["diag"],
                "--pose-log", paths["pose"], "--servo-report", paths["servo_file"],
                "--drive-profile", "dynamic", "--drive-report", paths["drive_file"]]
        subprocess.run(args, check=True, cwd=base, timeout=180)
        expected = spec["reference"][actor]
        actual = {k: sha(v) for k, v in paths.items()}
        outcome = score(paths["csv"], spec)
        drive = json.loads(paths["drive_file"].read_bytes())
        mismatch = [k for k, digest in actual.items() if digest != expected["sha256"][k]]
        if any(outcome[key] != val for key, val in expected["score"].items()):
            mismatch.append("score")
        if (drive["profile"] != "dynamic" or drive["joint_ticks"] != 29*outcome["ticks"]
                or drive["invalid_inputs"] or not 0 <= drive["peak_output_ratio"] <= 1.000001):
            mismatch.append("drive_summary")
        if mismatch:
            failed.append(actor)
        results[actor] = dict(score=outcome, sha256=actual, differences=mismatch, drive=drive)
        print(actor, json.dumps(results[actor]))
    (work/"results.json").write_text(json.dumps(dict(native=native, results=results), indent=2)+"\\n")
    if failed:
        raise SystemExit("DIFFERENT: " + ", ".join(failed))
    print("PASS: reproduced four SIL runs and all 20 output digests. No hardware test.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.output:
        folder = args.output.resolve()
        folder.mkdir(parents=True, exist_ok=False)
        run(folder)
    else:
        with tempfile.TemporaryDirectory(prefix="g1-cadence-") as tmp:
            run(Path(tmp))
'''


def validate(audit, matrix, data):
    plan = matrix["protocol"]
    require(
        audit["native_regenerated"]
        and audit["episodes"] == len(data["episodes"]) == 492
        and audit["historical_matches"] == 30
        and data["complete"]
        and data["matrix_sha256"] == audit["matrix_sha256"]
        and audit["ticks"] == sum(r["ticks"] for r in data["episodes"])
        and plan["cases"] == ev.matrix()
        and plan["arms"] == list(ev.ARMS)
        and plan["seeds"] == list(ev.SEEDS)
        and plan["screen"] == ev.SCREEN
        and plan["pivot_sha256"] == ev.HISTORY
        and data["actors"] == ev.ACTORS,
        "Missing verified Cadence campaign",
    )
    index = {(x["actor"], x["case"]): x for x in data["episodes"]}
    require(
        set(index) == {(a, c["case"]) for a in ev.ACTORS for c in plan["cases"]},
        "Incomplete campaign",
    )
    (case,) = (c for c in plan["cases"] if c["case"] == CASE)
    require(
        case["dynamic"] and not case["timed"] and case["group"] == "dynamic",
        "Expected dynamic drive only",
    )
    for actor in ACTORS:
        r = index[actor, CASE]
        require(
            all(r[k] == value for k, value in case.items())
            and all(r[k] == actor + "/" + CASE + ext for k, ext in ev.FILES.items()),
            "Wrong paired condition",
        )
    return case, index


def collect():
    root = ev.ROOT
    audit = ev.read(root.parent / "audit.json")
    check(root / "summary.json", audit["summary_sha256"])
    check(root / "matrix.json", audit["matrix_sha256"])
    data = ev.read(root / "summary.json")
    matrix = ev.read(root / "matrix.json")
    plan = matrix["protocol"]
    case, index = validate(audit, matrix, data)
    scene = matrix["scenes"][case["course"]]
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
            ("cpp_deploy/", "tools/pivot_rt/", "tools/relay_rt/", "tools/cadence_rt/")
        ) and name.endswith((".hpp", ".cpp", ".h", "CMakeLists.txt")):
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
        "relay_s1.onnx",
        Path("runs/g1_relay/models/relay_s1/perceptive.onnx"),
        plan["models"]["relay_s1"],
    )
    check(ev.REVIEW / "fit.json", plan["fit_sha256"])
    refs = {}
    for actor in ACTORS:
        r = index[actor, CASE]
        for k, h in ev.HASHES.items():
            check(root / r[k], r[h])
        drive = ev.read(root / r["drive_file"])
        require(
            drive["profile"] == "dynamic"
            and drive["joint_ticks"] == 29 * r["ticks"]
            and drive["invalid_inputs"] == 0
            and 0 <= drive["peak_output_ratio"] <= 1.000001,
            "Bad drive summary",
        )
        refs[actor] = dict(
            sha256={k: r[h] for k, h in ev.HASHES.items()},
            score={
                k: r[k]
                for k in ("passed", "fall", "stop", "ticks", "end_x_m", "max_lateral_m")
            },
        )
    spec = dict(
        case=CASE,
        actors=ACTORS,
        drive="dynamic",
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
