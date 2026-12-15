"""Create the deterministic one-course Linux/WSL G1 Rebound simulation kit."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import tempfile
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

from tools import eval_rebound as ev
from tools.servo_stress import require
from tools.step_data import sha, check

MATRIX = "d99d5cb72b56964e56b2b6d433ff529fd109fb135e81740e72e7710830cc3e72"
SUMMARY = "742f33fb34c2e0e7aff45ba774704e343268517f811185302bb81fcce4ab120f"
CASE = "gap257_offset-53_v83_noise"
RUNS = ("rebound_s1", "timed_s1")
OUTPUT = Path("runs/g1_rebound/G1-Rebound-SIL.zip")

README = """# G1 Rebound 双沟单场复现实验

只用于 Linux 或 WSL 的离线软件在环研究。包内没有真机驱动程序、现场数据或硬件通信流程。
不需要原仓库、PyTorch、训练数据、GPU 或显示器。请在 Linux 文件系统解压，避免共享磁盘的符号链接限制。

## 运行

使用 x86-64 Linux、Python 3.11 或更新版本、CMake 3.20+、Ninja、支持 C++20 的 g++。
原验证环境使用 Ubuntu、GCC 13.3、MuJoCo 4.0.1 和 ONNX Runtime 1.32.0。
在装有对应 Python 轮子和构建工具的环境中，进入解压后的目录执行

    python3 run_sil.py

默认在新建临时目录编译与运行，结束后清理。若要保留日志，在尚不存在的目录输出

    python3 run_sil.py --output ~/rebound-257-results

程序先核对清单和依赖，再编译独立的 g1_rebound_sim 目标。原始编译目标依赖的 CMake 源树一并保留。
两个实验都会重新运行 C++、ONNX 推理和 MuJoCo 物理模拟。未附预录轨迹。
每条轨迹的四个文件分别记录物理状态、策略与调度诊断、伺服统计和逐步姿态。
姿态文件按小端 float64 保存，每帧 37 个数，包含初始状态。

## 复核内容

同一策略种子 s1，同一传感扰动种子 107604，同一条偏移 −53 mm 的双沟路线，首沟宽 257 mm。
前进指令 0.83 m/s，7 秒，物理步进 500 Hz，策略更新 50 Hz，含噪声、丢测、扫描遮挡、
传感与执行各 8 ms 延迟、回差和电机时间常数。两次都使用 Relay 主策略与 Rebound 恢复控制。

- rebound_s1 同步推理。原实验横向偏移峰值约 0.1653 m，有触壁，通过。
- timed_s1 按固定服务时间回灌，允许降级到 Lead。原实验未跌倒，横向偏移峰值约 0.2868 m，
  超过 0.25 m 限制，判定未通过。

timing.ns 的每行依次为主策略和备用策略的服务时间，单位纳秒。取自 Relay 既有共享核测量，
按相同种子、相应工况循环填满 350 个时隙。第 40 个时隙起与原始测量对齐，时隙从零编号。
这是虚拟时钟闭环，不测本机实时性。历史计时不含新增接触辨识与恢复模块的耗时。

每次复跑对照原实验的物理 CSV、诊断 CSV、伺服 JSON 和姿态 BIN 的 SHA-256，并独立重算通过条件。
最后出现 PASS 表示两次轨迹与结果完全复现，包括 timed_s1 未通过的事实。编译后可执行文件的哈希
仅供定位环境差异，路径、编译器与链接设置可能改变它。不同 CPU、数值库或浮点运算也可能让轨迹分叉。
若任一目标文件不同，脚本会报告具体文件名和实测摘要，返回非零，不会用近似成绩替代精确复现。
单一场景不能代表总体性能或真机部署能力。请保留本地研究用途。
"""

RUNNER = '''"""Run the archived G1 Rebound virtual-clock experiment, entirely offline."""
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
    subprocess.run(["cmake", "-S", ROOT/"cpp_deploy", "-B", build, "-G", "Ninja",
                    "-DCMAKE_BUILD_TYPE=Release", "-DMUJOCO_DIR="+str(wheels["mujoco"]),
                    "-DORT_LIB_DIR="+str(wheels["onnxruntime"]/"capi")], check=True)
    subprocess.run(["cmake", "--build", build, "--target", "g1_rebound_sim", "-j", "3"], check=True)
    native = {k: sha(build/k) for k in spec["native"]}
    print("Build hashes (informational)", native)
    results = {}
    failed = []
    for actor in ("rebound_s1", "timed_s1"):
        base = work/actor
        base.mkdir()
        paths = {kind: base/("trace"+ext) for kind, ext in spec["outputs"].items()}
        args = [build/"g1_rebound_sim", ROOT/"scene.mjb", ROOT/"relay_s1.onnx", ROOT/"meta.txt",
                str(spec["duration_s"]), str(spec["speed_cm_s"]/100), "0", "0", "0.73", paths["csv"],
                *spec["flags"], "--response", "rebound", "--diagnostics", paths["diag"],
                "--pose-log", paths["pose"], "--servo-report", paths["servo_file"]]
        if actor == "timed_s1":
            args.extend(["--durations", ROOT/"timing.ns", "--fallback", ROOT/"lead_s1.onnx"])
        subprocess.run(args, check=True, cwd=base, timeout=180)
        expected = spec["reference"][actor]
        actual = {k: sha(v) for k, v in paths.items()}
        outcome = score(paths["csv"], spec)
        mismatch = [k for k, digest in actual.items() if digest != expected["sha256"][k]]
        if any(outcome[key] != val for key, val in expected["score"].items()):
            mismatch.append("score")
        if mismatch:
            failed.append(actor)
        results[actor] = dict(score=outcome, sha256=actual, differences=mismatch)
        print(actor, json.dumps(results[actor]))
    (work/"results.json").write_text(json.dumps(dict(native=native, results=results), indent=2)+"\\n")
    if failed:
        raise SystemExit("DIFFERENT: " + ", ".join(failed))
    print("PASS: reproduced both SIL runs and all 8 trajectory digests. No hardware test.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.output:
        folder = args.output.resolve()
        folder.mkdir(parents=True, exist_ok=False)
        run(folder)
    else:
        with tempfile.TemporaryDirectory(prefix="g1-rebound-") as tmp:
            run(Path(tmp))
'''


def collect():
    root = ev.ROOT
    check(root/"matrix.json", MATRIX)
    check(root/"summary.json", SUMMARY)
    doc, matrix = [ev.relay.read(root/(k+".json")) for k in ("summary", "matrix")]
    protocol = matrix["protocol"]
    require(doc["complete"] and len(doc["episodes"]) == 384 and doc["matrix_sha256"] == MATRIX
            and protocol["cases"] == ev.matrix() and protocol["relay_summary"] == ev.OLD_SHA,
            "Expected the original Rebound study")
    check(ev.OLD/"summary.json", ev.OLD_SHA)
    former = ev.relay.read(ev.OLD/"summary.json")
    selected = next(c for c in protocol["cases"] if c["case"] == CASE)
    scene = matrix["scenes"][selected["course"]]
    files = {}

    def put(path, digest=None, name=None):
        key = name or path.as_posix()
        require(key not in files and path.is_file() and not path.is_symlink(), "Duplicate or missing file")
        data = path.read_bytes()
        require(digest is None or sha256(data).hexdigest() == digest, "Changed input "+str(path))
        files[key] = data

    for name, digest in protocol["sources"].items():
        if name.endswith((".hpp", ".cpp", ".h", "CMakeLists.txt")):
            put(Path(name), digest)
    # CMake configures all targets before building only the Rebound executable.
    for name in ("src/main_benchmark", "src/main_replay", "tests/stride_replay", "tests/test_realtime_controller",
                 "tests/test_sdk2_offline", "tests/test_sensor_frontend", "tests/test_servo_stress"):
        put(Path("cpp_deploy")/(name+".cpp"))
    put(Path("LICENSE"))
    put(root/(selected["course"]+".mjb"), scene["sha256"], "scene.mjb")
    put(ev.OLD/"relay_s1/meta.txt", ev.relay.prior.CONTROL_SHA, "meta.txt")
    for role in ("lead", "relay"):
        actor = role+"_s1"
        put(Path("runs/g1_"+role)/"models"/actor/"perceptive.onnx", former["models"][actor]["sha256"], actor+".onnx")
    groups = ev.timings()
    schedule = ev.schedule(groups, "timed", "s1", selected)
    require(len(schedule) == 350 and ev.clock_for("timed") == protocol["clock"]["timed"], "Wrong schedule")
    files["timing.ns"] = "".join(f"{a} {b}\n" for a, b in schedule).encode("ascii")
    files["README.md"] = README.encode("utf-8")
    reference = {}
    for actor in RUNS:
        row, = (r for r in doc["episodes"] if r["actor"] == actor and r["case"] == CASE)
        for k, field in ev.HASHES.items():
            check(root/row[k], row[field])
        reference[actor] = dict(sha256={k: row[v] for k, v in ev.HASHES.items()},
                                score={k: row[k] for k in ("passed", "ticks", "fall", "stop", "end_x_m", "max_lateral_m")})
    spec = dict(case=CASE, matrix_sha256=MATRIX, summary_sha256=SUMMARY, gaps_m=scene["gaps_m"],
                relay_summary_sha256=ev.OLD_SHA, timing_sha256=protocol["timing_sha256"],
                timing_case=selected["timing_case"], clock=ev.clock_for("timed"), reference=reference,
                native=protocol["native"], mujoco=protocol["mujoco"], onnxruntime=protocol["ort"],
                duration_s=selected["duration_s"], speed_cm_s=selected["speed_cm_s"], flags=selected["flags"],
                outputs=ev.FILES, files={k: sha256(v).hexdigest() for k, v in files.items()})
    files["manifest.json"] = (json.dumps(spec, sort_keys=True, indent=2)+"\n").encode("ascii")
    files["run_sil.py"] = RUNNER.replace("@@MANIFEST@@", sha256(files["manifest.json"]).hexdigest()).encode()
    compile(files["run_sil.py"], "run_sil.py", "exec")
    return files


def archive(out):
    files = collect()
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as temp:
        path = Path(temp)/"experiment.zip"
        with ZipFile(path, "x") as z:
            for name in sorted(files):
                z.writestr(ZipInfo(name), files[name], compress_type=ZIP_DEFLATED, compresslevel=3)
        with ZipFile(path) as z:
            require(z.namelist() == sorted(files) and all(z.read(k) == files[k] for k in files),
                    "ZIP verification failed")
        digest = sha(path)
        if out.exists():
            check(out, digest)
        else:
            path.rename(out)
        out.with_name(out.name+".sha256").write_bytes(f"{digest}  {out.name}\n".encode())
    print(out, out.stat().st_size, digest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    archive(parser.parse_args().output)
