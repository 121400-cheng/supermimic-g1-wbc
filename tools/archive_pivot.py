"""Archive a standalone synchronous four-way comparison without any original trajectory logs."""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import tempfile
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

from tools import eval_pivot as ev
from tools.servo_stress import require
from tools.step_data import sha, check

OUTPUT = Path("runs/g1_pivot/G1-Pivot-SIL.zip")
CASE = "gap255_offset67_v83_noise"
ACTORS = ("relay_s1", "impedance_s1", "preview_s1", "pivot_s1")
README = """# G1 Pivot 单场复跑包

仅供 Linux / WSL x86-64 软件在环仿真。解压到 Linux 文件系统，在解压目录运行

    python3 run_sil.py

使用 Python 3.11+、g++ 13.3 或兼容的 C++20 编译器、CMake 3.20+、Ninja、MuJoCo 4.0.1、
ONNX Runtime 1.32.0。无需原仓库、PyTorch、GPU 或联网。保留输出使用 --output 指向新目录。

本包复现动图首段的 255 mm 双沟、感知退化、s1，并增加仅预瞄一组。四组共用一个 Relay 策略，
从源代码编译 500 Hz 观测与控制器，重新运行物理仿真并核对 16 个独立文件的哈希和逐场通过结果。
PASS 表示精确复现，包含原轨迹中的失败结果。不同编译器、浮点库或硬件可能导致轨迹差异。
未包含原始轨迹、真机控制指令和异步测量。该例为事后选取，完整试验请查阅展示包。
"""

RUNNER = '''"""Run the archived G1 Pivot four-arm experiment, entirely offline."""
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
    subprocess.run(["cmake", "-S", ROOT/"tools/pivot_rt", "-B", build, "-G", "Ninja",
                    "-DCMAKE_BUILD_TYPE=Release", "-DMUJOCO_DIR="+str(wheels["mujoco"]),
                    "-DORT_LIB_DIR="+str(wheels["onnxruntime"]/"capi")], check=True)
    subprocess.run(["cmake", "--build", build, "--target", "g1_pivot_sim", "-j", "3"], check=True)
    native = {k: sha(build/k if k=="g1_pivot_sim" else build/"base"/k) for k in spec["native"]}
    print("Build hashes (informational)", native)
    results = {}
    failed = []
    for actor in spec["reference"]:
        base = work/actor
        base.mkdir()
        paths = {kind: base/("trace"+ext) for kind, ext in spec["outputs"].items()}
        args = [build/"g1_pivot_sim", ROOT/"scene.mjb", ROOT/"relay_s1.onnx", ROOT/"meta.txt",
                str(spec["duration_s"]), str(spec["speed_cm_s"]/100), "0", "0", "0.73", paths["csv"],
                *spec["flags"], "--response", actor[:-3], "--diagnostics", paths["diag"],
                "--pose-log", paths["pose"], "--servo-report", paths["servo_file"]]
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
    print("PASS: reproduced four SIL runs and all 16 trajectory digests. No hardware test.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.output:
        folder = args.output.resolve()
        folder.mkdir(parents=True, exist_ok=False)
        run(folder)
    else:
        with tempfile.TemporaryDirectory(prefix="g1-pivot-") as tmp:
            run(Path(tmp))
'''


def collect():
    root = ev.ROOT
    audit = ev.read(root.parent / "audit.json")
    check(root / "summary.json", audit["summary_sha256"])
    check(root / "matrix.json", audit["matrix_sha256"])
    data = ev.read(root / "summary.json")
    matrix = ev.read(root / "matrix.json")
    plan = matrix["protocol"]
    require(
        audit["native_regenerated"]
        and audit["episodes"] == 350
        and data["complete"]
        and data["matrix_sha256"] == audit["matrix_sha256"],
        "Missing verified study",
    )
    (case,) = (x for x in plan["cases"] if x["case"] == CASE)
    scene = matrix["scenes"][case["course"]]
    files = {"README.md": README.encode()}

    def put(name, path, digest=None):
        require(not path.is_symlink() and name not in files, "Bad entry")
        raw = path.read_bytes()
        if digest:
            require(sha256(raw).hexdigest() == digest, "Input changed " + name)
        files[name] = raw

    for name, digest in plan["sources"].items():
        if name.startswith(
            ("cpp_deploy/", "tools/pivot_rt/", "tools/relay_rt/")
        ) and name.endswith((".hpp", ".h", ".cpp", "CMakeLists.txt")):
            put(name, Path(name), digest)
    for path in sorted(Path("cpp_deploy").glob("*/*.cpp")):
        if path.as_posix() not in files:
            put(path.as_posix(), path)
    put("LICENSE", Path("LICENSE"))
    put("scene.mjb", root / (case["course"] + ".mjb"), scene["sha256"])
    put("meta.txt", ev.old.OLD / "relay_s1/meta.txt", ev.old.relay.prior.CONTROL_SHA)
    put(
        "relay_s1.onnx",
        Path("runs/g1_relay/models/relay_s1/perceptive.onnx"),
        plan["models"]["relay_s1"],
    )
    refs = {}
    for actor in ACTORS:
        (r,) = (
            x for x in data["episodes"] if x["actor"] == actor and x["case"] == CASE
        )
        for k, h in ev.old.HASHES.items():
            check(root / r[k], r[h])
        refs[actor] = dict(
            sha256={k: r[h] for k, h in ev.old.HASHES.items()},
            score={
                k: r[k]
                for k in ("passed", "fall", "stop", "ticks", "end_x_m", "max_lateral_m")
            },
        )
    spec = dict(
        case=CASE,
        audit=audit,
        reference=refs,
        gaps_m=scene["gaps_m"],
        duration_s=case["duration_s"],
        speed_cm_s=case["speed_cm_s"],
        flags=case["flags"],
        native=plan["native"],
        mujoco=plan["mujoco"],
        onnxruntime=plan["ort"],
        outputs=ev.old.FILES,
        files={k: sha256(v).hexdigest() for k, v in files.items()},
    )
    files["manifest.json"] = (
        json.dumps(spec, sort_keys=True, indent=2) + "\n"
    ).encode()
    files["run_sil.py"] = RUNNER.replace(
        "@@MANIFEST@@", sha256(files["manifest.json"]).hexdigest()
    ).encode()
    compile(files["run_sil.py"], "run_sil.py", "exec")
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
