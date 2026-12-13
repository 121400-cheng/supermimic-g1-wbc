"""Bundle offline response predictors and exercise the isolated, extracted package."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np

from tools.assess_transfer import ARMS
from tools.fit_anchor_g1 import JOINTS
from tools.identify_servos import ROOT, SCRIPTS, load
from tools.predict_servo import predict_one, synthetic
from tools.servo_rich import read_models
from tools.stairs import sha

README = """# G1 右腿单关节响应预测

本包预测台架上位置命令对应的关节位置。只供离线诊断。没有电机指令出口。
数据源为 NVIDIA Anchor-Lab 的物理台架记录，见 https://huggingface.co/datasets/nvidia/Anchor-Lab 。
源数据版本和哈希见 tools 下四份 lock.json，未分发原始记录。数值沿用源字段单位。

在解压目录中使用 Python 3.11 或更新版本和 NumPy。Numba 为可选的物理递推加速依赖。
下面的命令生成合成输入下的响应文件。输出路径需要是新文件。

    python -B -m tools.predict_servo --demo --joint right_knee --output example.csv

也可用自己的记录。每次使用一条连续记录，不能拼接不同的实验。

    python -B -m tools.predict_servo --input input.csv --joint right_knee --output response.csv

输入 CSV 需要 time_ns、command_q、actual_q 三列。时间戳为严格递增的纳秒整数。
记录至少超过 1 秒。需覆盖完整的第一秒，其中 0.2 到 1 秒用于估计常量偏差。
1 秒及以后的 actual_q 可以留空，不会传给模型。角度、符号和命令语义必须与原台架一致。
关节可选 right_hip_pitch、right_hip_roll、right_hip_yaw、right_knee、right_ankle_pitch、right_ankle_roll。

输出从 1 秒开始，包含相对时间、原命令、线性 FIR、物理模型、两版纯网络和两版残差模型。
后三种方法估计的是已有闭环的位置响应，不能直接代替力矩或串入现有 PD。
末两列为新版网络各自的输入裁剪标识。1 代表至少一个标准化特征触发裁剪，
0 也不保证处于训练分布。遇到快速姿态变化、负重接触或多关节协同须另行评估。

review 目录保留留出指标、配对明细、仿真压力测试和旁路诊断。
训练与全量复核还需原项目、PyTorch、SciPy、PyArrow 和对应数据。
"""

EXTRA = ("servo_rich.py","servo_transfer.py","assess_transfer.py","assess_servos.py","stairs.py",
         "predict_servo.py","anchor_single.lock.json","anchor_g1.lock.json","servo_transfer.lock.json",
         "servo_holdout.lock.json")


def inventory(root):
    load(root/"models")
    read_models(root/"rich", root/"models")
    files = {"LICENSE": ROOT/"LICENSE"}
    for k in (*SCRIPTS,*EXTRA):
        files["tools/"+k] = ROOT/"tools"/k
    for folder in ("models","rich"):
        for k in ("manifest",*JOINTS):
            files[f"runs/g1_sysid/{folder}/{k}.json"] = root/folder/(k+".json")
    for folder in ("g1-servo-fit","g1-servo-transfer"):
        for p in (ROOT/"review"/folder).iterdir():
            if p.is_file() and p.suffix in (".json",".csv"):
                files["review/"+folder+"/"+p.name] = p
    for subject in ("data","identifiability","stress","shadow"):
        k = "review/g1-servo-"+subject+".json"
        files[k] = ROOT/k
    for k in ("g1-servo-transfer/summary.json","g1-servo-fit/summary.json","g1-servo-fit/audit.json"):
        if "review/"+k not in files:
            raise ValueError("Missing evaluation "+k)
    transfer = json.loads(files["review/g1-servo-transfer/summary.json"].read_bytes())
    for folder in ("models","rich"):
        if sha(root/folder/"manifest.json")!=transfer["model_sha256"][folder]:
            raise ValueError("Transfer scores do not refer to these weights")
    return files


def check_extracted(stage,root):
    for row in (stage/"SHA256SUMS").read_text().splitlines():
        digest,name = row.split("  ",1)
        if sha(stage/name)!=digest:
            raise ValueError("Changed file "+name)
    for joint in JOINTS:
        out = stage/(joint+".csv")
        subprocess.run([sys.executable,"-B","-m","tools.predict_servo","--demo","--joint",joint,
                        "--output",out.name],cwd=stage,check=True)
        expected = predict_one(root,joint,*synthetic())
        with out.open() as fp:
            rows = list(csv.DictReader(fp))
        if len(rows)!=750:
            raise ValueError("Wrong inference timeline")
        for name in (*ARMS,"relative_ns","actuator_v2_input_clipped","residual_v2_input_clipped"):
            np.testing.assert_allclose([float(r[name]) for r in rows],expected[name],rtol=0,atol=1e-10)


def package(root,out):
    if out.exists() or out.with_suffix(".zip.sha256").exists():
        raise FileExistsError("Use a fresh archive name")
    files = {k:v.read_bytes() for k,v in inventory(root).items()}
    files.update({"tools/__init__.py":b"", "README.md":README.encode("utf-8")})
    files["SHA256SUMS"] = "".join(f"{hashlib.sha256(v).hexdigest()}  {k}\n"
                                 for k,v in sorted(files.items())).encode("ascii")
    out.parent.mkdir(exist_ok=True,parents=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        archive = Path(tmp)/"actuators.zip"
        with ZipFile(archive,"x",compression=ZIP_DEFLATED) as z:
            for k,v in files.items():
                z.writestr(k,v)
        with ZipFile(archive) as z:
            if set(z.namelist())!=set(files) or z.testzip() is not None:
                raise ValueError("Corrupt inventory")
            z.extractall(Path(tmp)/"verify")
        check_extracted(Path(tmp)/"verify",root)
        digest = sha(archive)
        archive.rename(out)
        with out.with_suffix(".zip.sha256").open("x",encoding="ascii",newline="\n") as f:
            f.write(f"{digest}  {out.name}\n")
    print(len(files),digest,flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=ROOT/"runs/g1_sysid")
    p.add_argument("--out",type=Path)
    args = p.parse_args()
    package(args.root,args.out or args.root/"G1-ServoLab.zip")
