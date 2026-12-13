"""Numerically cross-check the G1 training timing functions against the C++ plant.

Use pose rows to reconstruct velocities independently of the delayed state
trace. This oracle requires the Euler integrator and zero initial velocity.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np
import torch

from cpp_deploy.run_sil import TRACE, sha
from deployment_timing import sample_state, targets_by_tick, TICKS


def compare(q, v, trace, applied, sensor, arrival, origin, scale):
    """All arrays contain one 500 Hz rollout. Tick k reads q[k], not q[k+1]."""
    n = len(trace)
    if n == 0 or n % TICKS or len(q) != n+1 or len(v) != n+1 or len(applied) != n:
        raise ValueError("Incomplete rollout")
    k = np.arange(n)
    if not np.array_equal(trace["now_us"], k * 2000) or not np.array_equal(
            trace["timestamp_us"], (k-sensor).clip(min=0)*2000):
        raise ValueError("Wrong sensor clock")
    expected = np.where(k < arrival, 0, (k-arrival)//TICKS + 1)
    if not np.array_equal(applied, expected):
        raise ValueError("Wrong command phase")
    inputs = np.column_stack([trace["projected_gravity"],trace["imu_ang_vel"],trace["q"]-origin,trace["dq"]])
    err_state = err_yaw = 0.
    yaw = torch.zeros(1)
    joints = torch.from_numpy(origin[None])
    age = torch.tensor([sensor])
    for i in range(TICKS,n,TICKS):
        sl = slice(i-TICKS,i+1)
        sensed, wz, yaw = sample_state(q[sl, None],v[sl, None],age,yaw,joints)
        err_state = max(err_state, float(np.abs(sensed.numpy()[0] - inputs[i]).max()))
        err_yaw = max(err_yaw, float(np.abs(wz.numpy()[0] - trace["cmd"][i,2])))
    issued = trace["raw_action"][::TICKS] * scale + origin
    previous = np.vstack([origin, issued[:-1]])
    steps = targets_by_tick(torch.from_numpy(previous), torch.from_numpy(issued),
                            torch.full((len(issued),),arrival))
    latched = steps.transpose(0,1).reshape(n,29).numpy()
    ref = np.vstack([origin, trace["q_des"][::TICKS]])[expected]
    errors = dict(obs=err_state, heading=err_yaw, target=float(np.abs(ref - latched).max()))
    if not all(0 <= value <= 2e-5 for value in errors.values()):
        raise ValueError(f"Timing parity failed for {sensor},{arrival}: {errors}")
    return errors


def run(build, folder, jobs):
    import mujoco as mj
    torch.set_num_threads(1)
    info = json.loads((folder/"summary.json").read_bytes())["models"]["baseline_s1"]
    manifest = json.loads((folder/"matrix.json").read_bytes())
    model = folder / info["relative_path"]
    scene = folder/"flat.mjb"
    meta = folder/"baseline_s1/meta.txt"
    binary = build/"g1_cpp_sim"
    for path, digest in ((model,info["sha256"]), (scene,manifest["scenes"]["flat"]["sha256"]),
                         (meta,info["meta_sha256"]), (binary,manifest["protocol"]["hashes"]["g1_cpp_sim"]),
                         (build/"libg1_controller.so",manifest["protocol"]["hashes"]["libg1_controller.so"])):
        if sha(path) != digest:
            raise ValueError(f"Changed input {path}")
    m = mj.MjModel.from_binary_path(str(scene))
    fields = dict(line.split("=") for line in meta.read_text().splitlines())
    origin = np.fromstring(fields["default_joint_pos"],dtype=np.float32,sep=",")
    scale = np.fromstring(fields["action_scale"],dtype=np.float32,sep=",")
    if m.opt.integrator != mj.mjtIntegrator.mjINT_EULER or m.opt.timestep != .002:
        raise ValueError("Unexpected simulation settings")
    for i, name in enumerate(fields["joint_names"].split(",")):
        j = m.joint("robot/"+name)
        if j.qposadr[0] != 7+i or j.dofadr[0] != 6+i:
            raise ValueError("Unexpected G1 joint order")

    def episode(delays):
        sensor, arrival = delays
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)
            pose, trace, csv = output/"pose", output/"trace", output/"step.csv"
            subprocess.run([binary,scene,model,meta,"1.2",".65","0","0",".73",csv,"--imu-heading",
                            "--sensor-ms",str(sensor*2),"--actuator-ms",str(arrival*2),
                            "--trace",trace,"--pose-log",pose], stdout=subprocess.PIPE, check=True)
            frames = np.fromfile(trace,dtype=TRACE)
            raw = np.fromfile(pose,dtype="<f8").reshape(-1,37)
            q = np.ascontiguousarray(raw[:,1:])
            if len(q)!=601 or not np.allclose(raw[:,0],np.arange(601)*.002,rtol=0,atol=1e-8):
                raise ValueError("Incomplete G1 pose timeline")
            v = np.zeros((len(q),35))
            for i in range(1,len(q)):
                mj.mj_differentiatePos(m,v[i],.002,q[i-1],q[i])
            with csv.open() as f:
                keys = next(f).strip().split(",")
                applied = np.loadtxt(f,delimiter=",",usecols=keys.index("applied_seq"))
            errors = compare(torch.Tensor(q),torch.Tensor(v),frames,applied,sensor,arrival,origin,scale)
            return dict(sensor_ms=sensor*2, action_ms=arrival*2, max_abs=errors, csv_sha256=sha(csv))

    grid = [(i,j) for i in range(7) for j in range(7)] + [(0,10)]
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        rows = list(pool.map(episode,grid))
    return dict(ticks=len(rows)*600, policy_samples_after_start=len(rows)*59,
                max_abs={k:max(row["max_abs"][k] for row in rows) for k in rows[0]["max_abs"]},
                model=info["sha256"], scene=sha(scene), simulator=sha(binary), cases=rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--build-dir", type=Path, required=True)
    p.add_argument("--evaluation", type=Path, default=Path("runs/g1_alignment/eval"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--jobs", type=int, default=2)
    args = p.parse_args()
    result = run(args.build_dir, args.evaluation, args.jobs)
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(result["ticks"],result["max_abs"])
