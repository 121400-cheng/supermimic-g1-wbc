"""Reapply actual C++ pose logs to both GPU courses. Compare scan and contact semantics."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np
import torch

from cpp_deploy.run_sil import TRACE
from foothold_training import WIDTHS, SLOTS, loads
from perception_training import CausalScan, valid_rays
from tools.eval_foothold import PINNED, SOURCE_SHA, SOURCE
from tools.eval_ascent import check


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def native(build, width, folder):
    import mujoco as mj
    from mujoco_deploy_utils import build_deploy_scene

    check(SOURCE/"summary.json", SOURCE_SHA)
    actor = json.loads((SOURCE/"summary.json").read_bytes())["models"]["robust_s1"]
    policy, meta = SOURCE/actor["relative_path"], SOURCE/"robust_s1/meta.txt"
    check(policy,actor["sha256"])
    check(meta,actor["meta_sha256"])
    for k,h in PINNED.items():
        check(build/k,h)
    scene, log, trace, path = (folder/k for k in ("gap.mjb", "trial.csv", "scan.bin", "pose.bin"))
    mj.mj_saveModel(build_deploy_scene("gap_28cm", width), str(scene), None)
    subprocess.run([build/"g1_cpp_sim", scene, policy, meta, "7", ".8", "0", "0", ".73", log,
                    "--imu-heading", "--feedback", "--masked-scan", "--pose-log", path,
                    "--trace", trace], check=True)
    frames = np.fromfile(trace, dtype=TRACE)
    q = np.fromfile(path, dtype="<f8").reshape(-1,37)
    if (not len(frames) or len(q) != len(frames)+1 or not np.isfinite(q).all() or
            not np.allclose(q[:,0],np.arange(len(q))*.002,atol=1e-8,rtol=0) or
            not np.array_equal(frames["scan_timestamp_us"][::10],np.arange(0,len(frames),10)*2000)):
        raise ValueError("Unmatched pose and scan clock")
    return (q[:-1,1:],frames["scan"][::10].copy(),
            dict(width_m=width, model=actor["sha256"], csv=sha(log), pose=sha(path), trace=sha(trace)))


def oracle(m, poses, origin):
    """Independent native sensor vs mj_contactForce on an identical fixed state and model."""
    import mujoco as mj
    d = mj.MjData(m)
    feet = ["left_ankle_roll_link", "right_ankle_roll_link"]
    bodies = [m.body("robot/"+s).id for s in feet]
    ground = m.body("terrain").id
    sensor, ref = [], []
    for q in poses:
        d.qpos[:] = q
        d.qpos[:3] += origin
        d.ctrl[:] = d.qpos[6+m.actuator_trnid[:,0]]
        mj.mj_forward(m,d)
        normal, wall, moment = np.zeros(2), np.zeros(2, bool), np.zeros(2)
        for i,c in enumerate(d.contact):
            if c.efc_address < 0:
                continue
            pair = m.geom_bodyid[c.geom].tolist()
            if ground not in pair:
                continue
            slot = 1-pair.index(ground)
            if pair[slot] not in bodies:
                continue
            foot = bodies.index(pair[slot])
            f = np.empty(6)
            mj.mj_contactForce(m,d,i,f)
            if f[0] <= 0:
                continue
            nx, _, nz = c.frame[:3]*(1 if slot == 1 else -1)
            if abs(nx) > np.sqrt(.5):
                wall[foot] = True
            if nz > np.sqrt(.5) and c.pos[2] > origin[2]-.05:
                normal[foot] += nz*f[0]
                moment[foot] += (c.pos[0]-origin[0])*nz*f[0]
        ref.append(np.stack([wall, normal, moment/normal.clip(min=1e-6)]))
        slots = []
        for side in feet:
            def field(key):
                return d.sensor(f"foot_patches_{side}_{key}").data.reshape(SLOTS,-1)
            slots.append(np.column_stack((field("force")[:,0],field("normal")[:,[0,2]],
                                          field("pos")[:,[0,2]],field("found"))))
        sensor.append(slots)
    samples = torch.as_tensor(np.stack(sensor))[:,None]
    if samples[...,5].max() > SLOTS:
        raise ValueError("Truncated native contacts")
    obs = np.stack([t[:,0].numpy() for t in loads(samples,torch.as_tensor(origin[None]))],axis=1)
    ref = np.stack(ref)
    diff = np.abs(obs-ref).max(axis=(0,2))
    result = dict(poses=len(poses),wall_feet=int(ref[:,0].sum()),loaded_feet=int((ref[:,1]>=20).sum()),
                  max_error=dict(zip(("wall","normal_n","support_m"),diff.tolist())))
    if not np.all(diff < [1e-8,1e-5,1e-6]):
        raise ValueError(f"Native contact mismatch: {result}")
    return result


def raycast(env, row, q):
    from perceptive_wbc import distances_to_height_scan
    step = env.num_envs
    frames = []
    for i in range(0,len(q),step):
        batch = torch.as_tensor(q[i:i+step],device=env.device,dtype=torch.float32)
        data = env.sim.data
        data.qpos[:len(batch)] = batch
        data.qpos[:len(batch),:3] += env.scene.terrain.terrain_origins[row,4]
        data.qvel[:].zero_()
        env.sim.forward()
        env.sim.sense()
        frames.append(env.scene["height_scan"].data.distances[:len(batch)].cpu().clone())
    raw = torch.cat(frames)
    valid = valid_rays(raw)
    hist = CausalScan(1,"cpu")
    filtered = torch.cat([hist.push(h[None],ok[None]) for h,ok in zip(distances_to_height_scan(raw),valid)])
    return filtered.numpy(),valid.numpy()


def sample_history(env):
    """Verify all ten frames against post-step sensor views, including a partial reset."""
    env.reset()
    sensor = env.scene["foot_patches"]
    live = []
    active = 0
    for i in range(9):
        if i == 7:
            env.reset(env_ids=torch.arange(0,env.num_envs,3,device=env.device))
        env.action_manager.process_action(torch.full_like(env.sim.data.qpos[:,7:],.05*(-1)**i))
        for _ in range(10):
            env.action_manager.apply_action()
            env.scene.write_data_to_sim()
            env.sim.step()
            env.scene.update(dt=.002)
            live.append(sensor.data.force[...,0].clone())
        got = sensor.take()
        measured = torch.stack(live,dim=1).reshape(*got.shape[:-1])
        torch.testing.assert_close(got[...,0],measured,rtol=0,atol=0)
        active += int((measured > 0).sum())
        live.clear()
    if not active:
        raise RuntimeError("No contact forces observed")
    return dict(samples=env.num_envs*90, positive_slots=active)


@torch.no_grad()
def run(build):
    from perceptive_wbc import create_perceptive_terrain_env
    paths = []
    for w in WIDTHS:
        with tempfile.TemporaryDirectory() as tmp:
            paths.append(native(build,w,Path(tmp)))
    report = dict(schema=1, sources={str(k):sha(k) for k in map(Path,
        ("ascent_training.py","perceptive_wbc.py","foothold_training.py","tools/check_foothold.py"))})
    for key in ("legacy", "study", "isolated"):
        new = key != "legacy"
        env = create_perceptive_terrain_env("",64,"cuda:0",seed=10301,foot_contacts=True,
                                            straight=True,strict_solver=True,transport="tick",foothold=new,
                                            isolate_decks=key=="isolated")
        try:
            env.reset()
            # Fixed grid at level pelvis. All rays crossing the first void have known labels.
            q = np.tile(env.sim.data.qpos[0].cpu().numpy(), (16,1))
            q[:,:3] = np.column_stack([np.linspace(.01,1.51,16),np.zeros(16),np.full(16,.73)])
            q[:,3:7] = [1,0,0,0]
            x = q[:,0,None] + np.tile(np.linspace(-.30,1.10,9),7)[None]
            over = (x>1.10)&(x<1.28)
            scan, valid = raycast(env,0,q)
            if (not valid[~over].all() or (valid[over] != new).any() or
                    not np.all((scan[over] < -.35) == new)):
                raise ValueError("Unexpected void/dropout semantics")
            report[key] = dict(probe_rays=int(x.size),over_gap=int(over.sum()),missing=int((~valid).sum()),
                               gap_retained=int((scan[over]<-.35).sum()))
            if not new:
                continue
            report[key]["history"] = sample_history(env)
            report[key]["cpp_replay"] = []
            for row,(poses,expected,info) in enumerate(paths):
                info = info.copy()
                scan, valid = raycast(env,row,poses[::10])
                diff = np.abs(scan-expected)
                info.update(frames=len(scan),rays=scan.size,missing=int((~valid).sum()),
                            max_error_m=float(diff.max()),above_1mm=int((diff>.001).sum()),
                            deep_rays=int((expected<-.35).sum()))
                origin = env.scene.terrain.terrain_origins[row,4].cpu().numpy()
                info["contacts"] = oracle(env.sim.mj_model,poses[::3],origin)
                report[key]["cpp_replay"].append(info)
                if not info["deep_rays"] or (key=="isolated" and (info["above_1mm"] or info["missing"])):
                    raise ValueError(f"Unmatched training vs SIL scans: {info}")
        finally:
            env.close()
    if not any(k["contacts"]["wall_feet"] for k in report["isolated"]["cpp_replay"]):
        raise RuntimeError("Contact replay did not exercise wall classification")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build-dir",type=Path,default=Path("/tmp/g1_servo_sil"))
    parser.add_argument("--output",type=Path,default=Path("review/g1-foothold/parity.json"))
    args = parser.parse_args()
    result = run(args.build_dir)
    print(result)
    args.output.parent.mkdir(exist_ok=True,parents=True)
    args.output.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf-8")
