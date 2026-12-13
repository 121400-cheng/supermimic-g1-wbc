"""Native holdout replays with same-history actor checks and switch-only counterfactuals."""
from __future__ import annotations

import argparse
import copy
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np
import torch

from cpp_deploy.run_sil import TRACE
from loco4d_policy import gap_route, load_perceptive_state
from tools.archive_stride import MATRIX
from tools.eval_stride import check, matrix, old, require, sha
from tools.verify_actor_traces import _history, _predict


def branch_metrics(scan, reference, expert, routed, recorded, scale):
    """Hold observation and previous action fixed. Only the selected branch differs."""
    if (scan.ndim != 2 or scan.shape[1] != 63 or not len(scan) or scale.shape != (29,)
        or any(x.shape != (len(scan),29) for x in (reference,expert,routed,recorded))
        or not all(np.isfinite(x).all() for x in (scan,reference,expert,routed,recorded,scale))):
        raise ValueError("Invalid replay measurements")
    selected = gap_route(torch.from_numpy(scan.copy())).numpy().ravel()
    # Independent majority test along the lateral dimension. Median handles edge outliers.
    profile = np.median(scan.reshape(-1,7,9)[:,1:6],axis=1)
    if not np.array_equal(selected,(profile.min(1) < -.38) & (profile.max(1) > -.18)):
        raise ValueError("Inconsistent routing on a policy frame")
    changes = np.flatnonzero(selected[1:] != selected[:-1])+1
    expected = np.where(selected[:,None],expert,reference)
    errors = np.abs(routed-recorded)
    effect = np.abs((expert-reference)*scale).max(1)
    step = np.abs(np.diff(recorded,axis=0)*scale).max(1)
    result = dict(frames=len(scan), active=int(selected.sum()), switches=len(changes),
                  max_actor_error=float(errors.max()), max_selected_error=float(np.abs(expected-routed).max()),
                  max_target_error_rad=float((errors*np.abs(scale)).max()),
                  max_step_rad=float(step.max(initial=0.)),
                  transitions=[dict(tick=10*int(i), to_gap=bool(selected[i]),
                                    branch_delta_rad=float(effect[i]), step_rad=float(step[i-1]))
                               for i in changes])
    if max(result["max_actor_error"],result["max_selected_error"],result["max_target_error_rad"])>1.e-4:
        raise ValueError(f"Action mismatch: {result}")
    return result


def capture(root, build, info, row):
    folder = root/"eval"
    name = row["actor"]
    meta, policy = folder/name/"meta.txt", folder/info["relative_path"]
    check(policy, info["sha256"])
    check(meta, info["meta_sha256"])
    config = dict(line.split("=",1) for line in meta.read_text().splitlines() if "=" in line)
    with tempfile.TemporaryDirectory() as tmp:
        csv, trace, servo = [Path(tmp)/p for p in ("log.csv","trace.bin","servo.json")]
        command = [build/"g1_cpp_sim", folder/(row["course"]+".mjb"), policy, meta,
                   str(row["duration_s"]), str(row["speed_cm_s"]/100),"0","0","0.73", csv,
                   *row["flags"],"--servo-report",servo,"--trace",trace]
        output = subprocess.run(command, check=True, text=True, capture_output=True)
        check(csv,row["csv_sha256"])
        check(servo,row["servo_sha256"])
        require(output.stdout.strip()==row["cpp"] and trace.stat().st_size==row["ticks"]*TRACE.itemsize,
                "Replay provenance or length differs")
        frames = np.fromfile(trace,dtype=TRACE)
        digest = sha(trace)
    require(np.array_equal(frames["now_us"],np.arange(len(frames))*2000), "Nonuniform trace")
    default, scale = [np.fromstring(config[k],sep=",",dtype=np.float32) for k in ("default_joint_pos","action_scale")]
    return frames, default, scale, digest


def actors(root, checkpoints, name):
    from perceptive_wbc import PerceptiveResidualLoco4DActor as Policy, build_base_flagship_actor
    warm = build_base_flagship_actor(checkpoints/"unified_flagship_g1","cpu").eval()
    actor = Policy(warm)
    path = root/"train"/name/"actor_perceptive.pt"
    manifest = json.loads((root/"models"/name/"manifest.json").read_bytes())["models"]["perceptive"]
    check(path,manifest["checkpoint_sha256"])
    check(root/"models"/name/"perceptive.onnx",manifest["sha256"])
    state = torch.load(path,map_location="cpu",weights_only=True)
    load_perceptive_state(actor,state)
    plain = {k:v for k,v in state.items() if not k.startswith("fallback.")}
    expert = Policy(copy.deepcopy(warm))
    expert.load_state_dict(plain)
    reference = Policy(copy.deepcopy(warm))
    reference.load_state_dict({**plain, **actor.fallback.state_dict()})
    return reference.eval(),expert.eval(),actor.eval()


def summarize(rows):
    changes = [t for r in rows for t in r["transitions"]]
    result = dict(episodes=len(rows),frames=sum(r["frames"] for r in rows),
                  nongap_frames=sum(r["frames"] for r in rows if r["scene"]!="gap"),
                  nongap_active=sum(r["active"] for r in rows if r["scene"]!="gap"),
                  gap_active=sum(r["active"] for r in rows if r["scene"]=="gap"),
                  switches=len(changes))
    for key in ("max_actor_error","max_selected_error","max_target_error_rad","max_step_rad"):
        result[key] = max(r[key] for r in rows)
    for key in ("branch_delta_rad","step_rad"):
        values = [c[key] for c in changes]
        result[key] = dict(zip(("median","p95","max"),np.percentile(values,[50,95,100]).tolist())) if values else None
    return result


def run(root,build,checkpoints,jobs):
    torch.set_num_threads(1)
    folder = root/"eval"
    for k,h in old.PINNED.items():
        check(build/k,h)
    check(folder/"matrix.json",MATRIX)
    scenes = json.loads((folder/"matrix.json").read_bytes())["scenes"]
    cases = {c["case"]:c for c in matrix() if c["split"]=="holdout"}
    data = folder/"summary.json"
    digest = sha(data)
    report = json.loads(data.read_bytes())
    rows = []
    groups = {}
    for case in cases.values():
        check(folder/(case["course"]+".mjb"),scenes[case["course"]]["sha256"])
    for tag in ("route_s1","route_s2","plan_s1","plan_s2"):
        info = report["models"][tag]
        check(root/"models"/tag/"perceptive.onnx",info["sha256"])
        batch = [r for r in report["episodes"] if r["actor"]==tag and r["case"] in cases]
        require({r["case"] for r in batch}==set(cases) and len(batch)==len(cases),"Missing holdout case")
        modules = actors(root,checkpoints,tag)
        with ThreadPoolExecutor(max_workers=jobs) as pool:
            traces = pool.map(lambda r:capture(root,build,info,r),batch)
            for row,(frames,default,scale,h) in zip(batch,traces,strict=True):
                require(all(row[k]==v for k,v in cases[row["case"]].items()),"Changed case settings")
                hist = _history(frames,frames["raw_action"],default)
                decisions = frames[::10]
                actions = [_predict(actor,hist,decisions) for actor in modules]
                metrics = branch_metrics(decisions["scan"],*actions,decisions["raw_action"],scale)
                rows.append(dict(actor=tag,case=row["case"],scene=row["scene"],trace_sha256=h,**metrics))
        groups[tag] = summarize(rows[-len(batch):])
        print(tag,groups[tag],flush=True)
    check(data,digest)
    return dict(schema=1,matrix_sha256=MATRIX,summary_sha256=digest,groups=groups,overall=summarize(rows),episodes=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint-root",type=Path,required=True)
    parser.add_argument("--root",type=Path,default=Path("runs/g1_stride"))
    parser.add_argument("--build-dir",type=Path,default=Path("/tmp/g1_servo_sil"))
    parser.add_argument("--jobs",type=int,choices=(1,2,3),default=2)
    parser.add_argument("--out",type=Path,default=Path("review/g1-stride/switches.json"))
    args = parser.parse_args()
    result = run(args.root,args.build_dir,args.checkpoint_root,args.jobs)
    args.out.parent.mkdir(exist_ok=True,parents=True)
    args.out.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf-8")
