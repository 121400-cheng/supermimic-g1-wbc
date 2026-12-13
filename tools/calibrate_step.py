"""Choose shared lift then reach amplitudes on old fixed-profile regressions only."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import tempfile

import torch

from tools.eval_ascent import metadata
from tools.eval_stride import command_score, matrix, old
from tools.export_step import export
from tools.report_stride import wall_ms
from tools.step_data import MATRIX, SUMMARY, check, sha
from tools.train_step import SEEDS, write_json

LIFTS = (.045,.085,.125)
REACHES = (.018,.040,.065)


def cases():
    return [c for c in matrix() if (c["split"],c["scene"],c["profile"])==("regression","gap","fixed")]


def totals(rows):
    if len(rows)!=16 or {(r["seed"],r["case"]) for r in rows}!={(s,c["case"]) for s in SEEDS for c in cases()}:
        raise ValueError("Unpaired calibration")
    return dict(passed=sum(r["passed"] for r in rows),clean_pass=sum(r["clean_pass"] for r in rows),
                fall=sum(r["fall"] for r in rows),
                wall_ms_on_pass=sum(r["wall_ms"] for r in rows if r["passed"]))


def rank(trial):
    t = trial["totals"]
    return (t["clean_pass"],t["passed"],-t["fall"],-t["wall_ms_on_pass"],-trial["gain"])


def compact(seed,r,folder):
    return dict(seed=seed,case=r["case"],passed=r["passed"],fall=r["fall"],clean_pass=r["clean_pass"],
                wall_ms=wall_ms(folder,r),csv_sha256=r["csv_sha256"],servo_sha256=r["servo_sha256"])


def run(root,prior,checkpoints,build,review,jobs):
    if (root/"gains.json").exists():
        raise FileExistsError("Gains already frozen")
    check(prior/"matrix.json",MATRIX)
    check(prior/"summary.json",SUMMARY)
    for name,digest in old.PINNED.items():
        check(build/name,digest)
    scenes = json.loads((prior/"matrix.json").read_bytes())["scenes"]
    for c in cases():
        check(prior/(c["course"]+".mjb"),scenes[c["course"]]["sha256"])
    ref = [compact(r["actor"][-2:],r,prior) for r in json.loads((prior/"summary.json").read_bytes())["episodes"]
           if r["case"] in {c["case"] for c in cases()} and r["actor"].startswith("default_")]
    report = dict(matrix_sha256=MATRIX,profile="fixed",split="regression",base=totals(ref),
                  selection="max (clean_pass, passed, -fall, -wall_ms_on_pass, -gain) pooled over s1+s2")
    print("base",report["base"],flush=True)
    with tempfile.TemporaryDirectory() as tmp, ThreadPoolExecutor(max_workers=jobs) as pool:
        folder = Path(tmp)

        def evaluate(stage,gain,lift,reach):
            rows = []
            exports = {}
            for seed in SEEDS:
                name = f"{stage}_{int(1000*gain)}_{seed}"
                path = folder/name
                exports[seed] = export(root,checkpoints,name,path,seed,lift,reach)
                model = path/"perceptive.onnx"
                meta = path/"meta.txt"
                meta.write_bytes(metadata(model))

                def case_run(c):
                    log = path/(c["case"]+".csv")
                    servo = log.with_suffix(".servo.json")
                    cpp = old.simulate(build,prior,model,meta,c,log,servo)
                    row = command_score(old.measure(name,c,log,servo,scenes,{},cpp,verify=False))
                    return compact(seed,row,folder)

                rows.extend(pool.map(case_run,cases()))
            print(stage,gain,totals(rows),flush=True)
            return dict(gain=gain,totals=totals(rows),exports=exports,rows=rows)

        report["lift"] = [evaluate("lift",g,g,0.) for g in LIFTS]
        lift = max(report["lift"],key=rank)["gain"]
        report["reach"] = [evaluate("reach",g,lift,g) for g in REACHES]
        reach = max(report["reach"],key=rank)["gain"]
    write_json(review/"calibration.json",report)
    write_json(root/"gains.json",dict(lift_gain=lift,reach_gain=reach,
               predictors={s:sha(root/"train"/s/"phase.pt") for s in SEEDS},
               calibration_sha256=sha(review/"calibration.json")))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=Path("runs/g1_step"))
    p.add_argument("--prior",type=Path,default=Path("runs/g1_stride/eval"))
    p.add_argument("--review",type=Path,default=Path("review/g1-step"))
    p.add_argument("--build-dir",type=Path,default=Path("/tmp/g1_servo_sil"))
    p.add_argument("--checkpoint-root",type=Path,required=True)
    p.add_argument("--jobs",type=int,choices=(1,2,3),default=3)
    args = p.parse_args()
    torch.set_num_threads(1)
    run(args.root,args.prior,args.checkpoint_root,args.build_dir,args.review,args.jobs)
