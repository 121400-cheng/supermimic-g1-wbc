"""Build a self-contained foot-trajectory inspector from the 90 unseen double-gap logs."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from tools.check_step import MATRIX
from tools.eval_step import ACTORS
from tools.foothold_phase import read_csv
from tools.step_data import check


def track(d):
    """Use post-integration 20 ms snapshots, include final partial block and every wall tick."""
    if not len(d) or not np.allclose(d["t"],(np.arange(len(d))+1)/500,atol=1e-8,rtol=0):
        raise ValueError("Unexpected sample clock")
    indices = np.minimum(np.arange(0,len(d),10)+9,len(d)-1)
    wall = np.logical_or(d["left_wall"],d["right_wall"])
    impact = []
    if wall.any():
        t = int(wall.argmax())
        impact = [round(float(d[s+"_ankle_x"][t])*1000) for s in ("left","right") if d[s+"_wall"][t]]
    samples = np.column_stack([np.rint(1000*d[k][indices]) for k in
                               ("left_ankle_x","left_sole_z","right_ankle_x","right_sole_z")])
    if not np.isfinite(samples).all():
        raise ValueError("Invalid positions")
    return dict(ticks=len(d),mm=samples.astype(int).tolist(),wall=(2*wall.cumsum()[indices]).tolist(),
                first=int(2*(wall.argmax()+1)) if wall.any() else None,impact=impact)


def build(root,review,output):
    proof = json.loads((root/"audit.json").read_bytes())
    extra = json.loads((review/"noise.json").read_bytes())
    check(root/"eval/matrix.json",MATRIX)
    check(root/"eval/summary.json",proof["summary_sha256"])
    check(root/"noise/summary.json",extra["summary_sha256"])
    if not proof["native_regenerated"] or extra["reference_summary_sha256"]!=proof["summary_sha256"]:
        raise ValueError("Incomplete verification")
    manifest = json.loads((root/"eval/matrix.json").read_bytes())
    cases = [c for c in manifest["protocol"]["cases"] if c["split"]=="holdout" and c["scene"]=="gap"]
    courses = {c["course"]:dict(speed=c["speed_cm_s"],gaps=np.rint(1000*np.array(
                  manifest["scenes"][c["course"]]["gaps_m"])).astype(int).tolist()) for c in cases}
    runs = {}
    for src in ("eval","noise"):
        for r in json.loads((root/src/"summary.json").read_bytes())["episodes"]:
            if r["scene"]!="gap" or r["split"]!="holdout":
                continue
            log = root/src/r["csv"]
            check(log,r["csv_sha256"])
            key = "|".join((r["course"],"noise" if src=="noise" else r["profile"],r["actor"]))
            item = track(read_csv(log))
            if key in runs or item["ticks"]!=r["ticks"] or bool(item["wall"][-1])!=r["wall"]:
                raise ValueError("Unexpected trial")
            runs[key] = dict(**item,passed=r["passed"],clean=r["clean_pass"],fall=r["fall"],stop=r["stop"],
                             pit=r["pit"],end=round(r["end_x_m"],2))
    expected = {"|".join((c,p,a)) for c in courses for p in ("clean","combined","noise") for a in ACTORS}
    if len(runs)!=90 or set(runs)!=expected:
        raise ValueError("Expected 30 complete triples")
    blob = json.dumps(dict(courses=courses,runs=runs,summary_sha256=proof["summary_sha256"],
                           noise_sha256=extra["summary_sha256"]),separators=(",",":"),allow_nan=False)
    page = Path(__file__).with_name("step_results.html").read_text(encoding="utf-8")
    output.write_text(page.replace("/*DATA*/null",blob.replace("<",r"\u003c")),encoding="utf-8")
    print(output,output.stat().st_size,"bytes")


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=Path("runs/g1_step"))
    p.add_argument("--review",type=Path,default=Path("review/g1-step"))
    args = p.parse_args()
    build(args.root,args.review,args.review/"index.html")
