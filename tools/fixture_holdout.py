"""Repeat 30 s fixture comparison on fresh seeds without relying on previous results."""
import argparse
import csv
import json
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path

from cpp_deploy.run_sil import Profile, scene_file, sha
from tools.paired_campaign import flags, score


def trials():
  for i in range(20):
    for k, name in enumerate(("blind","perceptive")):
      yield dict(pair=2*i+k, model=name, scene="flat", drive="nominal", seconds=30, vx=.75,
                 seed=70001+31*i, profile=asdict(Profile(bias=True, noise=True)),
                 gyro_z=(-.006, .006, 0.)[i % 3])


def run(root, build, out, jobs):
  out.mkdir(parents=True)
  summary = json.loads((root/"candidate/summary.json").read_bytes())
  models = root/"models"
  with tempfile.TemporaryDirectory() as tmp, ThreadPoolExecutor(max_workers=jobs) as pool:
    tmp = Path(tmp)
    scene = scene_file("flat",Profile(),tmp)
    if sha(scene)!=summary["scene_sha256"][scene.name]:
      raise ValueError("Changed scene")

    def compare(case):
      name=case["model"]
      model=models/(name+".onnx")
      meta=root/"candidate"/(name+".txt")
      if sha(model)!=summary["models"][model.name]["sha256"]:
        raise ValueError("Unexpected weights")
      result=[]
      for arm in (0,1):
        path=tmp/f"{case['pair']}_{arm}.csv"
        args=[build/"g1_cpp_sim",scene,model,meta,"30","0.75","0","0","0.73",path,
              *flags(case,arm),"--bias-gyro-z",str(case["gyro_z"])]
        subprocess.run(args,check=True,stdout=subprocess.PIPE)
        result.append(dict(pair=case["pair"],model=name,seed=case["seed"],gyro_z=case["gyro_z"],
                           fixture_mrad=2 if arm else None,**score(path,case,[])))
        path.unlink()
      return result

    rows=[r for pair in pool.map(compare,trials()) for r in pair]
  with (out/"results.csv").open("x",newline="") as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
  stats={}
  for i,key in enumerate(("off","fixture")):
    group=rows[i::2]
    stats[key]=dict(passed=sum(r["passed"] for r in group),count=len(group),
                    worst=max(r["lateral"] for r in group),mean=sum(r["lateral"] for r in group)/len(group))
  delta=[b["passed"]-a["passed"] for a,b in zip(rows[::2],rows[1::2],strict=True)]
  stats.update(gained=delta.count(1),lost=delta.count(-1))
  print(stats)
  evidence=dict(stats=stats,protocol_sha256=sha(Path(__file__)),binary_sha256=sha(build/"g1_cpp_sim"),
                models=summary["models"],inputs=sha(root/"candidate/summary.json"),results=sha(out/"results.csv"))
  (out/"summary.json").write_text(json.dumps(evidence,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
  p=argparse.ArgumentParser(description=__doc__)
  for flag in ("root","build-dir","output-dir"):
    p.add_argument("--"+flag,type=Path,required=True)
  p.add_argument("--jobs",type=int,default=4)
  args=p.parse_args()
  run(args.root,args.build_dir.resolve(),args.output_dir,args.jobs)
