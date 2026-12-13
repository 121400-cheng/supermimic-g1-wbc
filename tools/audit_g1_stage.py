"""Check frozen offline results and publish compact, local summaries without raw telemetry."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from cpp_deploy.run_sil import sha
from tools.paired_campaign import aggregate, cases, score
from tools.fetch_anchor_g1 import LOCK, SINGLE


def read(path):
  return json.loads(path.read_bytes())


def rows(path):
  with path.open(newline="",encoding="utf-8") as f:
    return list(csv.DictReader(f))


def require(ok, message):
  if not ok:
    raise ValueError(message)


def matrix(folder):
  summary = read(folder/"summary.json")
  data = rows(folder/"pairs.csv")
  plan = list(cases(500))
  require(summary["complete"] and summary["plan"] == plan, "Plan mismatch")
  require(summary["results_sha256"] == sha(folder/"pairs.csv"), "Results hash mismatch")
  require(len(data)==1000, "Missing cases")
  for i, row in enumerate(data):
    idx, arm = divmod(i,2)
    for key in ("pair","model","scene","course","vx","seed","drive","seconds"):
      require(str(plan[idx][key]) == row[key], f"Unexpected {key} for pair {idx}")
    require(int(row["treatment"])==arm, f"Wrong intervention for pair {idx}")
    for k in ("passed","clean","fall","contact","stop","pair","treatment"):
      row[k] = int(row[k])
    require(row["clean"] == int(row["passed"] and not row["contact"]), "Invalid clean pass")
    require(not (row["passed"] and (row["fall"] or row["stop"])), "Invalid pass")
  require(aggregate(data)==summary["stats"], "Statistics mismatch")
  for i, case in enumerate(plan):
    before, after = data[i*2:i*2+2]
    if i<4 or before["passed"]>after["passed"]:
      for arm,row in enumerate((before,after)):
        csv_path = folder/f"{i:04d}_{arm}.csv"
        gaps = summary["scenes"][str(case["course"])]["gaps"]
        computed = score(csv_path,case,gaps)
        require(all(str(computed[k])==str(row[k]) for k in ("passed","clean","contact","fall","ticks","csv_sha256")),
                f"Invalid saved trial {i} arm {arm}")
  return summary


def audit(root, target):
  first, final = [matrix(root/d) for d in ("matrix","reproduced")]
  for k in ("models","scenes","ort","mujoco","protocol_sha256","results_sha256"):
    require(first[k]==final[k],f"Replication mismatch for {k}")
  require(first["protocol_sha256"]==sha(Path(__file__).with_name("paired_campaign.py")), "Protocol changed")
  for sub in ("learned","learned_final"):
    model = read(root/sub/"report.json")
    scores = root/sub/"scores.csv"
    require(model["scores_sha256"]==sha(scores) and len(rows(scores))==90, "Incomplete policy evaluation")
    require(model["models"]["initial"]["sha256"]==first["models"]["perceptive"],"Different initial policy")
    for mode, info in model["models"].items():
      require(sha(root/sub/mode/info["file"])==info["sha256"], "ONNX file changed")
    for r in rows(scores):
      stem = "_".join(r[k] for k in ("course","model","scene","profile","seed"))
      require(sha(root/sub/(stem+".csv")) == r["csv_sha256"], "Training evaluation trace changed")
  require(sha(root/"learned/scores.csv")==sha(root/"learned_final/scores.csv"), "Policy repeat diverged")
  require(read(root/"fixture_new/summary.json")["results"]==sha(root/"fixture_new/results.csv"),
          "Fixture results changed")
  trained = read(root/"fit/model.json")
  transfer = read(root/"transfer/summary.json")
  require(trained["lock_sha256"]==sha(LOCK) and transfer["source_lock_sha256"]==sha(SINGLE)
          and transfer["model_sha256"]==sha(root/"fit/model.json"), "Public data model mismatch")
  require(len(rows(root/"transfer/scores.csv"))==18 and len(rows(root/"fit/scores.csv"))==90
          and len(rows(root/"coverage.csv"))==96, "Missing public data results")
  paths = ["fit/model.json","fit/scores.csv","transfer/summary.json","transfer/scores.csv","coverage.csv",
           "reproduced/pairs.csv","learned_final/scores.csv","fixture_new/results.csv"]
  target.mkdir(parents=True)
  for path in paths:
    with (target/path.replace("/","-")).open("xb") as f:
      f.write((root/path).read_bytes())
  evidence=dict(files={name.replace("/","-"):sha(root/name) for name in paths},stats=final["stats"],
                models=final["models"],initial=first["binary"],final=final["binary"],courses=final["scenes"],
                independent_checks={"paired_log_hashes":1000, "learned_log_hashes":90},
                learned=model["stats"],fixture=read(root/"fixture_new/summary.json")["stats"])
  (target/"evidence.json").write_text(json.dumps(evidence,indent=2,allow_nan=False)+"\n",encoding="utf-8")
  print(json.dumps(evidence["independent_checks"]))


if __name__=="__main__":
  parser=argparse.ArgumentParser(description=__doc__)
  parser.add_argument("root",type=Path)
  parser.add_argument("target",type=Path)
  args=parser.parse_args()
  audit(args.root,args.target)
