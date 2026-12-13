"""Rescore the frozen double gaps at the commanded speed without changing any logs or simulation."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from cpp_deploy import gap_diagnostics, run_sil
from tools import eval_foothold as ev
from tools.eval_ascent import check, dump
from tools.servo_stress import require

MATRIX = "3b76a590e5bfeed8f5ea71590a2061a6e08afcc6f1b9401f0d918a19d50baaa9"
METRICS = ("passed", "clean_pass")


def rescore(data, case, gaps):
  """Change only the speed argument in the original completion, speed and progress test."""
  contact = gap_diagnostics.diagnose_gap(data, gaps)
  wall, pit = bool(contact["wall_contact_feet"]), bool(contact["pit_contact_feet"])
  scores = []
  for target in (None, (case["duration_s"], case["speed_cm_s"]/100)):
    result = run_sil.summarize(data, "gap", run_sil.Profile(), gaps=gaps, command=target)
    result.update(wall=wall, pit=pit, no_contact=not (wall or pit),
                  clean_pass=result["passed"] and not (wall or pit))
    scores.append(result)
  return tuple(scores)


def compare(rows):
  """Keep paired gain and loss counts separate, including offsetting changes."""
  by_actor = {}
  changed = []
  for row in rows:
    actor, case = row["actor"], row["case"]
    part = by_actor.setdefault(actor, {})
    require(case not in part, "Duplicate double-gap result")
    part[case] = row
    if row["fixed"] != row["command"]:
      changed.append(row)
  stats, pairs = {}, {}
  for actor, index in by_actor.items():
    stats[actor] = {}
    groups = {"gap": list(index)}
    for speed in (77, 80, 83):
      groups[f"v{speed}"] = [k for k, r in index.items() if r["speed_cm_s"] == speed]
    for group, keys in groups.items():
      stats[actor][group] = dict(count=len(keys), **{
        target: {m: sum(index[k][target][m] for k in keys) for m in METRICS}
        for target in ("fixed", "command")})
    if actor.startswith("contact_"):
      ref = actor.replace("contact_", "control_", 1)
      if ref in by_actor:
        control = by_actor[ref]
        require(index.keys() == control.keys(), "Unmatched double-gap cases")
        pairs[f"{actor}_vs_{ref}"] = {target: {m: dict(
          gained=sum(r[target][m] and not control[k][target][m] for k, r in index.items()),
          lost=sum(control[k][target][m] and not r[target][m] for k, r in index.items()))
          for m in METRICS} for target in ("fixed", "command")}
  return dict(gap_episodes=len(rows), changed_count=len(changed), changed=changed, stats=stats, paired=pairs)


def run(root, full=False):
  check(root/"matrix.json", MATRIX)
  doc = json.loads((root/"matrix.json").read_bytes())
  for module in (run_sil, gap_diagnostics):
    source = Path(module.__file__)
    check(source, doc["protocol"]["hashes"][source.name])
  cases = doc["protocol"]["cases"]
  require(cases == ev.matrix() and run_sil.SCENES["gap"] == (7, .80), "Changed protocol or reference speed")
  raw = (root/"summary.json").read_bytes()
  report = json.loads(raw)
  actors = set(report["models"])
  require(report["complete"] and report["matrix_sha256"] == MATRIX and actors and actors <= ev.ACTORS and
          (not full or actors == ev.ACTORS), "Missing or unknown model or incomplete summary")
  ev.audit.check_order(report["episodes"], actors, cases)
  index = {c["case"]: c for c in cases}
  rows = []
  for row in report["episodes"]:
    case = index[row["case"]]
    require(all(row[k] == v for k, v in case.items()), "Changed case metadata")
    if case["scene"] != "gap":
      continue
    actor = row["actor"]
    key = f"{actor}/{case['case']}.csv"
    require(row["csv"] == key, f"Unexpected path for {key}")
    path = root/key
    check(path, row["csv_sha256"])
    with path.open() as f:
      names = next(f).strip().split(",")
      data = np.loadtxt(f, delimiter=",", ndmin=2).view([(k, "f8") for k in names]).ravel()
    gaps = doc["scenes"][case["course"]]["gaps_m"]
    fixed, command = rescore(data, case, gaps)
    require(all(row[k] == v for k, v in fixed.items()), f"Frozen score mismatch for {key}")
    rows.append(dict(actor=actor, case=case["case"], speed_cm_s=case["speed_cm_s"],
                     mean_vx_after_1s=fixed["mean_vx_after_1s"], end_x_m=fixed["end_x_m"],
                     fixed={k: fixed[k] for k in METRICS}, command={k: command[k] for k in METRICS}))
  result = compare(rows)
  for actor in actors:
    for k in METRICS:
      require(result["stats"][actor]["gap"]["fixed"][k] == report["stats"][actor]["gap"][k],
              f"Frozen {k} count differs for {actor}")
  digest = hashlib.sha256(raw).hexdigest()
  check(root/"summary.json", digest)
  return dict(matrix_sha256=MATRIX, summary_sha256=digest, fixed_cm_s=80, **result)


if __name__ == "__main__":
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument("--root", type=Path, default=Path("runs/g1_foothold/eval"))
  p.add_argument("--full", action="store_true", help="Require all six models.")
  p.add_argument("--output", type=Path, help="Optional JSON path outside the frozen evaluation directory.")
  args = p.parse_args()
  if args.output and (args.output.resolve().is_relative_to(args.root.resolve()) or args.output.suffix != ".json"):
    p.error("Choose an external .json path")
  result = run(args.root, args.full)
  if args.output:
    args.output.parent.mkdir(exist_ok=True, parents=True)
    dump(args.output, result)
  print(json.dumps(result, allow_nan=False))
