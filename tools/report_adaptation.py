"""Matched descriptive results from the six-policy adaptation experiment."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path

from tools.archive_adaptation import MATRIX
from tools.eval_adaptation import aggregate, groups, require, sha

ARMS = ("base", "control", "robust")
SEEDS = ("s1", "s2")


def stage(r):
    """Assign mutually exclusive failure locations, never a physical cause."""
    if r["passed"]:
        return "pass"
    if r["stop"]:
        return "stop"
    if r["scene"] == "stairs":
        if not r["both_first"]:
            return "no_bilateral_first"
        return "after_summit" if r["both_summit"] else "between_first_and_summit"
    if r["scene"] == "gap":
        if r["pit"]:
            return "pit_and_wall" if r["wall"] else "pit"
        if r["wall"]:
            return "wall"
    return "other"


def compare(rows):
    """Match on the same ancestor and exact case. Exclude wait from main estimates."""
    strata = {}
    for r in rows:
        arm, seed = r["actor"].split("_")
        require(arm in ARMS and seed in SEEDS, "Unknown actor")
        for group in groups(r):
            bucket = strata.setdefault(group, {}).setdefault((seed, r["case"]), {})
            require(arm not in bucket, "Duplicate observation")
            bucket[arm] = r
    report = {}
    for group, matched in strata.items():
        require(all(set(v) == set(ARMS) for v in matched.values()), "Missing counterpart")
        g = report[group] = dict(n=len(matched))
        for arm in ARMS:
            part = [v[arm] for v in matched.values()]
            g[arm] = {key: sum(int(r[key]) for r in part) for key in
                      ("passed", "fall", "stop", "drop", "both_first", "both_summit", "wall", "pit", "clean_pass")
                      if all(key in r for r in part)}
            g[arm]["outcomes"] = dict(Counter(stage(r) for r in part))
        for arm, ref in (("robust", "control"), ("robust", "base"), ("control", "base")):
            pair = g[arm+"_vs_"+ref] = {}
            for key in ("passed", "fall", "clean_pass"):
                if key not in g[arm]:
                    continue
                d = {k: int(v[arm][key])-int(v[ref][key]) for k,v in matched.items()}
                pair[key] = dict(added=sum(x>0 for x in d.values()), removed=sum(x<0 for x in d.values()),
                                 by_seed={s:sum(x for (seed,_),x in d.items() if seed == s) for s in SEEDS})
    return report


def main(root, out):
    raw = root/"eval"
    check = json.loads((out/"recheck.json").read_bytes())
    require(check["summary_sha256"] == sha(raw/"summary.json") and check["episodes"] == 312,
            "Run tools.recheck_adaptation --full first")
    doc = json.loads((raw/"summary.json").read_bytes())
    cases = json.loads((raw/"matrix.json").read_bytes())["protocol"]["cases"]
    rows = doc["episodes"]
    require(doc["matrix_sha256"] == sha(raw/"matrix.json") == MATRIX and len(rows)==312 and doc["complete"]
            and aggregate(rows, cases) == (doc["stats"], doc["paired"]), "Changed evaluation")
    stats = compare(rows)
    per_model = {}
    for name, model in doc["models"].items():
        info = per_model[name] = {"onnx_sha256": model["sha256"],
            "passed": {g: doc["stats"][name][g]["passed"] for g in stats}}
        if not name.startswith("base_"):
            folder = root/"train"/name
            servo = json.loads((folder/"servo.json").read_bytes())
            info["profile_samples"] = dict(zip(servo["profiles"], servo["counts"], strict=True))
            info["maxima"] = servo["maxima"]
            info["actor_vs_ort_max_abs"] = max(c["perceptive"]["actor_vs_ort_max_abs"] for c in
                json.loads((root/"models"/name/"manifest.json").read_bytes())["checks"])
    evidence = dict(schema=1, matrix_sha256=MATRIX, audit=check, models=per_model, matched=stats,
                    sources={p.as_posix(): sha(p) for p in map(Path, ("perceptive_wbc.py", "deployment_timing.py",
                              "servo_training.py", "tools/train_adaptation.sh", "tools/check_servo_training.py",
                              "tools/eval_adaptation.py", "tools/recheck_adaptation.py", "tools/report_adaptation.py"))})
    (out/"summary.json").write_text(json.dumps(evidence, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    columns = ("actor","case","scene","profile","passed","fall","stop","drop","ticks","both_first",
               "both_summit","wall","pit","clean_pass","end_x_m","max_lateral_m","csv_sha256","servo_sha256")
    with (out/"scores.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow([*columns, "outcome", "play_held", "friction_active", "dissipation_j"])
        for r in sorted(rows, key=lambda x: (x["case"], x["actor"])):
            writer.writerow([*(r.get(k) for k in columns), stage(r),
                             *(r["servo"][k] for k in ("play_held", "friction_active", "dissipation_j"))])
    print(stats["main"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("runs/g1_adaptation"))
    parser.add_argument("--out", type=Path, default=Path("review/g1-adaptation"))
    args = parser.parse_args()
    main(args.root, args.out)
