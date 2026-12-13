"""Review verified stride artifacts. Optional offline acceptance check for simulation experiments."""
import argparse
import hashlib
import json
from pathlib import Path


def digest(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def decide(stats, traces, stress):
    """Explicit, descriptive comparisons for this experiment, without a significance claim."""
    checks = {}
    for split in ("regression", "holdout"):
        retained = stats["nongap_"+split]
        for variant in ("route","plan"):
            checks[f"{variant}_{split}_same_nongap_logs"] = (
                retained["paired"][variant+"_vs_default"]["identical"]==retained["n"])
    checks["actor_agreement"] = (traces["overall"]["max_actor_error"] <= 1.e-4
                                  and traces["overall"]["max_selected_error"] <= 1.e-4)
    checks["nongap_inactive"] = traces["overall"]["nongap_active"] == 0
    for arm in ("route","plan"):
        for seed in ("s1","s2"):
            record = stress["stats"][arm+"_"+seed]
            checks[f"{arm}_{seed}_degraded_nongap"] = (
                record["non_gap_csv"]["degraded_vs_default"]==record["non_gap"]["count"]==3
                and record["route"]["non_gap_frames"]>0 and record["route"]["non_gap_triggers"]==0)
    performance = {}
    for split in ("regression","holdout"):
        for reference in ("default","monitor"):
            comparison = stats["gap_"+split]["paired"]["plan_vs_"+reference]
            performance[split+"_vs_"+reference] = {
                "pass_count_not_lower":comparison["passed"]["net"]>=0,
                "falls_not_higher":comparison["fall"]["net"]<=0,
                "clean_count":comparison["clean_pass"]["net"]>=(1 if split=="holdout" else 0)}
    preserved = all(checks.values())
    gain = all(all(check.values()) for check in performance.values())
    return dict(scope="offline_simulation", retention_checks=checks, performance_checks=performance,
                retained=preserved, improved=preserved and gain,
                recommendation="further_simulation" if preserved and gain else "retain_reference")


def review(folder):
    inputs = ["summary.json","scores.csv","audit.json","ablation_audit.json","switches.json","noise.json"]
    def load(file):
        return json.loads((folder/file).read_bytes())
    data, main, extra = load("summary.json"),load("audit.json"),load("ablation_audit.json")
    traces, stress = load("switches.json"),load("noise.json")
    if (data["scores_sha256"]!=digest(folder/"scores.csv") or data["audit"]!=main or data["monitor_audit"]!=extra
        or not main["native_regenerated"] or not extra["native_regenerated"]
        or (main["episodes"],extra["episodes"],stress["replay_matches"],traces["overall"]["episodes"])!=(424,106,56,56)
        or not main["matrix_sha256"]==extra["matrix_sha256"]==stress["matrix_sha256"]==traces["matrix_sha256"]
        or not main["summary_sha256"]==traces["summary_sha256"]==stress["reference_summary_sha256"]
        or stress["models"]!={name:data["models"][name]["onnx_sha256"] for name in main["actors"]}):
        raise ValueError("Different evidence versions or incomplete native validation")
    result = decide(data["stats"],traces,stress)
    result["sha256"] = {k:digest(folder/k) for k in inputs}
    (folder/"decision.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    return result


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder",type=Path,default=Path("review/g1-stride"))
    p.add_argument("--require-gain",action="store_true",help="Exit 2 if the simulation candidate misses any comparison")
    args = p.parse_args()
    result = review(args.folder)
    print(result["recommendation"])
    if args.require_gain and not result["improved"]:
        raise SystemExit(2)
