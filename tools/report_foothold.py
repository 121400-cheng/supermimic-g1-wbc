"""Combine two audited runs on the identical 39-case matrix, without pooling their seeds."""
import argparse
import csv
import json
from pathlib import Path

from tools.eval_foothold import matrix, sha, require
from tools.foothold_speed_check import MATRIX

ARMS = ("base", "control", "contact", "isolated_control", "isolated_contact")
SEEDS = ("s1","s2")
COMPARISONS = (("control","base"), ("contact","control"), ("isolated_contact","isolated_control"),
               ("isolated_contact","contact"), ("isolated_control","control"),
               ("isolated_contact","base"), ("isolated_control","base"))


def parts(row):
    yield "main"
    yield row["scene"]
    yield row["profile"]
    if row["scene"] == "gap":
        yield "gap_"+row["split"]
        yield "gap_"+row["profile"]
    if row["scene"] == "stairs":
        yield f"stairs_{row['height_cm']}cm"


def summarize(rows):
    groups = {}
    for r in rows:
        key = (r["seed_id"], r["case"])
        for part in parts(r):
            actors = groups.setdefault(part, {}).setdefault(key, {})
            require(r["arm"] not in actors, "Duplicate arm and case")
            actors[r["arm"]] = r
    summary = {}
    for name, trials in groups.items():
        require(all(set(v)==set(ARMS) for v in trials.values()), "Incomplete matched set")
        require({s for s,_ in trials}==set(SEEDS), "Incomplete seeds")
        conditions = {case for _,case in trials}
        require(len(trials)==2*len(conditions), "Unmatched cases within seeds")
        metrics = ["passed","fall","drop","stop"]
        if name.startswith("gap"):
            metrics += ["wall","pit","clean_pass"]
        if name.startswith("stairs"):
            metrics += ["both_first","both_summit"]
        part = summary[name] = dict(n=len(trials), comparisons={})
        for arm in ARMS:
            part[arm] = {k:sum(int(v[arm][k]) for v in trials.values()) for k in metrics}
        for candidate, reference in COMPARISONS:
            compare = part["comparisons"][candidate+"_vs_"+reference] = {}
            for k in metrics:
                change = {idx:int(pair[candidate][k])-int(pair[reference][k]) for idx,pair in trials.items()}
                delta = sum(change.values())
                result = compare[k] = dict(gained=sum(x==1 for x in change.values()),
                    lost=sum(x==-1 for x in change.values()), delta=delta,
                    by_seed={s:sum(x for (seed,_),x in change.items() if seed==s) for s in SEEDS})
                if name == "gap":
                    # One route spans both seeds and three transport variants.
                    by_course = {}
                    for key,pair in trials.items():
                        course = pair[reference]["course"]
                        by_course[course] = by_course.get(course,0)+change[key]
                    result["by_course"] = by_course
                    result["omit_one_course_net"] = [delta-max(by_course.values()), delta-min(by_course.values())]
        # Difference in same-seed reward effects. Report counts, never treat profiles as independent draws.
        effects = part["comparisons"]
        part["interaction"] = {}
        for k in metrics:
            study = effects["contact_vs_control"][k]
            revised = effects["isolated_contact_vs_isolated_control"][k]
            diff = part["interaction"][k] = dict(delta=revised["delta"]-study["delta"],
                by_seed={s:revised["by_seed"][s]-study["by_seed"][s] for s in SEEDS})
            if name == "gap":
                routes = {c:revised["by_course"][c]-v for c,v in study["by_course"].items()}
                diff["by_course"] = routes
                diff["omit_one_course_net"] = [diff["delta"]-max(routes.values()),diff["delta"]-min(routes.values())]
    return summary


def run(root, out):
    rows, audits, models = [], {}, {}
    for isolated in (False, True):
        folder = (root/"isolated" if isolated else root)
        raw = folder/"eval"
        audit_id = "isolated" if isolated else "study"
        audit = json.loads((out/("isolated_audit.json" if isolated else "audit.json")).read_bytes())
        report = json.loads((raw/"summary.json").read_bytes())
        expected = {f"{arm}_{seed}" for arm in (("control","contact") if isolated else ARMS[:3])
                    for seed in SEEDS}
        require(audit["native_regenerated"] and audit["summary_sha256"]==sha(raw/"summary.json")
                and report["matrix_sha256"]==MATRIX==sha(raw/"matrix.json")
                and set(audit["actors"])==set(report["models"])==expected
                and audit["episodes"]==len(report["episodes"])==39*len(expected),
                "Unverified native replay")
        audits[audit_id] = audit
        for name, info in report["models"].items():
            label = "isolated_"+name if isolated else name
            require(label not in models, "Duplicate model")
            record = models[label] = dict(onnx_sha256=info["sha256"],
                passed={k:report["stats"][name][k]["passed"] for k in ("main","gap","flat","stairs")},
                clean_pass=report["stats"][name]["gap"]["clean_pass"])
            if not label.startswith("base_"):
                train = folder/"train"/name
                require(sha(folder/"models"/name/"perceptive.onnx")==info["sha256"], "Changed ONNX export")
                config = json.loads((train/"training_scan.json").read_bytes())
                require(config["foothold"]==name.split("_")[0] and config["foothold_recipe"]==1+int(isolated)
                        and config.get("isolate_decks",False) is isolated, "Training arm mismatch")
                record["training"] = json.loads((train/"foothold.json").read_bytes())
                record["settings_sha256"] = sha(train/"training_scan.json")
                record["actor_vs_ort_max_abs"] = max(r["perceptive"]["actor_vs_ort_max_abs"] for r in
                    json.loads((folder/"models"/name/"manifest.json").read_bytes())["checks"])
        for row in report["episodes"]:
            arm,seed = row["actor"].split("_")
            rows.append(dict(row,arm="isolated_"+arm if isolated else arm,seed_id=seed))
    require({r["case"] for r in rows}=={c["case"] for c in matrix()}, "Unexpected course set")
    table = summarize(rows)
    fields = ("arm","seed_id","case","split","profile","scene","passed","clean_pass","fall","stop","drop",
              "wall","pit","both_first","both_summit","ticks","end_x_m","max_lateral_m","csv_sha256","servo_sha256")
    with (out/"scores.csv").open("w", encoding="utf-8", newline="") as f:
        data = csv.writer(f,lineterminator="\n")
        data.writerow(fields)
        for row in sorted(rows,key=lambda r:(r["case"],r["seed_id"],ARMS.index(r["arm"]))):
            data.writerow([row.get(k) for k in fields])
    manifest = dict(schema=2, matrix_sha256=MATRIX, audits=audits, models=models,
                    scores_sha256=sha(out/"scores.csv"), matched=table)
    (out/"summary.json").write_text(json.dumps(manifest,allow_nan=False,indent=2)+"\n",encoding="utf-8")
    for key in ("main","gap","gap_new","gap_regression","stairs","flat"):
        print(key, [table[key][a] for a in ARMS])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=Path("runs/g1_foothold"))
    parser.add_argument("--out",type=Path,default=Path("review/g1-foothold"))
    args = parser.parse_args()
    run(args.root,args.out)
