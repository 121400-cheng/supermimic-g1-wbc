"""Independent checks on fixed-case scores, checkpoint lineage and paired differences."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from tools import eval_ascent as ev
from tools.export_ascent import ACTORS, PAIRS, sha

COLUMNS = ("actor", "case", "scene", "lag_ms", "height_cm", "passed", "fall", "stop",
           "both_first", "both_summit", "wall", "pit", "clean_pass", "max_lateral_m", "end_x_m", "csv_sha256")
GROUPS = ("stairs", "stairs_5cm_0ms", "stairs_5cm_16ms", "stairs_8cm_0ms", "stairs_8cm_16ms", "flat", "gap")


def read(path):
    return json.loads(path.read_bytes())


def check_trials(folder):
    matrix = read(folder/"matrix.json")
    report = read(folder/"summary.json")
    cases = {case["case"]: case for case in ev.matrix()}
    if (not report["complete"] or matrix["protocol"]["cases"] != list(cases.values())
            or report["matrix_sha256"] != sha(folder/"matrix.json")):
        raise ValueError("Incomplete or changed matrix")
    for course, scene in matrix["scenes"].items():
        ev.check(folder/(course+".mjb"), scene["sha256"])
    for row in report["episodes"]:
        trial = cases[row["case"]]
        if any(row[k] != v for k, v in trial.items()):
            raise ValueError("Per-trial parameters do not match the frozen matrix")
        path = folder/row["csv"]
        ev.check(path, row["csv_sha256"])
        result = ev.score(path, trial, matrix["scenes"][trial["course"]]["gaps_m"])
        if any(row[k] != v for k, v in result.items()):
            raise ValueError(f"Scoring mismatch for {path}")
    stats, changes = ev.aggregate(report["episodes"], list(cases.values()))
    if stats != report["stats"] or changes != report["paired_vs_initial"]:
        raise ValueError("Inconsistent matrix summary")
    return report


def paired(before, after):
    if before.keys() != after.keys() or not before:
        raise ValueError("Compare complete paired matrices only")
    result = {}
    for group in GROUPS:
        ids = [i for i in before if group in ev.groups(before[i])]
        if not ids:
            raise ValueError(f"Empty group {group}")
        gained = [i for i in ids if after[i]["passed"] and not before[i]["passed"]]
        lost = [i for i in ids if before[i]["passed"] and not after[i]["passed"]]
        result[group] = dict(n=len(ids), gained=gained, lost=lost, delta=len(gained)-len(lost),
                             new_falls=[i for i in ids if after[i]["fall"] and not before[i]["fall"]],
                             mean_max_lateral_delta_m=sum(after[i]["max_lateral_m"] - before[i]["max_lateral_m"]
                                                          for i in ids) / len(ids))
    return result


def training(root, name, model):
    base = name.removesuffix("_long")
    variant, seed = PAIRS[base]
    run = root/"train"/name
    spec = read(run/"training_scan.json")
    manifest = read(root/"models"/name/"manifest.json")
    exported = manifest["models"]["perceptive"]
    start = 0 if name == base else 64
    if (spec["iters"] != start+64 or spec["seed"] != seed or spec["ascent"] != variant
            or spec["physics_hz"] != 500 or spec["control_hz"] != 50
            or spec["start_update"] != start or spec["resume_sha256"] != (
                sha(root/"train"/base/"trainer.pt") if start else None)):
        raise ValueError(f"Inconsistent training lineage for {name}")
    records = list(map(json.loads, (run/"updates.jsonl").read_text().splitlines()))
    json.dumps(records, allow_nan=False)
    if [x["update"] for x in records] != list(range(start+1, start+65)):
        raise ValueError(f"Incomplete training updates for {name}")
    ev.check(run/"actor_perceptive.pt", exported["checkpoint_sha256"])
    ev.check(root/"models"/name/"perceptive.onnx", model["sha256"])
    errors = [r["perceptive"]["actor_vs_ort_max_abs"] for r in manifest["checks"]]
    if not (manifest["control_metadata"]["full_precision"] and exported["sha256"] == model["sha256"]
            and all(0 <= e <= manifest["max_abs_tolerance"] for e in errors)):
        raise ValueError(f"ONNX alignment failed for {name}")
    result = dict(first_update=start+1, last_update=start+64, seed=seed, variant=variant,
                  transitions=len(records)*spec["num_envs"]*spec["rollout_steps"],
                  trainer_sha256=sha(run/"trainer.pt"), resume_sha256=spec["resume_sha256"],
                  onnx_sha256=model["sha256"], actor_sha256=exported["checkpoint_sha256"],
                  actor_ort_max_abs=max(errors))
    # Counts during sampled (stochastic) GPU training are diagnostic only.
    result["training_counts"] = {k: int(sum(r[k] for r in records)) for k in
                                 ("new_foot_load", "both_first", "both_summit", "terminated", "truncated")}
    compatible = {k:v for k,v in spec.items() if k not in
                  ("resume_sha256", "seed", "init_perceptive", "ascent", "start_update", "iters")}
    return result, compatible


def audit(root):
    old = check_trials(root/"baseline")
    new = check_trials(root/"test")
    if (old["matrix_sha256"] != new["matrix_sha256"] or set(old["models"]) != {"initial","control","robust"}
            or set(new["models"]) != set(ACTORS)):
        raise ValueError("Wrong evaluation set")
    for key in ("sha256", "meta_sha256"):
        if old["models"]["initial"][key] != new["models"]["initial"][key]:
            raise ValueError("Initial policy did not reproduce")
    tables = {}
    for report in (old, new):
        for row in report["episodes"]:
            by_case = tables.setdefault(row["actor"], {})
            if row["case"] in by_case:
                if by_case[row["case"]]["csv_sha256"] != row["csv_sha256"]:
                    raise ValueError("Initial trajectories changed")
            by_case[row["case"]] = row
    runs = {}
    common = None
    for name in ACTORS[1:]:
        runs[name], spec = training(root, name, new["models"][name])
        if common is not None and common != spec:
            raise ValueError("PPO settings are not paired")
        common = spec
    summary = dict(simulation_only=True, matrix_sha256=new["matrix_sha256"], recipe=common, runs=runs,
                   total_transitions=sum(v["transitions"] for v in runs.values()),
                   total_executed=len(old["episodes"])+len(new["episodes"]),
                   distinct_trials=sum(len(v) for v in tables.values()), stats={}, contrasts={})
    for name, rows in tables.items():
        report = new if name in new["stats"] else old
        summary["stats"][name] = {g:report["stats"][name][g] for g in GROUPS}
    contrasts = [(f"control_{k}", f"ascent_{k}") for k in ("s1", "s2", "s1_long", "s2_long")]
    contrasts += [(name, name+"_long") for name in PAIRS]
    contrasts += [("initial", name) for name in ACTORS[1:]]
    for base, candidate in contrasts:
        summary["contrasts"][f"{base}_to_{candidate}"] = paired(tables[base], tables[candidate])
    return summary, [row for rows in tables.values() for row in rows.values()]


def comparison_data(summary, rows):
    data = {}
    for actor, stats in summary["stats"].items():
        stairs = stats["stairs"]
        data[actor] = dict(stats=[stairs["both_first"], stairs["passed"], stairs["fall"],
                                  round(100*stairs["mean_max_lateral_m"], 1), stats["flat"]["passed"],
                                  stats["gap"]["passed"], stats["gap"]["clean_pass"]], trials={})
    for row in rows:
        if row["scene"] == "stairs":
            key = "/".join(str(row[k]) for k in ("height_cm","lag_ms","approach_cm","speed_cm_s"))
            data[row["actor"]]["trials"][key] = [2 if row["passed"] else int(row["fall"]), row["max_lateral_m"]]
    if any(len(entry["trials"]) != 32 for entry in data.values()):
        raise ValueError("Incomplete stair comparison")
    return data


def save(out, summary, rows):
    template = Path(__file__).with_name("ascent_results.html").read_text(encoding="utf-8")
    data = json.dumps(comparison_data(summary, rows), allow_nan=False)
    out.mkdir(parents=True, exist_ok=False)
    (out/"index.html").write_text(template.replace("__RESULTS__", data), encoding="utf-8", newline="\n")
    (out/"evidence.json").write_text(json.dumps(summary, indent=2, allow_nan=False)+"\n",
                                      encoding="utf-8", newline="\n")
    with (out/"scores.csv").open("x", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS, extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("runs/g1_ascent"))
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    summary, rows = audit(args.root)
    save(args.out, summary, rows)
    print("verified", summary["distinct_trials"], "unique trials and", summary["total_transitions"], "transitions")
