"""Report matched control/replay outcomes and the last two-foot load threshold."""
import argparse
from collections import Counter
import csv
import itertools
import json
from pathlib import Path

from tools import eval_alignment, replay_waits
from tools.eval_ascent import check, dump, score
from tools.stairs import sha


def support_index(diagnosis):
    # Satisfying a later, higher threshold can also satisfy an earlier one.
    left, right = (diagnosis["load_times_s"][s] for s in ("left", "right"))
    return max((i for i,(l,r) in enumerate(zip(left, right), 1)
                if l is not None and r is not None), default=0)


def publish(raw, out):
    summary = json.loads((raw/"summary.json").read_bytes())
    results = json.loads((raw/"results.json").read_bytes())
    check(raw/"protocol.json", summary["protocol_sha256"])
    check(raw/"summary.json", results["summary_sha256"])
    check(Path(replay_waits.__file__), results["hashes"]["replay_waits.py"])
    protocol = json.loads((raw/"protocol.json").read_bytes())
    if any(results[k] != v for k,v in protocol.items()):
        raise ValueError("Inconsistent replay inputs")
    cases = {c["case"].removesuffix("_clean"): c for c in eval_alignment.matrix()
             if c["profile"]=="clean" and c["scene"]=="stairs"}
    index = {(r["actor"], r["profile"], r["case"], r["order"]): r for r in summary["episodes"]}
    expected = set(itertools.product(results["models"], replay_waits.PROFILES, cases, replay_waits.ORDERS))
    if len(index) != len(summary["episodes"]) or index.keys() != expected:
        raise ValueError("Unpaired episode")
    rows = []
    lost = Counter()
    for actor, profile in itertools.product(results["models"], replay_waits.PROFILES):
        group = [r for r in index.values() if r["actor"] == actor and r["profile"] == profile]
        stats = replay_waits.compare(group)
        if stats != results["stats"][actor][profile] or stats != summary["stats"][actor][profile]:
            raise ValueError("Changed aggregate")
        for name, case in cases.items():
            outrow = dict(model=actor, profile=profile, case=name, lost_any=int(name in stats["lost_any"]))
            for order in replay_waits.ORDERS:
                row = index[actor,profile,name,order]
                path = raw / row["csv"]
                check(path, row["sha256"])
                trial = score(path, case, [])
                if any(row[k] != trial[k] for k in ("passed", "fall", "both_first", "max_lateral_m")):
                    raise ValueError(f"Scores changed for {path}")
                diag = trial["diagnosis"]
                level = support_index(diag)
                if outrow["lost_any"] and not row["passed"]:
                    lost[level] += 1
                for key, value in (("pass",int(row["passed"])), ("fall",int(row["fall"])),
                                   ("load_threshold",level), ("first_load_s",diag["first_load_s"]),
                                   ("end_s",diag["end_s"]), ("peak_abs_y_m",trial["max_lateral_m"])):
                    outrow[f"{order}_{key}"] = value
            rows.append(outrow)
    out.mkdir(parents=True, exist_ok=True)
    with (out/"pairs.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    results.update(pairs_sha256=sha(out/"pairs.csv"), matched=len(rows),
                   sync_pass=sum(r["sync_pass"] for r in rows), lost_any=sum(r["lost_any"] for r in rows),
                   losses_by_two_foot_threshold=dict(sorted(lost.items())))
    dump(out/"results.json", results)
    print(len(rows), "matched,", results["sync_pass"], "sync passes,", results["lost_any"],
          "lost one or both,", sum(lost.values()), "lost runs by load threshold", dict(sorted(lost.items())))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=Path("runs/g1_alignment/replay"))
    parser.add_argument("--output-dir", type=Path, default=Path("review/g1-waits"))
    args = parser.parse_args()
    publish(args.raw, args.output_dir)
