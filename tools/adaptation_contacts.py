"""Localize first foot-wall contact in the main gap trials. No reclassification of passes."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path
from statistics import median

import numpy as np

from tools.eval_adaptation import require, sha
from tools.archive_adaptation import MATRIX

FIELDS = ("t", "left_wall", "right_wall", "left_ankle_x", "right_ankle_x",
          "left_sole_z", "right_sole_z", "fail_drop", "survived")


def first_wall(x, gaps):
    """One event per run. Identify the opening by ankle location, never infer the struck edge."""
    require(np.isfinite(x).all() and len(x)>0 and
            np.allclose(x[:, 0], np.arange(1,len(x)+1)*.002, rtol=0, atol=1e-8) and
            np.isin(x[:, 1:3], [0.,1.]).all(), "Invalid 500 Hz foot telemetry")
    active = x[:, 1:3].astype(bool)
    any_hit = active.any(axis=1)
    if not any_hit.any():
        return dict(site="no_wall", total_ms=0)
    i = int(any_hit.argmax())
    feet = np.flatnonzero(active[i])
    start_x = x[i, feet+3]
    near, far = np.asarray(gaps).T
    dist = np.maximum(np.maximum(near-start_x[:,None], start_x[:,None]-far), 0.)
    # Require proximity to exactly one opening for each hitting foot.
    nearby = dist < .30
    require((nearby.sum(axis=1)==1).all(), "Ambiguous wall location")
    locations = np.unique(nearby.argmax(axis=1))
    ends = np.flatnonzero(~any_hit[i:])
    return dict(site="both" if len(locations)>1 else f"gap{locations[0]+1}",
                side="both" if len(feet)>1 else ("left","right")[feet[0]],
                first_time_s=x[i,0], first_sole_min_m=float(min(x[i, feet+5])),
                first_bout_ms=2*int(ends[0] if len(ends) else len(x)-i),
                total_ms=2*int(any_hit.sum()), remaining_ms=2*(len(x)-1-i))


def main(root, out):
    doc = json.loads((root/"summary.json").read_bytes())
    require(doc["matrix_sha256"] == sha(root/"matrix.json") == MATRIX, "Wrong matrix")
    scenes = json.loads((root/"matrix.json").read_bytes())["scenes"]
    rows = []
    for r in doc["episodes"]:
        if r["scene"]!="gap" or r["profile"]=="wait":
            continue
        log = root/r["csv"]
        require(sha(log)==r["csv_sha256"], "Changed trajectory")
        with log.open() as f:
            keys = next(f).strip().split(",")
            x = np.loadtxt(f, delimiter=",", ndmin=2, usecols=[keys.index(k) for k in FIELDS])
        details = first_wall(x, scenes[r["course"]]["gaps_m"])
        require(len(x)==r["ticks"] and (details["site"]!="no_wall")==r["wall"] and
                (x[:,7]>0).any()==r["drop"] and (x[:,8]==0).any()==r["fall"], "Inconsistent labels")
        rows.append(dict(actor=r["actor"], case=r["case"], passed=r["passed"], fall=r["fall"],
                         drop=r["drop"], **details))
    by_arm = {}
    for arm in ("base", "control", "robust"):
        subset = [r for r in rows if r["actor"].startswith(arm+"_")]
        require(len(set((r["actor"],r["case"]) for r in subset)) == len(subset) == 24, "Incomplete arm")
        hits = [r for r in subset if r["total_ms"]]
        by_arm[arm] = dict(first_site=dict(Counter(r["site"] for r in subset)),
                           first_side=dict(Counter(r["side"] for r in hits)),
                           first_bout_at_least_40ms=sum(r["first_bout_ms"] >= 40 for r in hits),
                           first_bout_median_ms=median(r["first_bout_ms"] for r in hits),
                           hit_at_least_100ms_before_fall=sum(r["fall"] and r["remaining_ms"]>=100 for r in hits),
                           total_median_ms=median(r["total_ms"] for r in hits))
    out.mkdir(exist_ok=True, parents=True)
    with (out/"wall.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(max(rows, key=len)), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    result = dict(source_sha256=sha(root/"summary.json"), detail_sha256=sha(out/"wall.csv"), arms=by_arm)
    (out/"wall.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    print(by_arm)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("runs/g1_adaptation/eval"))
    parser.add_argument("--out", type=Path, default=Path("review/g1-adaptation"))
    args = parser.parse_args()
    main(args.root, args.out)
