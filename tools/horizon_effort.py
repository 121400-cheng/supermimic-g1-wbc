"""Post-hoc gap diagnostics: clip demand and absolute mechanical work on matched pre-impact prefixes."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from statistics import median

import numpy as np

from tools import eval_horizon as ev
from tools.servo_stress import require
from tools.step_data import check, sha
from tools.train_step import write_json


def trace(folder, row):
    path = folder/row["csv"]
    check(path, row["csv_sha256"])
    fields = ("t", "peak_ratio", "saturated", "power_W", "survived", "stop", "fail_drop",
              "left_wall", "right_wall", "left_pit", "right_pit")
    with path.open(encoding="ascii") as f:
        header = next(f).strip().split(",")
        a = np.loadtxt(f, delimiter=",", usecols=[header.index(k) for k in fields], ndmin=2)
    require(len(a) == row["ticks"] and np.isfinite(a).all() and (a[:, 1:4] >= 0).all()
            and np.allclose(a[:, 0], (np.arange(len(a))+1)/500., rtol=0, atol=1e-8)
            and a[:, 1].max() == row["peak_torque_request_over_limit"]
            and np.isclose(a[:, 2].mean()/29., row["saturated_joint_fraction"], rtol=1e-8, atol=1e-12)
            and np.isin(a[:, 2], np.arange(30)).all() and np.isin(a[:, 4:], [0, 1]).all(), "Telemetry mismatch")
    return a


def intact(a):
    # The row describing the first event is excluded, even though torque was requested before integration.
    cutoff = np.flatnonzero((a[:, 4] == 0) | a[:, 5:].any(axis=1))
    return int(cutoff[0]) if len(cutoff) else len(a)


def metrics(a):
    require(len(a) > 0, "No matched interval")
    return dict(peak=float(a[:, 1].max()), saturated_ms=int(2*np.count_nonzero(a[:, 2])),
                clipped_joint_ticks=int(a[:, 2].sum()), work_j=float(a[:, 3].sum()/500.))


def pair(row, arms, ref, new):
    prefix = min(intact(ref), intact(new))
    out = dict(case=row["case"], seed=row["actor"].split("_")[1], arm=arms, prefix_ms=2*prefix,
               stratum="regression" if row["split"] == "regression" else "noise" if row.get("stress") else "primary")
    for name, a in (("lead", ref), ("candidate", new)):
        for window, part in (("full", a), ("prefix", a[:prefix])):
            out.update({f"{window}_{name}_{k}": v for k, v in metrics(part).items()})
    return out


def summarize(rows):
    def count(key):
        return sum(r[key] > 0 for r in rows)

    out = dict(n=len(rows), median_prefix_ms=median(r["prefix_ms"] for r in rows))
    for window in ("prefix", "full"):
        for arm in ("lead", "candidate"):
            key = window+"_"+arm+"_"
            out[window+"_"+arm] = dict(episodes_clipped=count(key+"saturated_ms"),
                total_saturation_ms=sum(r[key+"saturated_ms"] for r in rows),
                max_requested_ratio=max(r[key+"peak"] for r in rows))
    for metric in ("work_j", "peak", "saturated_ms"):
        diff = [r["prefix_candidate_"+metric]-r["prefix_lead_"+metric] for r in rows]
        out["paired_prefix_"+metric] = dict(higher=sum(d > 0 for d in diff), lower=sum(d < 0 for d in diff),
                                            median_delta=median(diff))
    return out


def run(folder, out):
    digest = sha(folder/"summary.json")
    doc = json.loads((folder/"summary.json").read_bytes())
    check(folder/"matrix.json", doc["matrix_sha256"])
    require(doc["complete"] and set(doc["models"]) == ev.ACTORS, "Require full evaluation")
    ev.stride.old.audit.check_order(doc["episodes"], ev.ACTORS, ev.matrix())
    cases = {}
    for row in doc["episodes"]:
        if row["scene"] == "gap":
            arm, seed = row["actor"].split("_")
            cases.setdefault((row["case"], seed), {})[arm] = row
    rows = []
    for group in cases.values():
        ref = trace(folder, group["lead"])
        for arm in ev.ROLES:
            if arm != "lead":
                row = group[arm]
                rows.append(pair(row, arm, ref, trace(folder, row)))
    require(len(rows) == 400, "Missing pairs")
    groups = {s: {k: summarize([r for r in rows if r["arm"] == k and r["stratum"] == s])
                  for k in ev.ROLES if k != "lead"} for s in ("regression", "primary", "noise")}
    check(folder/"summary.json", digest)
    with (out/"effort.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    write_json(out/"effort.json", dict(summary_sha256=digest, matrix_sha256=doc["matrix_sha256"],
               csv_sha256=sha(out/"effort.csv"), pairs=len(rows), groups=groups,
               scope="Exploratory matched comparisons with Lead. Full episodes have different lengths. "
                     "Prefix ends before either wall, pit, stop, drop or loss of survival, or at the shorter log. "
                     "Prefix length is pair-specific. No attribution of causality.",
               units="Peak is the largest pre-clip |requested torque| / joint limit. Saturation counts each 2 ms "
                     "tick with any affected joint once. Work sums absolute simulated motor power times 2 ms, "
                     "not battery consumption or thermal load."))
    print(json.dumps(groups["primary"]["horizon"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=Path("runs/g1_horizon/eval"))
    parser.add_argument("--out", type=Path, default=Path("review/g1-horizon"))
    args = parser.parse_args()
    run(args.folder, args.out)
