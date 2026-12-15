"""Rebuild the offline replay data and portable ZIP from the audited project snapshots."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

FILES = ("index.html", "data.js", "comparison.gif", "demo.json", "scores.csv", "summary.json", "decision.json",
         "pulse.json", "pulse.csv", "lag.json", "fit.json", "servo.json", "targets.csv", "replay.json")
ARMS = ("base", "fusion", "plan", "servo", "lead")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def require(value, message):
    if not value:
        raise ValueError(message)


def payload(root):
    def doc(name):
        return json.loads((root/(name+".json")).read_bytes())

    def records(name):
        with (root/(name+".csv")).open(encoding="utf-8", newline="") as f:
            return list(csv.DictReader(f))

    result = doc("decision")
    for name, checksum in result["sha256"].items():
        require(name in FILES and digest((root/name).read_bytes()) == checksum, "Changed study "+name)
    proof, video, pulse, lag = (doc("summary")["audit"], doc("demo"), doc("pulse"), doc("lag"))
    require(proof["summary_sha256"] == video["summary_sha256"] == doc("replay")["summary_sha256"]
            == lag["protocol"]["summary_sha256"] and proof["native_regenerated"] and not result["promote"]
            and lag["native_regenerated"] == 80, "Inconsistent studies")
    require(video["files"]["comparison.gif"] == digest((root/"comparison.gif").read_bytes()), "Changed movie")
    require(pulse["mode"] == "mixed" and pulse["csv_sha256"] == digest((root/"pulse.csv").read_bytes())
            and pulse["replay_sha256"] == result["sha256"]["replay.json"], "Unmatched interventions")

    def key(row):
        return row["case"]+"/"+row["actor"].split("_")[1]

    panel = {}
    for r in records("scores"):
        if r["scene"] != "gap":
            continue
        arm, seed = r["actor"].split("_")
        mode = "regression" if r["split"] == "regression" else ("noise" if r["profile"] == "noise" else "primary")
        t = panel.setdefault(key(r), dict(id=key(r), mode=mode, seed=seed, profile=r["profile"],
                                          width=int(r["course"].split("_")[0][3:]), results={}))
        require(arm not in t["results"] and mode == t["mode"], "Duplicate or inconsistent trial")
        t["results"][arm] = {"pass": r["passed"] == "True", "fall": r["fall"] == "True",
                             "clean": r["clean_pass"] == "True", "wall": int(r["wall_ms"]), "x": float(r["end_x_m"])}
    require(len(panel) == 50 and all(set(t["results"]) == set(ARMS) for t in panel.values()), "Missing routes")
    signals = {}
    for r in records("pulse"):
        arm = r["actor"].split("_")[0]
        group = signals.setdefault(key(r), {})
        require(arm not in group and r["withdrawn"] == ("assist" if arm in ("lead", "servo") else "reach"),
                "Missing or repeated pulse")
        group[arm] = dict(eligible=r["eligible"] == "True", mm=float(r["before_load_mm"])
                          if r["before_load_mm"] and r["truncated"] == "False" else None)
    require({k for k, v in panel.items() if v["mode"] == "primary"} == set(signals) and
            all(set(v) == set(ARMS[1:]) for v in signals.values()), "Incomplete response panel")
    return dict(trials=sorted(panel.values(), key=lambda t: (t["width"], t["seed"], t["profile"])),
                signals=signals, lag=lag["stats"])


def encode(root):
    data = json.dumps(payload(root), separators=(",", ":"), ensure_ascii=True, allow_nan=False)
    return ("window.leadStudy="+data.replace("<", "\\u003c")+";\n").encode()


def package(root, dest):
    (root/"data.js").write_bytes(encode(root))
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".tmp")
    with ZipFile(tmp, "w") as z:
        for name in FILES:
            z.writestr(ZipInfo(name), (root/name).read_bytes(), compress_type=ZIP_DEFLATED)
    with ZipFile(tmp) as z:
        require(z.testzip() is None and z.namelist() == list(FILES), "Incomplete review")
    tmp.replace(dest)
    checksum = digest(dest.read_bytes())
    dest.with_suffix(".zip.sha256").write_bytes(f"{checksum}  {dest.name}\n".encode())
    print(dest, checksum)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--review", type=Path, default=Path("review/g1-lead"))
    p.add_argument("--output", type=Path, default=Path("runs/g1_lead/G1-Lead-Review.zip"))
    args = p.parse_args()
    package(args.review, args.output)
