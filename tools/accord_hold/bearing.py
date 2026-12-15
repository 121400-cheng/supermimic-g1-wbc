"""Matched transient replay of the kinematic part of the Accord bearing check."""

from __future__ import annotations
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys
import tempfile

import numpy as np

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools import accord_hold as h

OUT = Path("runs/g1_accord/hold/bearing.json")


def classify(weight, confidence, left, right):
    h.need(
        len(weight) == len(confidence) == len(left) == len(right) >= 100,
        "Short or misaligned",
    )
    real = (left >= 40) & (right >= 40)
    raw = (weight > 0.25) & (weight < 0.75) & (confidence > 0.98)
    consecutive = (
        np.convolve(raw.astype(int), np.ones(100, dtype=int))[: len(real)] == 100
    )

    def score(ok):
        return dict(
            tp=int(np.sum(ok & real)),
            fp=int(np.sum(ok & ~real)),
            tn=int(np.sum(~ok & ~real)),
            fn=int(np.sum(~ok & real)),
        )

    return dict(raw=score(raw), persistent=score(consecutive))


def study(folder, replay=True):
    panel = h.fixtures()
    saved = json.loads(h.OUT.read_bytes())
    refs = {h.base.prior.key(x): x["quiet"]["accord"] for x in saved["episodes"]}
    if replay:
        exe = h.compile_bench(folder)
        with ThreadPoolExecutor(3) as pool:
            list(
                pool.map(lambda x: h.run(exe, folder, x[2], "accord", x[1], 60), panel)
            )
    rows = []
    for n, b, r, _ in panel:
        ref = refs.pop((n, r["actor"], r["case"]))
        work = h.path(folder, r, "accord", b, 60)
        h.need(
            h.sha(work / "branch.csv") == ref["csv_sha256"]
            and h.sha(work / "audit.csv") == ref["audit_sha256"],
            "Different logs",
        )
        trip = (b + 30) // 2
        p = h.tide.read_table(
            work / "branch.csv", ("left_support_fz", "right_support_fz")
        )[trip : trip + 1500]
        a = h.tide.read_table(work / "audit.csv", ("tick", "weight", "confidence"))[
            15:1515
        ]
        h.need(
            np.array_equal(a["tick"], np.arange(trip, trip + 1500)) and len(p) == 1500,
            "Wrong clock",
        )
        rows.append(
            dict(
                cohort=n,
                actor=r["actor"],
                case=r["case"],
                **classify(
                    a["weight"],
                    a["confidence"],
                    p["left_support_fz"],
                    p["right_support_fz"],
                ),
            )
        )
    h.need(not refs and len(rows) == 8, "Coverage")
    summary = {
        k: {v: sum(r[k][v] for r in rows) for v in ("tp", "fp", "tn", "fn")}
        for k in ("raw", "persistent")
    }
    return dict(
        source_sha256=h.sha(Path(__file__)),
        hold_sha256=h.sha(h.OUT),
        summary=summary,
        rows=rows,
        protocol="Eight unique 0-3 s prefixes after the age trip. Offline kinematic proxy only, starting consecutive count at zero. No gravity, boost or detector gates. Same logged step of both support force channels >=40 N is the reference. This is not a replay of the full late handoff gate.",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--logs", type=Path)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="accord-bearing-") as tmp:
        doc = study(args.logs or Path(tmp), args.logs is None)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_bytes((json.dumps(doc, indent=2) + "\n").encode())
    print(doc["summary"], h.sha(args.out))
