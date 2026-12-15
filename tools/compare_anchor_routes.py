"""Compare paired route effects using only standard Python and the review files."""

import argparse
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from zipfile import ZipFile

LINKS = ("primary", "jitter", "both")
ARMS = ("short", "gate", "lite", "confirm")
SEEDS = ("s1", "s2")


def read_review(path):
    names = ("summary", "split", "replication", "trace")
    if path.is_dir():
        data = {k: (path / (k + ".json")).read_bytes() for k in names}
    else:
        with ZipFile(path) as z:
            data = {k: z.read(k + ".json") for k in names}
    s, split, check, trace = [json.loads(data[k]) for k in names]
    if (
        sha256(data["split"]).hexdigest() != check["protocol"]["split_sha256"]
        or sha256(data["replication"]).hexdigest() != trace["replication_sha256"]
        or split["matrix_sha256"] != check["protocol"]["matrix_sha256"]
        or s["audit"]["matrix_sha256"] != split["matrix_sha256"]
    ):
        raise ValueError("Inconsistent study versions")
    return (s["protocol"]["cases"], split["rows"]), (
        check["protocol"]["cases"],
        trace["rows"],
    )


def matched(cases, rows, count):
    # One route contributes equally in both cohorts, irrespective of early termination.
    selected = [c for c in cases if c["group"] in LINKS]
    lookup = {c["case"]: c for c in selected}
    routes = sorted({c["course"] for c in selected})
    if (
        len(routes) != count
        or len(lookup) != len(selected)
        or len(selected) != count * len(LINKS)
    ):
        raise ValueError("Incorrect study size")
    index = {}
    for r in rows:
        if r["case"] not in lookup:
            if r["group"] in LINKS:
                raise ValueError("Unknown trial")
            continue
        c = lookup[r["case"]]
        key = (c["course"], c["group"], r["seed"])
        if c["group"] != r["group"] or key in index:
            raise ValueError("Duplicate or mislabeled trial")
        for a in ARMS:
            v = r["arms"][a]
            if (
                any(type(v[k]) is not bool for k in ("passed", "fall", "clean_pass"))
                or (v["fall"] and v["passed"])
                or (v["clean_pass"] and not v["passed"])
            ):
                raise ValueError("Invalid outcome")
        index[key] = r["arms"]
    if set(index) != set(product(routes, LINKS, SEEDS)):
        raise ValueError("Incomplete matched design")
    return {
        route: [index[route, g, s] for g, s in product(LINKS, SEEDS)]
        for route in routes
    }


def analyze(path):
    main, fresh = read_review(path)
    original, replication = matched(*main, 5), matched(*fresh, 4)
    if original.keys() & replication.keys():
        raise ValueError("Overlapping courses")
    out = {}
    for name, cohort in [("main", original), ("replication", replication)]:

        def summarize(block):
            return {
                a: {
                    k: sum(row[a][k] for row in block)
                    for k in ("passed", "fall", "clean_pass")
                }
                for a in ARMS
            }

        per_route = {k: summarize(v) for k, v in cohort.items()}
        totals = summarize([r for v in cohort.values() for r in v])
        delta = {
            k: v["lite"]["passed"] - v["short"]["passed"] for k, v in per_route.items()
        }
        out[name] = dict(
            n=6 * len(cohort),
            by_route=per_route,
            totals=totals,
            lite_minus_short=delta,
            leave_one_route_out={k: sum(delta.values()) - v for k, v in delta.items()},
        )
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", nargs="?", type=Path, default=Path("review/g1-anchor"))
    print(json.dumps(analyze(parser.parse_args().path), indent=2))
