"""Render an offline, 5 × 2 × 7 paired Confluence lead sweep."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve()
REPORT = HERE.parents[1] / "review/g1-confluence"
TEMPLATE = HERE.with_suffix(".html")
ARMS = [f"cf{rx}{n}" for rx in "LR" for n in range(7)]


def require(ok, message):
    if not ok:
        raise ValueError(message)


def matrix(doc):
    p = doc["protocol"]
    require(
        p["suite"] == "sweep"
        and p["arms"] == ARMS
        and len(p["pairs"]) == 5
        and len(doc["rows"]) == 70,
        "Invalid sweep",
    )
    fields = "passed clean_pass fall stop wall ticks above950 end_x_m".split()
    groups = []
    for name, seed in p["pairs"]:
        c = p["cases"][name]
        items = {}
        clock = None
        for r in doc["rows"]:
            arm, tag = r["actor"].rsplit("_", 1)
            if (r["case"], tag) != (name, seed):
                continue
            require(arm in ARMS and arm not in items, "Duplicate or invalid arm")
            preview = r["preview"]
            q = r["requests"][0]
            require(
                q["lead"] == preview["cfLead"] == int(arm[-1])
                and preview["cfActive"]
                and all(x["lead"] == 6 for x in r["requests"][1:]),
                "Incorrect lead",
            )
            require(
                r["events"][0]["tick"] == q["tick"] + 3
                and r["events"][0]["age"] == 6
                and q["drop"] == r["events"][0]["reason"],
                "Invalid admission time",
            )
            same = (q["tick"], q["ack"], q["side"], q["eta"], preview["cfSignature"])
            if clock is None:
                clock = same
            require(clock == same, "Mismatched controller inputs")
            valid = bool(preview["alternatevalid"])
            require(not r["clean_pass"] or r["passed"], "Invalid pass label")
            row = {k: r[k] for k in fields}
            row.update(
                lead=q["lead"],
                admitted=not q["drop"],
                post=r.get("post", {}),
                support=preview["alternatesupport"] if valid else None,
                clearance=preview["alternate1clearance"] if valid else None,
            )
            items[arm] = row
        require(set(items) == set(ARMS), "Missing paired observation")
        tick, ack, side, eta, _ = clock
        groups.append(
            dict(
                name=name,
                policy=seed,
                width=c["width_mm"],
                offset=c["offset_mm"],
                speed=c["speed_cm_s"],
                seed=c["seed"],
                tick=tick,
                ack=ack,
                side=side,
                eta=eta,
                items=items,
            )
        )
    require(len({(g["name"], g["policy"]) for g in groups}) == 5, "Duplicate case")
    # Keep the matched pair together without picking any seed as a winner.
    by_seed = Counter(g["seed"] for g in groups)
    matched = Counter((g["seed"], g["offset"], g["policy"]) for g in groups)
    return sorted(
        groups,
        key=lambda r: (
            -by_seed[r["seed"]],
            -matched[r["seed"], r["offset"], r["policy"]],
            r["width"],
            r["seed"],
        ),
    )


def render(folder=REPORT):
    raw = (folder / "sweep.json").read_bytes()
    data = {
        "groups": matrix(json.loads(raw)),
        "sha256": hashlib.sha256(raw).hexdigest(),
    }
    template = TEMPLATE.read_text(encoding="utf8")
    require(template.count("__SWEEP__") == 1, "Invalid template")
    pack = json.dumps(data, allow_nan=False, separators=(",", ":")).replace(
        "<", "\\u003c"
    )
    return template.replace("__SWEEP__", pack).encode()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    page = render()
    path = REPORT / "index.html"
    if args.verify:
        require(path.read_bytes() == page, "Stale Confluence sweep")
    else:
        path.write_bytes(page)
    print(path.name, len(page), hashlib.sha256(page).hexdigest())


if __name__ == "__main__":
    main()
