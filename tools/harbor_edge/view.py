"""Build or verify the self-contained four-window contact review."""

import argparse
import csv
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE.parents[1] / "review/g1-harbor-edge"


def records(path, text):
    def parse(key, value):
        if key in text:
            return value
        if key in ("shadow", "active_diff"):
            return {"True": True, "False": False}[value]
        return float(value)

    with path.open(encoding="utf8", newline="") as f:
        return [{k: parse(k, v) for k, v in row.items()} for row in csv.DictReader(f)]


def build(folder=OUT):
    data = json.loads((folder / "summary.json").read_bytes())
    scan = records(folder / "scan.csv", {"pair", "side", "worst_joint"})
    probes = records(folder / "probes.csv", {"start", "inputs", "variant"})
    data["probes"] = [r for r in probes if r["start"] == r["inputs"] == "closed"]
    pairs = {"267-half": 4404, "262-half": 4224}
    keys = {(pair, side) for pair in pairs for side in ("normal", "child")}
    if (
        len(scan) != 160
        or len(data["windows"]) != 4
        or {(w["pair"], w["side"]) for w in data["windows"]} != keys
        or len(data["probes"]) != 7
    ):
        raise ValueError("Incomplete contact review")
    for w in data["windows"]:
        w["rows"] = [
            r for r in scan if r["pair"] == w["pair"] and r["side"] == w["side"]
        ]
        first = pairs[w["pair"]]
        if [r["pre_ms"] for r in w["rows"]] != list(range(first, first + 80, 2)):
            raise ValueError("Missing or unordered step")
        for series in ("matched", "closed"):
            values = [r[series + "_rad_s"] for r in w["rows"]]
            count = sum(v > data["limit_rad_s"] for v in values)
            if max(values) != w[series + "_peak"] or count != w[series + "_over"]:
                raise ValueError("Stale summary")
    payload = json.dumps(data, allow_nan=False, separators=(",", ":")).replace(
        "<", r"\u003c"
    )
    return (
        (HERE / "view.html")
        .read_text(encoding="utf8")
        .replace("__EDGE_DATA__", payload)
        .encode()
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--verify", action="store_true")
    dest = OUT / "index.html"
    result = build()
    if cli.parse_args().verify:
        if dest.read_bytes() != result:
            raise ValueError("Stale offline contact review")
    else:
        with dest.open("xb") as f:
            f.write(result)
