"""Verify the Pivot attachments and prepare a portable, network-free study."""

from __future__ import annotations

import argparse
import csv
import gzip
from hashlib import sha256
import io
import json
from pathlib import Path
import tempfile
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

FILES = (
    "summary.json",
    "scores.csv",
    "demo.json",
    "comparison.gif",
    "fast.json",
    "live.json",
    "live.csv.gz",
    "hold.json",
    "confirm.json",
)
TEXT = {"actor", "course", "scene", "case", "group", "profile"}
FLAGS = {"wall", "pit", "passed", "clean_pass", "fall", "stop"}


def records(raw):
    def parse(k, v):
        if k in TEXT or k.endswith("sha256"):
            return v
        if k in FLAGS:
            if v not in ("True", "False"):
                raise ValueError("Wrong flag")
            return v == "True"
        if not v:
            return None
        return float(v) if any(c in v for c in ".eE") else int(v)

    return [
        {k: parse(k, v) for k, v in r.items()}
        for r in csv.DictReader(io.StringIO(raw.decode()))
    ]


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(raw):
    return sha256(raw).hexdigest()


def trace(raw, hold):
    # Show the longest exposure, including both the late buildup and recovery.
    episode = max(hold["episodes"], key=lambda r: r["over_age_ns"])
    rows = [
        {k: int(v) for k, v in r.items()}
        for r in csv.DictReader(io.StringIO(gzip.decompress(raw).decode()))
        if int(r["episode"]) == episode["episode"]
    ]
    peak = max(episode["intervals"], key=lambda t: t["end_ns"] - t["begin_ns"])["tick"]
    series = []
    for i in range(max(0, peak - 45), min(len(rows), peak + 45)):
        r = rows[i]
        j = i - r["applied_age_us"] // 2000
        if r["applied_seq"] and not r["stop"] and j > 0:
            series.append(
                [
                    i,
                    r["applied_age_us"] / 1e3,
                    round((r["write"] - rows[j]["begin"]) / 1e6, 3),
                ]
            )
    return dict(episode=episode["episode"], series=series)


def render(files):
    s, fast, live, hold, demo = [
        json.loads(files[name + ".json"])
        for name in ("summary", "fast", "live", "hold", "demo")
    ]
    audit = s["audit"]
    require(
        audit["native_regenerated"]
        and audit["episodes"] == 350
        and audit["historical_matches"] == 16
        and s["meets_screen"] == all(s["gates"].values())
        and not s["promote"],
        "Missing baseline",
    )
    require(s["scores_sha256"] == digest(files["scores.csv"]), "Changed scores")
    require(
        demo["files"]["comparison.gif"] == digest(files["comparison.gif"])
        and all(demo[k] == audit[k] for k in ("summary_sha256", "matrix_sha256")),
        "Stale GIF",
    )
    require(
        live["evidence"]["live.csv.gz"]
        == hold["timing_sha256"]
        == digest(files["live.csv.gz"])
        and hold["over_age_ticks"] == live["by_arm"]["all"]["applied_at_least_60ms"],
        "Changed wall clock",
    )
    for name, expected in s["protocol"]["native"].items():
        require(
            [h for k, h in live["inputs"].items() if Path(k).name == name]
            == [expected],
            "Changed executable",
        )
    sources = s["protocol"]["sources"]
    confirm = json.loads(files["confirm.json"])
    require(
        confirm["summary_sha256"] == audit["summary_sha256"]
        and confirm["original_gate_sha256"] == sources["tools/pivot_rt/reflex.hpp"]
        and confirm["native_runs"] == 100
        and len(confirm["episodes"]) == 50
        and all(
            r["single"] == s["stats"][g]["arms"]["pivot"]
            for g, r in confirm["stats"].items()
        ),
        "Unpaired confirmation study",
    )
    require(
        fast["observer_sha256"] == sources["tools/pivot_rt/fast.hpp"]
        and fast["header_sha256"] == sources["tools/pivot_rt/fast_weights.hpp"]
        and fast["candidate"]["candidate_exact"],
        "Wrong observer",
    )
    rows = records(files["scores.csv"])
    plan = s["protocol"]
    arms = plan["arms"]
    expected = {
        (a + "_" + seed, c["case"])
        for c in plan["cases"]
        for a in arms
        for seed in plan["seeds"]
    }
    require(
        len(rows) == len(expected) == 350
        and {(r["actor"], r["case"]) for r in rows} == expected
        and sum(r["ticks"] for r in rows) == audit["ticks"],
        "Incomplete panel",
    )
    for g in ("primary", "noise", "regression", "nongap"):
        for a in arms:
            subset = [r for r in rows if r["actor"][:-3] == a and r["group"] == g]
            arm = s["stats"][g]["arms"][a]
            require(
                len(subset) == arm["n"]
                and all(
                    sum(r[k] for r in subset) == arm[k]
                    for k in (
                        *FLAGS,
                        "events",
                        "delivered",
                        "clip_ms",
                        "alarms",
                        "phase3",
                    )
                ),
                "Inconsistent counts",
            )
    data = dict(
        rows=[{k: v for k, v in r.items() if not k.endswith("sha256")} for r in rows],
        stats=s["stats"],
        audit=audit,
        arms=arms,
        live=live["by_arm"],
        hold=hold["over_age_ns"] / 1e6,
        trace=trace(files["live.csv.gz"], hold),
        files=FILES,
        fast=fast["candidate"]["totals"]["gap"],
        confirmation=confirm["stats"],
    )
    template = Path(__file__).with_name("pivot_view.html").read_text(encoding="utf-8")
    require(template.count("@@DATA@@") == 1, "Broken template")
    payload = json.dumps(data, allow_nan=False, separators=(",", ":")).replace(
        "<", r"\u003c"
    )
    return template.replace("@@DATA@@", payload).encode()


def package(folder, dest):
    entries = {name: (folder / name).read_bytes() for name in FILES}
    entries["index.html"] = render(entries)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        temp = Path(tmp) / "stage.zip"
        with ZipFile(temp, "x") as z:
            for name, raw in entries.items():
                z.writestr(ZipInfo(name), raw, compress_type=ZIP_DEFLATED)
        with ZipFile(temp) as z:
            require(all(z.read(k) == v for k, v in entries.items()), "Changed output")
        require(
            all((folder / k).read_bytes() == entries[k] for k in FILES), "Study changed"
        )
        (folder / "index.html").write_bytes(entries["index.html"])
        temp.replace(dest)
    checksum = digest(dest.read_bytes())
    dest.with_suffix(".zip.sha256").write_bytes(f"{checksum}  {dest.name}\n".encode())
    print(dest, checksum)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path, default=Path("review/g1-pivot"))
    p.add_argument(
        "--output", type=Path, default=Path("runs/g1_pivot/G1-Pivot-Review.zip")
    )
    args = p.parse_args()
    package(args.folder, args.output)
