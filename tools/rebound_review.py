"""Make a portable offline Rebound dashboard, verifying every attachment before publication."""

from __future__ import annotations

import argparse
import csv
from hashlib import sha256
import io
import json
from pathlib import Path
import tempfile
from zipfile import ZIP_DEFLATED, ZipInfo, ZipFile

FILES = (
    "scores.csv",
    "comparison.gif",
    "contact.json",
    "detection.json",
    "fast.json",
    "fast_weights.npz",
    "clock.json",
    "receiver.json",
    "demo.json",
)
ROLES = ("relay", "unload", "balance", "rebound", "timed_relay", "timed", "stress_relay", "stress")
GROUPS = ("primary", "noise", "regression", "nongap")
FLAGS = ("passed", "clean_pass", "fall", "stop", "wall", "pit")
NUMBERS = (
    "ticks",
    "first_wall_ms",
    "restore_ms",
    "restored",
    "repeat_wall",
    "window_full",
    "wall_ms",
    "wall300_ms",
    "clip300_ms",
    "active300_ms",
    "clip_ms",
    "pre_wall_response",
    "after_contact_clip_ms",
    "peak_ratio",
    "common_ms",
    "common_clip_ms",
    "max_applied_age_ms",
    "max_lateral_m",
    "timeout",
    "unload_ms",
    "balance_ms",
    "fallback_ms",
    "max_bias_rad",
    "active_ms",
    "end_x_m",
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def records(raw):
    rows = []
    for line in csv.DictReader(io.StringIO(raw.decode("utf-8-sig"))):
        row = {
            k: line[k]
            for k in (
                "actor",
                "case",
                "scene",
                "course",
                "split",
                "profile",
                "group",
                "csv_sha256",
                "servo_sha256",
                "pose_sha256",
                "impact_sha256",
            )
        }
        for k in FLAGS:
            require(line[k] in ("True", "False"), "Invalid flag")
            row[k] = line[k] == "True"
        for k in NUMBERS:
            row[k] = None if not line[k] else float(line[k]) if "." in line[k] or "e" in line[k] else int(line[k])
        rows.append(row)
    return rows


def render(files):
    report = json.loads(files["summary.json"])
    proof = report["audit"]
    require(
        proof["native_regenerated"]
        and proof["episodes"] == 384
        and not report["promote"]
        and not report["meets_screen"]
        and set(report["evidence"]) == set(FILES),
        "Wrong publication",
    )
    for name in FILES:
        require(sha256(files[name]).hexdigest() == report["evidence"][name], "Changed evidence " + name)
    rows = records(files["scores.csv"])
    keys = {c["case"] for c in report["protocol"]["cases"]}
    require(
        len(rows) == 384
        and sum(r["ticks"] for r in rows) == proof["ticks"]
        and {(r["actor"], r["case"]) for r in rows}
        == {(a + "_" + s, k) for a in ROLES for s in ("s1", "s2") for k in keys},
        "Incomplete panel",
    )
    for group, n in zip(GROUPS, (20, 10, 6, 12), strict=True):
        for role in ROLES:
            arm = [r for r in rows if r["group"] == group and r["actor"].rsplit("_", 1)[0] == role]
            stats = report["stats"][group]["arms"][role]
            require(
                len(arm) == n and all(sum(r[k] for r in arm) == stats[k] for k in (*FLAGS, "timeout", "restored")),
                "Inconsistent table",
            )
    clock, detection, receiver, demo = [
        json.loads(files[k + ".json"]) for k in ("clock", "detection", "receiver", "demo")
    ]
    require(
        all(r["summary_sha256"] == proof["summary_sha256"] for r in (clock, detection, receiver, demo)),
        "Unpaired review",
    )
    require(demo["files"]["comparison.gif"] == report["evidence"]["comparison.gif"], "GIF mismatch")
    data = dict(
        audit=proof,
        stats=report["stats"],
        roles=ROLES,
        files=("summary.json", *FILES),
        rows=[{k: v for k, v in r.items() if not k.endswith("sha256")} for r in rows],
        clock=clock["by_arm"],
        receiver=receiver["overall"],
        fast=json.loads(files["fast.json"])["totals"],
        detect=detection["arms"],
    )
    embedded = json.dumps(data, allow_nan=False, separators=(",", ":"), ensure_ascii=True).replace("<", r"\u003c")
    html = Path(__file__).with_name("rebound_view.html").read_text(encoding="utf-8")
    require(html.count("@@DATA@@") == 1, "Damaged template")
    return html.replace("@@DATA@@", embedded).encode()


def package(folder, dest):
    entries = {name: (folder / name).read_bytes() for name in ("summary.json", *FILES)}
    entries["index.html"] = render(entries)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        path = Path(tmp) / "portable.zip"
        with ZipFile(path, "x") as z:
            for k, v in entries.items():
                z.writestr(ZipInfo(k), v, compress_type=ZIP_DEFLATED)
        with ZipFile(path) as z:
            require(all(z.read(k) == v for k, v in entries.items()), "ZIP mismatch")
        require(
            all((folder / k).read_bytes() == v for k, v in entries.items() if k != "index.html"), "Study changed"
        )
        (folder / "index.html").write_bytes(entries["index.html"])
        path.replace(dest)
    digest = sha256(dest.read_bytes()).hexdigest()
    dest.with_suffix(".zip.sha256").write_bytes(f"{digest}  {dest.name}\n".encode())
    print(dest, digest)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path, default=Path("review/g1-rebound"))
    p.add_argument("--output", type=Path, default=Path("runs/g1_rebound/G1-Rebound-Review.zip"))
    args = p.parse_args()
    package(args.folder, args.output)
