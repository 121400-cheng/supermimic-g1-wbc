"""Preserve replayable primary telemetry locally without duplicating 16 scene binaries."""

import argparse
import csv
import io
import json
from pathlib import Path
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED
from hashlib import sha256
from tempfile import TemporaryDirectory
from tools import eval_accord as ev
from tools.servo_stress import require
from tools.step_data import sha

ROOT = Path("runs/g1_accord")
OUT = ROOT / "G1-Accord-Traces.zip"


def inventory(src):
    doc = ev.read(src / "summary.json")
    require(
        doc["complete"] and doc["actors"] == ev.ACTORS and len(doc["episodes"]) == 560,
        "Incomplete campaign",
    )
    hashes = {r[k]: r[h] for r in doc["episodes"] for k, h in ev.HASHES.items()}
    require(len(hashes) == 560 * len(ev.HASHES), "Duplicate trace")
    hashes["matrix.json"] = doc["matrix_sha256"]
    hashes["summary.json"] = sha(src / "summary.json")
    for name in hashes:
        require(
            ".." not in Path(name).parts and not Path(name).is_absolute(), "Unsafe name"
        )
    return hashes


def save(src=ev.ROOT):
    hashes = inventory(src)
    ROOT.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=ROOT) as tmp:
        target = Path(tmp) / "log.zip"
        with ZipFile(target, "x") as z:
            for k, h in sorted(hashes.items()):
                payload = (src / k).read_bytes()
                require(sha256(payload).hexdigest() == h, "Changed " + k)
                entry = ZipInfo(k)
                entry.create_system = 3
                z.writestr(entry, payload, compress_type=ZIP_DEFLATED, compresslevel=1)
        with ZipFile(target) as z:
            require(
                set(z.namelist()) == set(hashes)
                and all(sha256(z.read(k)).hexdigest() == v for k, v in hashes.items()),
                "Trace mismatch",
            )
        target.replace(OUT)
    tag = sha(OUT)
    OUT.with_suffix(".zip.sha256").write_bytes(f"{tag}  {OUT.name}\n".encode())
    print(OUT, len(hashes), OUT.stat().st_size, tag)


def match_scores(rows, episodes):
    refs = {(r["actor"], r["case"]): r for r in episodes}
    seen = set()
    for row in rows:
        key = (row["actor"], row["case"])
        require(key in refs and key not in seen, "Duplicate or unexpected score")
        seen.add(key)
        for column in (
            "ticks",
            "passed",
            "clean_pass",
            "fall",
            "stop",
            "wall",
            "pit",
            *ev.HASHES.values(),
        ):
            require(
                row[column] == str(refs[key][column]), f"Score mismatch {key} {column}"
            )
    require(seen == set(refs) and len(seen) == len(episodes), "Missing scores")


def verify():
    from tools import accord_review as review

    for path in (OUT, review.OUT):
        expected = path.with_suffix(".zip.sha256").read_text().split()
        require(expected == [sha(path), path.name], "Changed archive " + str(path))
    refs = inventory(ROOT / "eval")
    with ZipFile(OUT) as z:
        require(
            len(z.namelist()) == len(refs) and set(z.namelist()) == set(refs),
            "Trace inventory",
        )
        for k, h in refs.items():
            require(sha256(z.read(k)).hexdigest() == h, "Trace mismatch " + k)
        doc = json.loads(z.read("summary.json"))
    with ZipFile(review.OUT) as z:
        expected = set(review.INPUTS + ["index.html", "scores.csv", "summary.json"])
        require(
            len(z.namelist()) == len(expected) and set(z.namelist()) == expected,
            "Review inventory",
        )
        files = {k: z.read(k) for k in z.namelist()}
    require(
        all(v == (ev.REVIEW / k).read_bytes() for k, v in files.items()),
        "Working copy and ZIP differ",
    )
    audit = json.loads(files["summary.json"])["audit"]
    require(
        audit == ev.read(ROOT / "audit.json")
        and audit["summary_sha256"] == refs["summary.json"]
        and audit["matrix_sha256"] == refs["matrix.json"],
        "Audit mismatch",
    )
    match_scores(
        csv.DictReader(io.StringIO(files["scores.csv"].decode("utf8"))), doc["episodes"]
    )
    web = files.pop("index.html")
    require(web == review.render(files), "Rendered page changed")
    print(
        f"Verified {len(refs)} trace entries, {len(expected)} review files and {len(doc['episodes'])} scores."
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--verify",
        action="store_true",
        help="Read both local ZIPs and validate all the traces and scores without extraction.",
    )
    if cli.parse_args().verify:
        verify()
    else:
        save()
