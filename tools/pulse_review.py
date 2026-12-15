"""Make the offline paired-data reader and verify its evidence with the standard library."""

from __future__ import annotations
import argparse
import csv
from hashlib import sha256
import io
import json
from pathlib import Path
from statistics import mean
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
OUT = BASE / "review/g1-pulse"
ZIP = BASE / "runs/g1_pulse/G1-Pulse-Review.zip"
SOURCES = "async routes screen live local drive contact hold".split()
METRICS = "passed fall clean_pass stop plans posted rx_ticks above950 forced600 unresolved".split()
TRACK = "servo_rmse_mrad installed_abs_phase_ms delivered_max_step_nm".split()
KEEP = "case group actor ticks passed fall clean_pass stop plans posted rx_ticks above950 forced600 window_rmse window_knee unresolved".split()
HASHES = "csv_sha256 pose_sha256 drive_sha256 servo_sha256".split()


def need(flag, why):
    if not flag:
        raise ValueError(why)


def digest(blob):
    return sha256(blob).hexdigest()


def load(name):
    return json.loads((OUT / (name + ".json")).read_bytes())


def key(r):
    return r["case"] + "/" + r["actor"].split("_")[1]


def summarize(rows):
    arms = {}
    for r in rows:
        a = r["actor"].split("_")[0]
        group = arms.setdefault(a, {})
        need(key(r) not in group, "Duplicate episode")
        group[key(r)] = r
        need(
            sum(r["drops"]) + r["plans"] + r["unresolved"] == r["posted"], "Job balance"
        )
        need(len(r["events"]) == r["posted"] - r["unresolved"], "Lost events")
        for e in r["events"]:
            need(
                e["reason"]
                or (
                    e["age"] <= 10
                    and e.get("wall_ms", 0) <= 10
                    and not e.get("mismatch", 0)
                ),
                "Late adoption",
            )
    reference = next(iter(arms.values()))
    scores = {}
    for a, group in arms.items():
        need(group.keys() == reference.keys(), "Incomplete arm")
        valid = [
            x["window_rmse"] for x in group.values() if x["window_rmse"] is not None
        ]
        scores[a] = dict(
            n=len(group),
            ntrack=len(valid),
            rmse=mean(valid) if valid else None,
            **{k: sum(r[k] for r in group.values()) for k in METRICS},
        )
    pairs = {}
    for a, g in arms.items():
        for b, h in arms.items():
            if a == b:
                continue
            z = [(g[i], h[i]) for i in g]
            d = [
                x["window_rmse"] - y["window_rmse"]
                for x, y in z
                if x["window_rmse"] is not None and y["window_rmse"] is not None
            ]
            v = {
                k: [
                    sum(x[k] and not y[k] for x, y in z),
                    sum(y[k] and not x[k] for x, y in z),
                ]
                for k in ("passed", "fall", "clean_pass", "stop")
            }
            v.update(
                n=len(d),
                delta=mean(d) if d else None,
                better=sum(i < 0 for i in d),
                same=sum(all(x[k] == y[k] for k in HASHES) for x, y in z),
            )
            v["clear"] = (
                not (
                    v["passed"][1] or v["fall"][0] or v["stop"][0] or v["clean_pass"][1]
                )
                and bool(d)
                and mean(d) <= 0
            )
            pairs[a + "/" + b] = v
    return dict(scores=scores, pairs=pairs)


def pack():
    d = {k: load(k) for k in SOURCES}
    replay = d["async"]
    guard = d["screen"]
    fresh = d["routes"]
    need(
        replay["native"] == fresh["protocol"]["native"]
        and guard["native"] == d["live"]["native"],
        "Binary mismatch",
    )
    for k, expected in {
        **replay["source"],
        **guard["source"],
        "tools/pulse_live.py": d["live"]["source"],
        "tools/pulse_routes.py": fresh["protocol"]["source"],
        "tools/pulse_local.py": d["local"]["protocol"]["source"],
    }.items():
        path = BASE / "tools" / Path(k).name if k.startswith("/") else BASE / k
        need(
            path.is_file() and digest(path.read_bytes()) == expected,
            "Changed source " + k,
        )
    need(
        digest((HERE / "pulse_rt/link.hpp").read_bytes())
        == d["drive"]["header_sha256"],
        "Changed receiver",
    )
    need(
        digest((json.dumps(fresh["protocol"], indent=2) + "\n").encode())
        == fresh["protocol_sha256"],
        "Unsealed routes",
    )
    old = load_prior()
    r = replay["rows"]
    for x in r:
        a = x["actor"].split("_")[0]
        if a == "mirror":
            need(all(x[k] == old[key(x)][k] for k in HASHES), "Changed trajectory")
        if a == "stall":
            need(not x["plans"] and not x["rx_ticks"], "Late install")
    local = d["local"]
    need(
        local["protocol"]["parent"] == digest((OUT / "routes.json").read_bytes())
        and local["protocol"]["native"] == replay["native"],
        "Grid parent changed",
    )

    def center(x):
        return x["case"].startswith("gap246_offset99_")

    grid = [x for x in local["rows"] if not center(x)]
    repeat = [x for x in local["rows"] if center(x)]
    first = {(x["actor"], x["case"]): x for x in fresh["rows"]}
    need(
        len(repeat) == 12
        and all(
            all(x[k] == first[x["actor"], x["case"]][k] for k in HASHES) for x in repeat
        ),
        "Center mismatch",
    )
    splits = dict(
        routes=fresh["rows"],
        prior=[x for x in r if x["group"] not in ("nongap", "regression")],
        regression=[x for x in r if x["group"] == "regression"],
        nongap=[x for x in r if x["group"] == "nongap"],
        screen=guard["rows"],
        adjacent=grid,
    )
    expected = [200, 350, 182, 28, 160, 96]
    need([len(t) for t in splits.values()] == expected, "Coverage")
    need(
        len(d["live"]["rows"]) == 9
        and len(d["drive"]["rows"]) == 420
        and len(d["hold"]["negative"]) == 12,
        "Study coverage",
    )
    stats = {k: summarize(s) for k, s in splits.items()}
    bench = []
    for x in d["drive"]["rows"]:
        if x["profile"] == "ideal":
            continue
        bench.append(
            dict(
                label=" · ".join(
                    map(
                        str,
                        [
                            x["profile"],
                            x["shape"],
                            str(x["rise_ms"]) + " ms",
                            x["background"],
                            "P" + str(x["pose"]),
                        ],
                    )
                ),
                **{
                    n: [x[n][k] for k in TRACK]
                    for n in ("accord", "pulse", "unobserved")
                },
            )
        )
    profile = d["drive"]["summary"]["nonideal"]
    contact = d["contact"]["horizons_ms"]["200"]["external"]
    hold = d["hold"]["summary"]
    timings = d["live"]["timing_us"]
    for a, record in timings.items():
        runs = [x for x in d["live"]["rows"] if x["actor"].split("_")[0] == a]
        record.update(
            plans=sum(x["plans"] for x in runs),
            posted=sum(x["posted"] for x in runs),
            age=[t["wall_ms"] for x in runs for t in x["events"] if not t["reason"]],
        )
    totals = dict(
        stats=stats,
        sensitivity={
            group: summarize([r for r in grid if r["group"] == group])
            for group in ("primary", "jitter", "dynamic")
        },
        live=timings,
        feedback={a: profile[a] for a in ("accord", "pulse", "unobserved")},
        mismatch=[
            sum(t["mismatch"] == k for x in guard["rows"] for t in x["events"])
            for k in range(1, 5)
        ],
        contact={
            k: dict(n=contact[k]["n"], scores=contact[k]["scores"])
            for k in ("new", "regression")
        },
        hold={k: hold[k]["all"] for k in ("quiet", "pulse")},
        promote=False,
    )
    compact = {
        k: [dict(**{m: x[m] for m in KEEP}, trace=x.get("trace")) for x in v]
        for k, v in splits.items()
    }
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(["suite", *KEEP, *HASHES])
    for name, table in {**splits, "center": repeat, "live": d["live"]["rows"]}.items():
        for x in table:
            writer.writerow([name, *[x[k] for k in KEEP + HASHES]])
    files = {k + ".json": (OUT / (k + ".json")).read_bytes() for k in SOURCES}
    files["scores.csv"] = buf.getvalue().encode()
    totals["files"] = {k: digest(b) for k, b in files.items()}
    files["summary.json"] = (
        json.dumps(totals, indent=2, allow_nan=False) + "\n"
    ).encode()
    data = json.dumps(
        dict(**totals, table=compact, bench=bench),
        separators=(",", ":"),
        allow_nan=False,
    ).replace("</", "<\\/")
    files["index.html"] = (
        (HERE / "pulse_view.html")
        .read_text(encoding="utf-8")
        .replace("__PULSE__", data)
        .encode()
    )
    return files


def load_prior():
    prior = json.loads((BASE / "review/g1-accord/contact.json").read_bytes())
    return {x["case"] + "/" + x["seed"]: x["arms"]["accord"] for x in prior["rows"]}


def build(verify):
    files = pack()
    if not verify:
        ZIP.parent.mkdir(parents=True, exist_ok=True)
        with ZipFile(ZIP, "w") as z:
            for name, b in files.items():
                if not (OUT / name).is_file() or (OUT / name).read_bytes() != b:
                    (OUT / name).write_bytes(b)
                z.writestr(ZipInfo(name), b, compress_type=ZIP_DEFLATED)
        ZIP.with_suffix(".zip.sha256").write_bytes(
            (digest(ZIP.read_bytes()) + "  " + ZIP.name + "\n").encode()
        )
    with ZipFile(ZIP) as z:
        need(sorted(files) == sorted(z.namelist()), "Unexpected bundle files")
        for name, b in files.items():
            need((OUT / name).read_bytes() == b == z.read(name), "Stale " + name)
    need(
        digest(ZIP.read_bytes())
        == ZIP.with_suffix(".zip.sha256").read_text().split()[0],
        "ZIP digest",
    )
    print("Verified", len(files), "files", ZIP.stat().st_size, "bytes")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify", action="store_true")
    build(parser.parse_args().verify)
