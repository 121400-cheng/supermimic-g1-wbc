"""Validate the Reach evidence and package a self-contained local review."""

import argparse
import json
from pathlib import Path
import tempfile
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from tools import eval_reach as ev, report_reach as rp, reach_edge as edge
from tools import reach_priority, reach_drive, reach_hold
from tools.pivot_review import digest, records, require

FILES = (
    "summary.json",
    "scores.csv",
    "events.json",
    "edge.json",
    "priority.json",
    "hold.json",
    "early.json",
    "drive.json",
    "bench.json",
    "demo.json",
    "comparison.gif",
)


def render(files):
    def read(k):
        return json.loads(files[k + ".json"])

    def h(k):
        return digest(files[k])

    def verify(src):
        for k, v in src.items():
            if k.startswith("runs/") and not Path(k).exists():
                continue
            require(digest(Path(k).read_bytes()) == v, "Changed source " + k)

    s, e, events, p, hold, early, drive, bench, demo = map(
        read,
        (
            "summary",
            "edge",
            "events",
            "priority",
            "hold",
            "early",
            "drive",
            "bench",
            "demo",
        ),
    )
    plan = s["protocol"]
    audit = s["audit"]
    require(
        audit["native_regenerated"]
        and audit["episodes"] == 560
        and audit["historical_matches"] == 24
        and plan["cases"] == ev.matrix()
        and plan["arms"] == list(ev.ARMS)
        and plan["tide_sha256"] == ev.PRIOR
        and plan["pose_sha256"] == ev.POSE
        and plan["screen"] == ev.SCREEN
        and not s["promote"],
        "Invalid campaign",
    )
    require(
        all(
            s[k + "_sha256"] == h(k + ext)
            for k, ext in (("scores", ".csv"), ("events", ".json"), ("edge", ".json"))
        )
        and all(
            o["summary_sha256"] == audit["summary_sha256"]
            for o in (e, events, demo, bench)
        )
        and all(
            o["matrix_sha256"] == audit["matrix_sha256"]
            for o in (e, demo, bench, p["protocol"])
        ),
        "Mismatched evidence",
    )
    for refs in (
        plan["sources"],
        s["scoring_sha256"],
        e["sources"],
        p["protocol"]["sources"],
        hold["source_sha256"],
        drive["sources"],
        bench["sources"],
        {
            "tools/reach_early.py": early["source_sha256"],
            "tools/reach_rt/early.hpp": early["header_sha256"],
            "tools/reach_rt/early_weights.hpp": early["weights_sha256"],
        },
        {"tools/" + k: v for k, v in demo["scripts"].items()},
    ):
        verify(refs)
    rows = records(files["scores.csv"])
    require(
        sum(r["ticks"] for r in rows) == audit["ticks"]
        and rp.aggregate(rows, events["episodes"]) == s["stats"]
        and edge.aggregate(e["rows"]) == e["stats"]
        and all(s[k] == v for k, v in rp.decide(s["stats"], e).items()),
        "Score reconstruction",
    )
    ix = {(r["actor"], r["case"]): r for r in rows}
    require(
        {(r["seed"], r["case"]) for r in e["rows"]}
        == {
            (seed, c["case"])
            for c in ev.matrix()
            if c["group"] in ev.GROUPS[:6]
            for seed in ev.SEEDS
        }
        and len(e["rows"]) == 60
        and all(
            all(
                v[key] == ix[arm + "_" + r["seed"], r["case"]][key]
                for key in ("passed", "fall", "stop")
            )
            for r in e["rows"]
            for arm, v in r["arms"].items()
        ),
        "Unpaired geometry",
    )
    require(
        p["protocol"]["cases"] == reach_priority.cases()
        and p["repeated"]
        and not p["promote"]
        and len(p["hashes"]) == 24
        and reach_priority.summarize(p["rows"]) == p["stats"]
        and all(set(k["arms"]) == set(reach_priority.ARMS) for k in p["hashes"]),
        "Priority study",
    )
    for block, item in zip(p["hashes"], p["rows"], strict=True):
        require(
            all(block[k] == item[k] for k in ("case", "seed"))
            and all(set(x) == set(ev.HASHES.values()) for x in block["arms"].values())
            and (
                item["veto_ms"] is not None
                or block["arms"]["reach"] == block["arms"]["reserve"]
            ),
            "Unpaired veto",
        )
    x, y = (p["stats"]["scores"]["all"][k] for k in ("reserve", "reach"))
    z = p["stats"]["pairs"]["reserve_vs_reach"]["edge"]
    require(
        p["criterion_met"]
        == (
            x["passed"] > y["passed"]
            and x["fall"] <= y["fall"]
            and z["clear_120_gain"] >= z["clear_120_loss"]
        ),
        "Incorrect follow-up criterion",
    )
    require(
        len(hold["initial"]) == 48
        and len(hold["challenge"]) == 24
        and len(hold["negative"]) == 15
        and reach_hold.aggregate(hold["initial"], hold["challenge"]) == hold["summary"]
        and len(drive["rows"]) == 300
        and reach_drive.summarize(drive["rows"]) == drive["summary"]
        and early["cpp"]["alarm_exact"]
        and early["cpp"]["permission_exact"]
        and early["threshold"] == 0.89,
        "Model or handoff validation",
    )
    require(
        demo["files"]["comparison.gif"] == h("comparison.gif")
        and demo["frames"] == demo["verification"]["frames"]
        and demo["roles"] == ["tide", "track", "reach"]
        and len(demo["chapters"]) == 2
        and len(demo["episodes"]) == 6
        and all(
            all(
                ix[r["actor"], r["case"]][k] == r[k]
                for k in (*ev.HASHES.values(), "passed", "clean_pass", "fall", "ticks")
            )
            for r in demo["episodes"]
        ),
        "Mismatched replay",
    )
    require(len(bench["trials"]) == 2, "Missing timing repeat")
    timing = []
    for run in bench["trials"]:
        require(
            len(run["episodes"]) == 20
            and all(
                set(r["sha256"]) == set(ev.HASHES.values()) for r in run["episodes"]
            )
            and all(
                all(ix[r["actor"], r["case"]][k] == v for k, v in r["sha256"].items())
                for r in run["episodes"]
            ),
            "Different timing input",
        )
        t = run["pooled"]["all"]["reach"]
        require(t["n"] == 2 * run["unique_ticks"]["all"], "Call count")
        timing.append(f"{t['over_2ms']} / {t['n']}")
    # Split only by the untreated warning target and the initial decision.
    # Do not use the absence of future contact on an intervened path as a false alarm.
    first = {}
    for r in e["rows"]:
        if not r["early"] or (r["adaptive"] and r["pulse_ms"] <= r["early"][0]["send"]):
            continue
        x, y = (r["arms"][k] for k in ("track", "early"))
        if y["first_action"]["skip"]:
            continue
        k = "matched" if r["early"][0]["onset"] is not None else "outside"
        z = first.setdefault(k, dict(n=0, base=0, early=0))
        z["n"] += 1
        z["base"] += int(x["fall"])
        z["early"] += int(y["fall"])
    fields = "case actor group passed clean_pass fall stop active_ms stance_ms waist_ms".split()
    data = dict(
        audit=audit,
        files=FILES,
        failed=sum(not x for x in s["gates"].values()),
        stats=s["stats"],
        edge=e["stats"],
        first=first,
        points=edge.matched(e["rows"]),
        results=[{k: r[k] for k in fields} for r in rows],
        priority=p["stats"],
        criterion=p["criterion_met"],
        drive=drive["summary"]["all"],
        hold=hold["summary"],
        timing="两轮 WSL 计时中，Reach 控制器单次调用超过 2 ms 的次数分别为 "
        + " 和 ".join(timing)
        + "。未含上游策略与传输，尚无法保证实时性。",
    )
    raw = json.dumps(
        data, ensure_ascii=False, allow_nan=False, separators=(",", ":")
    ).replace("<", "\\u003c")
    template = Path("tools/reach_view.html").read_text(encoding="utf8")
    require(template.count("__REACH_DATA__") == 1, "Broken view template")
    return template.replace("__REACH_DATA__", raw).encode()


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
    p.add_argument("--folder", type=Path, default=Path("review/g1-reach"))
    p.add_argument(
        "--output", type=Path, default=Path("runs/g1_reach/G1-Reach-Review.zip")
    )
    args = p.parse_args()
    package(args.folder, args.output)
