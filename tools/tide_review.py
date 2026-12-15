"""Cross-check the paired experiments and build a self-contained offline review."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import tempfile
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from tools import eval_tide as ev, report_tide as rp, tide_edge, tide_transfer
from tools import tide_hold, tide_drive, tide_drive_switch, tide_replay, tide_capacity
from tools.pivot_review import digest, records, require

FILES = (
    "summary.json",
    "scores.csv",
    "events.json",
    "edge.json",
    "fit.json",
    "transfer.json",
    "geometry.json",
    "joint.json",
    "pose.json",
    "hold.json",
    "drive.json",
    "drive_switch.json",
    "bench.json",
    "comparison.gif",
    "demo.json",
    "capacity.json",
)


def render(files):
    def read(name):
        return json.loads(files[name + ".json"])

    def h(name):
        return digest(files[name])

    s, e, fit, old, geom, model, trial, hold, drive, switch, bench, demo = map(
        read,
        (
            "summary",
            "edge",
            "fit",
            "transfer",
            "geometry",
            "joint",
            "pose",
            "hold",
            "drive",
            "drive_switch",
            "bench",
            "demo",
        ),
    )
    events = read("events")
    capacity = read("capacity")
    require(
        capacity["pose_sha256"] == h("pose.json")
        and digest(Path("tools/tide_capacity.py").read_bytes())
        == capacity["source_sha256"]
        and tide_capacity.summarize(capacity["rows"]) == capacity["stats"]
        and {(r["seed"], r["case"]) for r in capacity["rows"]}
        == {(r["seed"], r["case"]) for r in trial["rows"] if r["valid"]},
        "Unmatched capacity",
    )
    audit = s["audit"]
    plan = s["protocol"]
    require(
        audit["native_regenerated"]
        and audit["episodes"] == 560
        and audit["historical_matches"] == 16
        and plan["arms"] == list(ev.ARMS)
        and plan["cases"] == ev.matrix()
        and plan["screen"] == ev.SCREEN
        and plan["span_sha256"] == ev.PRIOR,
        "Campaign changed",
    )
    require(
        all(
            s[k + "_sha256"] == h(k + ext)
            for k, ext in (("scores", ".csv"), ("edge", ".json"), ("events", ".json"))
        )
        and all(
            o["summary_sha256"] == audit["summary_sha256"] for o in (e, events, demo)
        )
        and all(o["matrix_sha256"] == audit["matrix_sha256"] for o in (old, e, demo))
        and h("comparison.gif") == demo["files"]["comparison.gif"]
        and trial["edge_sha256"] == h("edge.json")
        and trial["fit_sha256"] == h("joint.json")
        and switch["drive_sha256"] == h("drive.json"),
        "Stale attachment",
    )
    # Validate each provenance map independently, including overlapping keys.
    audit_sources = {
        "tools/tide_geometry.py": geom["source_sha256"],
        "tools/tide_rt/sweep.hpp": geom["sweep_sha256"],
        "tools/tide_fit.py": fit["source_sha256"],
        "tools/tide_rt/vertical.hpp": fit["header_sha256"],
        "tools/tide_rt/vertical_weights.hpp": fit["weights_sha256"],
        "tools/tide_transfer.py": old["source_sha256"],
        "review/g1-span/vertical.json": old["prior_sha256"],
        "tools/tide_drive_switch.py": switch["source_sha256"],
        "tools/tide_rt/drive.hpp": drive["header_sha256"],
        "tools/tide_joint.py": model["source_sha256"],
        "tools/tide_pose/predict.hpp": model["header_sha256"],
        "tools/tide_pose/weights.hpp": model["weights_sha256"],
        "tools/tide_replay.py": trial["source_sha256"],
    }
    for sources in (
        plan["sources"],
        s["scoring_sha256"],
        e["sources"],
        bench["sources"],
        hold["source_sha256"],
        drive["sources"],
        {"tools/" + k: v for k, v in demo["scripts"].items()},
        audit_sources,
    ):
        for k, v in sources.items():
            if not k.startswith("runs/"):
                require(digest(Path(k).read_bytes()) == v, "Changed source " + k)
    require(
        model["vertical_sha256"] == fit["weights_sha256"]
        and fit["cpp"]["max_abs_error_m"] < 1e-10
        and model["max_cpp_error"] < 1e-10
        and geom["curve"]["fit_cases"] == 2048
        and geom["geometry"]["max_regular_hull_error_m"] < 1e-8
        and bench["pooled"]["all"]["tide"]["chain"]["n"] == 937668,
        "Incomplete native checks",
    )
    require(
        len(hold["episodes"]) == 24
        and len(hold["negative"]) == 9
        and tide_hold.aggregate(hold["episodes"]) == hold["summary"]
        and len(drive["rows"]) == 420
        and tide_drive.summarize(drive["rows"]) == drive["summary"]
        and len(switch["rows"]) == 288
        and tide_drive_switch.stats(switch["rows"]) == switch["summary"]
        and not switch["promote"],
        "Changed fixture or handoff",
    )
    raw = records(files["scores.csv"])
    stats = rp.aggregate(raw, events["episodes"])
    require(
        sum(r["ticks"] for r in raw) == audit["ticks"]
        and stats == s["stats"]
        and all(s[k] == v for k, v in rp.decide(stats, e).items()),
        "Wrong scores",
    )
    index = {(r["actor"], r["case"]): r for r in raw}
    keys = {(r["actor"][-2:], r["case"]) for r in raw if r["group"] in rp.POOLS["gaps"]}
    require(
        len(keys) == 60
        and all(
            len(doc["rows"]) == 60
            and {(r["seed"], r["case"]) for r in doc["rows"]} == keys
            for doc in (e, trial)
        )
        and tide_edge.aggregate(e["rows"]) == e["stats"]
        and old["episodes"] == 60
        and len(old["rows"]) == 40
        and tide_transfer.stats(old["rows"]) == old["stats"]
        and trial["repeated"] == 60
        and tide_replay.stats(trial["rows"]) == trial["stats"],
        "Unpaired events",
    )
    points = []
    for r in e["rows"]:
        for a, x in r["arms"].items():
            ref = index[a + "_" + r["seed"], r["case"]]
            require(
                all(ref[k] == x[k] for k in ("passed", "fall", "stop"))
                and ref["group"] == r["group"],
                "Wrong contact arm",
            )
        if r["height"] is not None:
            points.append(
                dict(
                    height=r["height"],
                    traces={k: x["trace"] for k, x in r["arms"].items()},
                    clear={
                        k: x["window"]["clear_since_alert_120ms"]
                        for k, x in r["arms"].items()
                    },
                )
            )
    for r in trial["rows"]:
        require(
            index["tide_" + r["seed"], r["case"]]["passed"] == r["before"],
            "Changed pose reference",
        )
    skinny = "actor case group passed clean_pass fall stop".split()
    data = dict(
        audit=audit,
        files=FILES,
        arms=plan["arms"],
        rates={g: t["arms"] for g, t in stats.items()},
        points=points,
        capacity=capacity["stats"],
        results=[{k: r[k] for k in skinny} for r in raw],
        pairs=[a + "_vs_" + b for a, b in rp.PAIRS],
        physics=e["stats"]["arms"],
        stages=e["stats"]["stages"],
        error=e["stats"]["height"],
        historic=old["stats"],
        pose=trial["stats"],
        joint=model["scores"]["holdout"]["80"],
        motor=switch["summary"],
        hold=hold["summary"],
        failed=[k for k, v in s["gates"].items() if not v],
        times={k: bench["pooled"]["all"][k]["chain"] for k in ("span", "tide")},
    )
    template = Path(__file__).with_name("tide_view.html").read_text(encoding="utf8")
    require(template.count("@@DATA@@") == 1, "Invalid template")
    return template.replace(
        "@@DATA@@",
        json.dumps(data, allow_nan=False, separators=(",", ":")).replace(
            "<", r"\u003c"
        ),
    ).encode()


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
    p.add_argument("--folder", type=Path, default=Path("review/g1-tide"))
    p.add_argument(
        "--output", type=Path, default=Path("runs/g1_tide/G1-Tide-Review.zip")
    )
    args = p.parse_args()
    package(args.folder, args.output)
