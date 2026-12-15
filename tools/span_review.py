"""Validate the Span evidence and export a deterministic offline review bundle."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import tempfile
from statistics import median
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from tools import report_span as report
from tools import span_drive, span_handoff, span_edge, span_projection, span_vertical
from tools.pivot_review import records, digest, require

FILES = (
    "summary.json",
    "scores.csv",
    "events.json",
    "edge.json",
    "geometry.json",
    "drive.json",
    "handoff.json",
    "future.json",
    "projection.json",
    "demo.json",
    "comparison.gif",
    "bench.json",
    "vertical.json",
)


def coverage(events, edge, projection):
    """Compare the continuous envelope with the pre-impact frame, not a hit label."""
    logs = {(r["actor"], r["case"]): r for r in events["episodes"]}
    first = {(r["seed"], r["case"]): r for r in edge["rows"]}
    errors = []
    inside = both = 0
    for row in projection["rows"]:
        key = row["seed"], row["case"]
        ref = first[key]
        plan = row["arms"]["span"]
        require(
            row["onset_ms"] == ref["onset_ms"]
            and row["arms"]["relay"] == ref["arms"]["relay"]
            and all(
                plan[k] == ref["arms"]["span"][k]
                for k in ("control", "window", "section")
            ),
            "Changed contact pairing",
        )
        onset = ref["onset_ms"]
        if onset is None or plan["control"]["skip"]:
            continue
        height = ref["arms"]["relay"]["section"].get("edge_mm")
        if height is None or height >= 0:
            continue
        sent, foot, _, eta, _ = logs["relay_" + key[0], key[1]]["adaptive"][0]
        require(sent == ref["pulse_ms"] and foot == ref["foot"], "Alarm changed")
        # Plane uncertainty at send only. Neither continuous coverage nor the
        # three-by-five sampled grid guarantee a valid slice at the actual lip.
        dt = abs(sent + eta - (onset - 2))
        errors.append(dt)
        located = plan["location"] and plan["location"]["inside"]
        inside += int(bool(located))
        both += int(bool(located) and dt <= 16)
    require(
        len(errors) == projection["stats"]["span"]["true_deficit"] > 0,
        "Deficit mismatch",
    )
    return dict(
        n=len(errors),
        median_ms=median(errors),
        timing=sum(t <= 16 for t in errors),
        space=inside,
        both=both,
    )


def render(files):
    s, events, edge, geometry, drive, handoff, model, projection, demo = [
        json.loads(files[k + ".json"])
        for k in (
            "summary",
            "events",
            "edge",
            "geometry",
            "drive",
            "handoff",
            "future",
            "projection",
            "demo",
        )
    ]
    audit, plan = s["audit"], s["protocol"]
    vertical = json.loads(files["vertical.json"])
    require(
        vertical["source_sha256"] == digest(Path("tools/span_vertical.py").read_bytes())
        and vertical["edge_sha256"] == digest(files["edge.json"])
        and span_vertical.summarize(vertical["rows"], edge) == vertical["stats"],
        "Invalid vertical audit",
    )
    bench = json.loads(files["bench.json"])
    require(
        bench["source_sha256"] == digest(Path("tools/span_bench.py").read_bytes())
        and bench["episodes"] == 82
        and bench["repeats"] == 3
        and bench["pooled"]["all"]["chain"]["n"] == 703251,
        "Timing replay mismatch",
    )
    require(
        audit["native_regenerated"]
        and audit["episodes"] == 480
        and audit["historical_matches"] == 16
        and plan["screen"] == report.ev.SCREEN
        and plan["cases"] == report.ev.matrix()
        and plan["arms"] == list(report.ev.ARMS)
        and not s["promote"],
        "Invalid protocol",
    )
    require(
        all(
            s[k + "_sha256"] == digest(files[n])
            for k, n in (
                ("scores", "scores.csv"),
                ("events", "events.json"),
                ("edge", "edge.json"),
            )
        )
        and all(
            obj["summary_sha256"] == audit["summary_sha256"]
            for obj in (events, demo, edge, projection)
        )
        and all(obj["matrix_sha256"] == audit["matrix_sha256"] for obj in (demo, edge))
        and demo["files"]["comparison.gif"] == digest(files["comparison.gif"])
        and projection["edge_sha256"] == digest(files["edge.json"])
        and projection["future_sha256"] == digest(files["future.json"]),
        "Stale attachment",
    )
    require(
        geometry["header_sha256"] == plan["sources"]["tools/span_rt/planner.hpp"]
        and geometry["summary_sha256"] == plan["arc_sha256"] == report.ev.PRIOR
        and geometry["planes"] == 9000
        and geometry["max_abs_m"] < 1e-7
        and model["weights_sha256"]
        == projection["sources"]["tools/span_future/weights.hpp"]
        and model["source_sha256"] == projection["sources"]["tools/span_fit.py"]
        and model["capture_sha256"]
        == report.ev.read(report.ev.prior_stage.REVIEW / "fit.json")["capture_sha256"]
        and drive["header_sha256"] == plan["sources"]["tools/span_rt/drive.hpp"],
        "Changed model",
    )
    scripts = {
        **s["scoring_sha256"],
        **handoff["source_sha256"],
        **projection["sources"],
        **{"tools/" + name: h for name, h in demo["scripts"].items()},
        **{"tools/" + name: h for name, h in edge["dependencies"].items()},
        **{k: h for k, h in drive["sources"].items() if not k.startswith("runs/")},
        **plan["sources"],
        "tools/span_edge.py": edge["source_sha256"],
        "tools/span_geometry.py": geometry["source_sha256"],
    }
    require(
        all(digest(Path(k).read_bytes()) == h for k, h in scripts.items()),
        "Changed controller or scoring code",
    )
    require(
        len(handoff["negative"]) == 9
        and set(handoff["sets"]) == set(span_handoff.SETS)
        and all(
            len(v["episodes"]) == 24 and span_handoff.summarize_set(v["episodes"]) == v
            for v in handoff["sets"].values()
        )
        and handoff["arc_sha256"] == span_handoff.ARC_SHA
        and handoff["blind_sha256"] == span_handoff.BLIND_SHA
        and len(drive["rows"]) == 132
        and drive["summary"] == span_drive.summarize(drive["rows"]),
        "Invalid auxiliary results",
    )
    rows = records(files["scores.csv"])
    stats = report.aggregate(rows, events["episodes"])
    require(
        stats == s["stats"]
        and sum(r["ticks"] for r in rows) == audit["ticks"]
        and all(s[k] == v for k, v in report.decide(stats, edge).items()),
        "Incorrect scores",
    )
    expected = {
        (r["case"], r["actor"][-2:]) for r in rows if r["group"] in report.POOLS["gaps"]
    }
    require(
        len(expected) == 60
        and all(
            len(v["rows"]) == 60
            and {(r["case"], r["seed"]) for r in v["rows"]} == expected
            for v in (edge, projection)
        )
        and span_edge.aggregate(edge["rows"]) == edge["stats"]
        and span_projection.summarize(projection["rows"]) == projection["stats"]
        and projection["repeated"] == 180
        and projection["sources"].get("review/g1-arc/edge.json")
        == span_projection.replay.ARC_SHA
        and not projection["promote"],
        "Incomplete ablations",
    )
    index = {(r["actor"], r["case"]): r for r in rows}
    for item in projection["rows"]:
        raw = index["span_" + item["seed"], item["case"]]
        require(
            all(
                item["arms"]["span"][k] == raw[k]
                for k in (
                    "passed",
                    "fall",
                    "stop",
                    "clean_pass",
                    *report.ev.HASHES.values(),
                )
            ),
            "Changed prediction reference",
        )
    splits = {}
    for group in report.POOLS["gaps"]:
        pairs = [r for r in projection["rows"] if r["group"] == group]
        require(
            len(pairs) == 10
            and all(
                index["span_" + r["seed"], r["case"]]["group"] == group for r in pairs
            ),
            "Unbalanced post hoc group",
        )
        splits[group] = {
            k: [sum(r["arms"][k][field] for r in pairs) for field in ("passed", "fall")]
            for k in span_projection.ARMS
        }
    points = []
    for sample in edge["rows"]:
        arms = sample["arms"]
        for a in plan["arms"]:
            raw = index[a + "_" + sample["seed"], sample["case"]]
            require(
                all(arms[a][k] == raw[k] for k in ("passed", "fall", "stop")),
                "Unpaired controls",
            )
        if sample["onset_ms"] is None:
            continue
        c = arms["relay"]["contact"]
        points.append(
            dict(
                case=sample["case"],
                seed=sample["seed"],
                ms=sample["onset_ms"],
                region=c["deepest"]["region"] if c else "unknown",
                height={a: arm["section"].get("edge_mm") for a, arm in arms.items()},
            )
        )
    fields = "actor case course group profile scene stop fall passed clean_pass events plans blocked rejects q_ms ff_ms peak_ff peak_bias active_ms".split()
    data = dict(
        rows=[{k: r[k] for k in fields} for r in rows],
        stats=stats,
        points=points,
        arms=plan["arms"],
        audit=audit,
        files=FILES,
        edge=edge["stats"],
        projection=projection["stats"],
        coverage=coverage(events, edge, projection),
        splits=splits,
        vertical=vertical["stats"],
        model=model["scores"],
        drive=drive["summary"]["holdout"],
        sets={name: v["modes"] for name, v in handoff["sets"].items()},
        failed=[k for k, v in s["gates"].items() if not v],
        pairs=[a + "_vs_" + b for a, b in report.PAIRS],
    )
    template = Path(__file__).with_name("span_view.html").read_text(encoding="utf8")
    require(template.count("@@DATA@@") == 1, "Broken page")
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
    p.add_argument("--folder", type=Path, default=Path("review/g1-span"))
    p.add_argument(
        "--output", type=Path, default=Path("runs/g1_span/G1-Span-Review.zip")
    )
    args = p.parse_args()
    package(args.folder, args.output)
