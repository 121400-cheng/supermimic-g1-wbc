"""Validate the Arc evidence and export a deterministic offline review bundle."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import tempfile
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from tools import report_arc as report
from tools import arc_first, arc_inverse, arc_toe, arc_recovery, arc_edge, arc_sole
from tools.pivot_review import records, digest, require

FILES = (
    "summary.json",
    "scores.csv",
    "events.json",
    "demo.json",
    "comparison.gif",
    "fit.json",
    "geometry.json",
    "inverse.json",
    "bench.json",
    "toe.json",
    "first.json",
    "recovery.json",
    "edge.json",
    "sole.json",
)


def render(files):
    s, events, demo, fit, geometry, inverse, bench, toe, first, recovery = [
        json.loads(files[k + ".json"])
        for k in (
            "summary",
            "events",
            "demo",
            "fit",
            "geometry",
            "inverse",
            "bench",
            "toe",
            "first",
            "recovery",
        )
    ]
    audit, plan = s["audit"], s["protocol"]
    edge = json.loads(files["edge.json"])
    sole = json.loads(files["sole.json"])
    require(
        sole["edge_sha256"] == digest(files["edge.json"])
        and sole["toe_sha256"] == digest(files["toe.json"])
        and sole["summary_sha256"] == audit["summary_sha256"]
        and sole["matrix_sha256"] == audit["matrix_sha256"]
        and sole["source_sha256"] == digest(Path("tools/arc_sole.py").read_bytes())
        and sole["stats"] == arc_sole.aggregate(sole["rows"])
        and sole["repeated"] == len(sole["rows"]) == 60
        and not sole["promote"],
        "Incorrect sole experiment",
    )
    require(
        edge["toe_sha256"] == digest(files["toe.json"])
        and edge["summary_sha256"] == audit["summary_sha256"]
        and edge["matrix_sha256"] == audit["matrix_sha256"]
        and edge["source_sha256"] == digest(Path("tools/arc_edge.py").read_bytes())
        and edge["stats"] == arc_edge.summarize(edge["rows"])
        and len(edge["rows"]) == toe["stats"]["adaptive"]["arc"]["matched"],
        "Incorrect edge reconstruction",
    )
    require(
        audit["native_regenerated"]
        and audit["episodes"] == 640
        and audit["historical_matches"] == 24
        and plan["screen"] == report.ev.SCREEN
        and plan["cases"] == report.ev.matrix()
        and plan["arms"] == list(report.ev.ARMS)
        and not s["promote"],
        "Invalid protocol",
    )
    require(
        all(
            s[key + "_sha256"] == digest(files[name])
            for key, name in (
                ("scores", "scores.csv"),
                ("events", "events.json"),
                ("toe", "toe.json"),
            )
        )
        and all(
            obj["summary_sha256"] == audit["summary_sha256"]
            for obj in (events, demo, toe, first)
        )
        and all(
            obj["matrix_sha256"] == audit["matrix_sha256"] for obj in (demo, toe, first)
        )
        and demo["files"]["comparison.gif"] == digest(files["comparison.gif"]),
        "Stale attachment",
    )
    require(
        plan["fit_sha256"] == bench["fit_sha256"] == digest(files["fit.json"])
        and plan["geometry_sha256"] == digest(files["geometry.json"])
        and geometry["summary_sha256"] == plan["foresight_sha256"] == report.ev.PRIOR
        and fit["capture_sha256"] == bench["capture_sha256"]
        and all(
            plan["sources"]["tools/arc_rt/" + k] == h
            for k, h in bench["headers"].items()
        )
        and bench["episodes"] == 246
        and bench["repeats"] == 3,
        "Changed model",
    )
    scripts = {
        **s["scoring_sha256"],
        **recovery["source_sha256"],
        **{"tools/" + name: h for name, h in demo["scripts"].items()},
        **{k: h for k, h in inverse["sources"].items() if not k.startswith("runs/")},
        **plan["sources"],
        "tools/arc_geometry.py": geometry["script_sha256"],
        "tools/foresight_toe.py": toe["geometry_sha256"],
    }
    for key, data in (("bench", bench), ("first", first), ("toe", toe), ("fit", fit)):
        scripts["tools/arc_" + key + ".py"] = data["source_sha256"]
    require(
        all(digest(Path(k).read_bytes()) == h for k, h in scripts.items()),
        "Code changed",
    )
    require(
        len(recovery["episodes"]) == 24
        and len(recovery["negative"]) == 7
        and all(
            arc_recovery.summarize([r[a] for r in recovery["episodes"]])
            == recovery["modes"][a]
            for a in arc_recovery.MODES
        )
        and recovery["watch_sha256"] == arc_recovery.WATCH_SHA
        and recovery["blind_sha256"] == arc_recovery.BLIND_SHA
        and len(inverse["rows"]) == 30
        and inverse["summary"] == arc_inverse.summarize(inverse["rows"]),
        "Auxiliary experiment mismatch",
    )
    rows = records(files["scores.csv"])
    stats = report.aggregate(rows, events["episodes"])
    require(
        stats == s["stats"]
        and sum(r["ticks"] for r in rows) == audit["ticks"]
        and all(s[k] == v for k, v in report.decide(stats, toe).items()),
        "Wrong totals",
    )
    index = {(r["actor"], r["case"]): r for r in rows}
    expected = {
        (r["actor"][-2:], r["case"]) for r in rows if r["group"] in report.POOLS["gaps"]
    }
    require(
        len(expected) == 60
        and len(toe["rows"]) == 120
        and all(
            {
                (r["relay"]["actor"][-2:], r["case"])
                for r in toe["rows"]
                if r["mode"] == mode
            }
            == expected
            for mode in ("fixed", "adaptive")
        )
        and toe["stats"] == arc_toe.aggregate(toe["rows"])
        and first["stats"] == arc_first.aggregate(first["rows"])
        and first["repeated"] == len(first["rows"]) == 60
        and not first["promote"]
        and {(r["actor"][-2:], r["case"]) for r in first["rows"]} == expected,
        "Inconsistent ablations",
    )
    for r in first["rows"]:
        for a in ("relay", "arc"):
            original = index[a + "_" + r["actor"][-2:], r["case"]]
            require(all(original[k] == v for k, v in r[a].items()), "Stale control")
    fields = "actor case course group profile scene stop fall passed clean_pass events plans rejects q_ms ff_ms peak_ff peak_bias active_ms".split()
    data = dict(
        rows=[{k: r[k] for k in fields} for r in rows],
        stats=stats,
        arms=plan["arms"],
        audit=audit,
        files=FILES,
        toe=toe["stats"],
        edge=edge["stats"],
        sole=sole["stats"],
        fit=fit["totals"]["holdout"],
        recovery=recovery["modes"],
        inverse=inverse["summary"],
        first=first["stats"],
        bench=bench["pooled"],
        failed=[k for k, v in s["gates"].items() if not v],
        pairs=[a + "_vs_" + b for a, b in report.PAIRS],
    )
    template = Path(__file__).with_name("arc_view.html").read_text(encoding="utf8")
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
    p.add_argument("--folder", type=Path, default=Path("review/g1-arc"))
    p.add_argument("--output", type=Path, default=Path("runs/g1_arc/G1-Arc-Review.zip"))
    args = p.parse_args()
    package(args.folder, args.output)
