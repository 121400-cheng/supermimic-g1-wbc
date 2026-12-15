"""Validate the Cadence evidence and export a deterministic offline review bundle."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import tempfile
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from tools import report_cadence as report
from tools.pivot_review import records, digest, require

FILES = (
    "summary.json",
    "scores.csv",
    "demo.json",
    "comparison.gif",
    "fit.json",
    "drive.json",
    "watch.json",
    "trace.json",
    "budget.json",
)


def render(files):
    budget = json.loads(files["budget.json"])
    s, fit, drive, watch, demo, trace = [
        json.loads(files[name + ".json"])
        for name in ("summary", "fit", "drive", "watch", "demo", "trace")
    ]
    audit, plan = s["audit"], s["protocol"]
    require(
        audit["native_regenerated"]
        and audit["episodes"] == 492
        and audit["historical_matches"] == 30
        and plan["screen"] == report.ev.SCREEN
        and plan["cases"] == report.ev.matrix()
        and plan["arms"] == list(report.ev.ARMS)
        and not s["promote"],
        "Missing baseline",
    )
    require(s["scores_sha256"] == digest(files["scores.csv"]), "Changed scores")
    require(
        demo["files"]["comparison.gif"] == digest(files["comparison.gif"])
        and all(demo[k] == audit[k] for k in ("summary_sha256", "matrix_sha256")),
        "Stale GIF",
    )
    sources = plan["sources"]
    require(
        plan["fit_sha256"] == digest(files["fit.json"])
        and fit["summary_sha256"] == plan["pivot_sha256"]
        and fit["weights_sha256"] == sources["tools/cadence_rt/calibrated_weights.hpp"]
        and fit["header_sha256"] == sources["tools/cadence_rt/calibrated.hpp"],
        "Wrong training report",
    )
    require(
        drive["header_sha256"] == sources["tools/cadence_rt/dynamic.hpp"]
        and drive["validation"]["nominal_bit_exact"]
        and drive["validation"]["reset_exact"]
        and drive["anchor_sha256"]
        == digest(Path("review/g1-servo-identifiability.json").read_bytes()),
        "Wrong drive report",
    )
    require(
        watch["limit_ns"] == 60_000_000
        and all(
            digest((Path("review/g1-pivot") / k).read_bytes()) == h
            for k, h in watch["inputs"].items()
        )
        and all(
            digest(Path(k).read_bytes()) == h for k, h in watch["source_sha256"].items()
        ),
        "Clock input mismatch",
    )
    require(
        all(trace[k] == audit[k] for k in ("summary_sha256", "matrix_sha256")),
        "Wrong trace",
    )
    scripts = {
        "tools/cadence_budget.py": budget["script_sha256"],
        **s["scoring_sha256"],
        **{"tools/" + k: v for k, v in demo["scripts"].items()},
        "tools/cadence_fit.py": fit["source_sha256"],
        "tools/cadence_trace.py": trace["script_sha256"],
        "tools/cadence_drive.py": drive["source_sha256"],
        "tools/cadence_drive_probe.cpp": drive["probe_sha256"],
    }
    require(
        all(digest(Path(k).read_bytes()) == h for k, h in scripts.items()),
        "Changed analysis",
    )
    rows = records(files["scores.csv"])
    stats = report.aggregate(rows)
    from tools.cadence_budget import totals

    shadow = stats["new"]["arms"]["relay"]
    all_events = budget["events"]
    require(
        budget["summary_sha256"] == audit["summary_sha256"]
        and len(all_events) == shadow["events"]
        and all(
            sum(e[g + "_delivery"] for e in all_events) == shadow[g]["delivered"]
            and sum(e[g + "_alarm"] for e in all_events) == shadow[g]["detected"]
            for g in ("raw", "filtered")
        ),
        "Wrong timing window",
    )
    for chain in ("all", "clean", "delayed"):
        population = [
            e
            for e in all_events
            if chain in ("all", e["chain"])
            or (chain == "delayed" and e["chain"] != "clean")
        ]
        require(
            budget["stats"][chain]
            == dict(
                all=totals(population),
                short=totals([e for e in population if e["span_ms"] <= 10]),
            ),
            "Wrong timing counts",
        )
    cases = {
        (r["actor"][:-3], r["actor"][-2:] + "/" + r["case"]): r
        for r in rows
        if r["group"] in ("primary", "noise")
    }
    for name in ("pivot_to_stagger", "stagger_to_cadence", "pivot_to_filtered"):
        entries = trace["pairs"][name]
        require(len(entries) == len({e["id"] for e in entries}) == 30, "Missing trace")
        for e in entries:
            for col, arm in zip(("old", "new"), name.split("_to_"), strict=True):
                r = cases[arm, e["id"]]
                require(
                    e["pose_prefix_equal"]
                    and all(
                        r[k] == e[col][k]
                        for k in (
                            "ticks",
                            "passed",
                            "fall",
                            "clean_pass",
                            "stop",
                            "pit",
                        )
                    ),
                    "Mismatched trace",
                )
    require(
        stats == s["stats"]
        and sum(r["ticks"] for r in rows) == audit["ticks"]
        and all(s[k] == v for k, v in report.decide(stats).items()),
        "Changed decision or metrics",
    )
    fields = "actor case course group profile scene stop fall passed clean_pass max_lateral_m wall_ms cut_ms preview_ms clip_ms overlap_ms restore_ms".split()
    data = dict(
        rows=[{k: r[k] for k in fields} for r in rows],
        stats=stats,
        audit=audit,
        arms=["relay", "preview", "pivot", "stagger", "filtered", "cadence"],
        fit=fit["totals"]["holdout"],
        drive=drive["validation"],
        watch=watch,
        budget=budget["stats"],
        changes=[
            e
            for e in trace["pairs"]["stagger_to_cadence"]
            if e["pass_change"] == "gain"
        ],
        files=FILES,
    )
    template = Path(__file__).with_name("cadence_view.html").read_text(encoding="utf-8")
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
    p.add_argument("--folder", type=Path, default=Path("review/g1-cadence"))
    p.add_argument(
        "--output", type=Path, default=Path("runs/g1_cadence/G1-Cadence-Review.zip")
    )
    args = p.parse_args()
    package(args.folder, args.output)
