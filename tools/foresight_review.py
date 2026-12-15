"""Validate the Foresight evidence and export a deterministic offline review bundle."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import tempfile
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from tools import report_foresight as report
from tools.foresight_rise import summarize as rise_summary
from tools.pivot_review import records, digest, require

FILES = (
    "summary.json",
    "scores.csv",
    "events.json",
    "demo.json",
    "comparison.gif",
    "fit.json",
    "short.json",
    "drive.json",
    "ack.json",
    "link.json",
    "trace.json",
    "watch.json",
    "toe.json",
    "rise.json",
)


def render(files):
    s, fit, short, drive, ack, link, demo, trace, watch, events = [
        json.loads(files[k + ".json"])
        for k in (
            "summary",
            "fit",
            "short",
            "drive",
            "ack",
            "link",
            "demo",
            "trace",
            "watch",
            "events",
        )
    ]
    audit, plan = s["audit"], s["protocol"]
    toe, rise = (json.loads(files[k + ".json"]) for k in ("toe", "rise"))
    require(
        toe["summary_sha256"] == rise["summary_sha256"] == audit["summary_sha256"]
        and rise["toe_sha256"] == digest(files["toe.json"])
        and rise["repeated"] == len(rise["rows"]) == 60
        and not rise["promote"]
        and rise["stats"]["all"] == rise_summary(rise["rows"])
        and all(
            obj["source_sha256"]
            == digest(Path("tools/foresight_" + name + ".py").read_bytes())
            for name, obj in (("rise", rise), ("toe", toe))
        ),
        "Toe comparison mismatch",
    )
    require(
        audit["native_regenerated"]
        and audit["episodes"] == 492
        and audit["historical_matches"] == 20
        and plan["screen"] == report.ev.SCREEN
        and plan["cases"] == report.ev.matrix()
        and plan["arms"] == list(report.ev.ARMS)
        and not s["promote"],
        "Wrong protocol",
    )
    require(
        all(
            s[k + "_sha256"] == digest(files[name])
            for k, name in (
                ("scores", "scores.csv"),
                ("events", "events.json"),
                ("drive", "drive.json"),
            )
        ),
        "Scoring lineage",
    )
    require(
        demo["files"]["comparison.gif"] == digest(files["comparison.gif"])
        and demo["matrix_sha256"] == audit["matrix_sha256"]
        and all(
            obj["summary_sha256"] == audit["summary_sha256"]
            for obj in (demo, events, trace, link)
        ),
        "Stale attachments",
    )
    require(
        plan["fit_sha256"] == short["fit_sha256"] == digest(files["fit.json"])
        and fit["capture_sha256"] == ack["capture_sha256"] == drive["capture_sha256"]
        and fit["summary_sha256"]
        == drive["summary_sha256"]
        == ack["summary_sha256"]
        == plan["cadence_sha256"]
        and fit["weights_sha256"]
        == plan["sources"]["tools/foresight_rt/forecast_weights.hpp"]
        and drive["weights_sha256"]
        == ack["weights_sha256"]
        == plan["sources"]["tools/foresight_rt/residual_weights.hpp"]
        and not short["promote"]
        and not link["promote"],
        "Wrong training run",
    )
    scripts = {
        **watch["source_sha256"],
        **s["scoring_sha256"],
        **{"tools/" + k: v for k, v in demo["scripts"].items()},
        "tools/foresight_ack.cpp": ack["probe_sha256"],
        "tools/foresight_drive_probe.cpp": drive["probe_sha256"],
        "tools/foresight_link.py": link["script_sha256"],
    }
    for k, obj in (
        ("fit", fit),
        ("short", short),
        ("drive", drive),
        ("ack", ack),
        ("trace", trace),
    ):
        scripts["tools/foresight_" + k + ".py"] = obj["source_sha256"]
    require(
        all(digest(Path(k).read_bytes()) == v for k, v in scripts.items()),
        "Changed analysis",
    )
    rows = records(files["scores.csv"])
    stats = report.aggregate(rows)
    require(
        stats == s["stats"]
        and sum(r["ticks"] for r in rows) == audit["ticks"]
        and all(s[k] == v for k, v in report.decide(stats).items()),
        "Wrong totals",
    )
    index = {(r["actor"], r["case"]): r for r in rows}
    require(
        len(events["episodes"])
        == len({(e["actor"], e["case"]) for e in events["episodes"]})
        == 492,
        "Missing events",
    )
    for e in events["episodes"]:
        r = index[e["actor"], e["case"]]
        require(
            len(e["events"]) == r["events"]
            and len(e["alerts"]) == r["alerts"]
            and sum(x["send_ms"] is not None for x in e["events"]) == r["predicted"],
            "Event mismatch",
        )
    require(
        link["repeated"] == len(link["rows"]) == 90 and link["reference_matches"] == 30,
        "Missing latency reruns",
    )
    for a, arms in link["stats"].items():
        for k, result in arms.items():
            trials = [
                r
                for r in link["rows"]
                if r["actor"][:-3] == a and str(r["budget"]) == k
            ]
            require(
                len(trials) == 10
                and all(
                    sum(r[t] for r in trials) == result[t]
                    for t in ("passed", "fall", "stop")
                ),
                "Link totals",
            )
            if k == "8":
                require(
                    all(
                        r["pose_sha256"] == index[r["actor"], r["case"]]["pose_sha256"]
                        for r in trials
                    ),
                    "Link reference",
                )
    fields = "actor case course group profile scene stop fall passed clean_pass max_lateral_m wall_ms alerts predicted lifts_ms leads_ms residuals_ms active_ms clip_ms".split()
    data = dict(
        rows=[{k: r[k] for k in fields} for r in rows],
        stats=stats,
        arms=plan["arms"],
        audit=audit,
        files=FILES,
        toe=toe["stats"],
        rise=rise["stats"]["all"],
        histogram=[
            sum(
                r["lead_" + str(ms)]
                for r in rows
                if r["actor"][:-3] == "relay"
                and r["group"] in ("clean", "primary", "noise")
            )
            for ms in report.DELAYS
        ],
        link=link["stats"],
        ack=ack["summary"],
        watch=watch["physical"]["modes"],
        fit=fit["totals"]["holdout"],
        changes=[
            r for r in trace["data"]["residual"]["changes"] if r["group"] == "primary"
        ],
        short={
            k: x["policies"]["f1"]["totals"]["holdout"]
            for k, x in short["results"].items()
        },
    )
    template = (
        Path(__file__).with_name("foresight_view.html").read_text(encoding="utf8")
    )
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
    p.add_argument("--folder", type=Path, default=Path("review/g1-foresight"))
    p.add_argument(
        "--output", type=Path, default=Path("runs/g1_foresight/G1-Foresight-Review.zip")
    )
    args = p.parse_args()
    package(args.folder, args.output)
