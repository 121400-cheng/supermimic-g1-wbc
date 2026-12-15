"""Verify the study, rebuild matched statistics and export a self-contained offline review."""

import csv
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipInfo, ZipFile, ZIP_DEFLATED

from tools import (
    eval_strata as ev,
    strata_contact as contact,
    strata_sync as sync,
    strata_slew as slew,
    strata_arrival as arrival,
    strata_confirm as confirm,
    strata_hold as hold,
    strata_geometry as geometry,
)
from tools.pivot_review import digest, require

INPUTS = (
    "strata.json",
    "geometry.json",
    "retime.json",
    "sync.json",
    "slew.json",
    "adapt.json",
    "adapt_external.json",
    "drive.json",
    "arrival.json",
    "confirm.json",
    "hold.json",
    "demo.json",
    "comparison.gif",
)
EXTRA = ("summary.json", "scores.csv")
OUT = ev.ROOT.parent / "G1-Strata-Review.zip"


def encode(data):
    return (
        json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2).encode() + b"\n"
    )


def scores(data):
    buf = io.StringIO()
    grid = [r["arms"][a] for r in data["rows"] for a in ev.ARMS]
    writer = csv.DictWriter(buf, fieldnames=list(grid[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(grid)
    return buf.getvalue().encode()


def routes(rows):
    courses = sorted(
        {r["arms"]["landing"]["course"] for r in rows if r["group"] in ev.GROUPS}
    )
    out = []
    for c in courses:
        block = [r for r in rows if r["arms"]["landing"]["course"] == c]
        require(len(block) == 10, "Route coverage")
        out.append(
            dict(
                course=c,
                arms={
                    a: {
                        k: sum(r["arms"][a][k] for r in block)
                        for k in ("passed", "fall", "clean_pass")
                    }
                    for a in ev.ARMS
                },
            )
        )
    return out


def render(files):
    decoded = {
        k[:-5]: json.loads(buf) for k, buf in files.items() if k.endswith(".json")
    }
    s, d, g, h, fit, ext, v, x, z, t, m = (
        decoded[k]
        for k in (
            "summary",
            "strata",
            "geometry",
            "hold",
            "adapt",
            "adapt_external",
            "drive",
            "arrival",
            "confirm",
            "retime",
            "demo",
        )
    )
    audit = s["audit"]
    plan = s["protocol"]
    require(
        set(files) == set((*INPUTS, *EXTRA))
        and s["files"] == {k: digest(files[k]) for k in (*INPUTS, "scores.csv")}
        and files["scores.csv"] == scores(d),
        "Review contents changed",
    )
    require(
        plan["arms"] == list(ev.ARMS)
        and plan["seeds"] == list(ev.SEEDS)
        and plan["screen"] == ev.SCREEN
        and not any(r["promote"] for r in (s, d, x, z, t))
        and audit["native_regenerated"]
        and audit["episodes"] == 800
        and audit["historical_matches"] == 120,
        "Wrong protocol",
    )
    for key in ("summary_sha256", "matrix_sha256"):
        require(all(r[key] == audit[key] for r in (m, d, g, ext)), "Inconsistent run")
    require(
        audit["matrix_sha256"]
        == x["protocol"]["matrix_sha256"]
        == z["protocol"]["matrix_sha256"]
        == t["matrix_sha256"]
        and audit["ticks"]
        == sum(y["ticks"] for r in d["rows"] for y in r["arms"].values()),
        "Wrong clock",
    )
    require(
        m["files"]["comparison.gif"] == digest(files["comparison.gif"])
        and m["verification"]["frames"] == m["frames"]
        and m["roles"] == ["landing", "body", "strata"],
        "Animation mismatch",
    )

    def source(f):
        return digest(Path(f).read_bytes())

    for name, entry in (
        ("contact", d),
        ("adapt", fit),
        ("adapt_external", ext),
        ("drive", v),
        ("geometry", g),
        ("arrival", x["protocol"]),
        ("confirm", z["protocol"]),
        ("retime", t),
    ):
        require(
            source("tools/strata_" + name + ".py") == entry["source_sha256"],
            "Source changed " + name,
        )
    require(
        all(source(k) == ref for k, ref in h["source_sha256"].items())
        and digest(hold.local_override().encode()) == h["controller_sha256"]
        and hold.aggregate(h["episodes"]) == h["summary"],
        "Hold report changed",
    )
    require(
        source("tools/strata_retime.inc") == t["patch_sha256"]
        and source("tools/strata_demo.py") == m["scripts"]["strata_demo.py"]
        and ext["training_sha256"] == digest(files["adapt.json"]),
        "Supplementary evidence changed",
    )
    require(
        fit["summary_sha256"]
        == v["tempo_summary_sha256"]
        == plan["tempo_sha256"]
        == ev.PRIOR
        and fit["header_sha256"] == plan["sources"]["tools/strata_rt/adapt.hpp"]
        and v["header_sha256"] == plan["sources"]["tools/strata_rt/receiver.hpp"],
        "Model hashes changed",
    )
    stats = contact.aggregate(d["rows"], plan["cases"])
    gates = {a: contact.decide(d["rows"], stats, a) for a in ev.SCREEN["candidates"]}
    require(
        stats == d["stats"]
        and gates == d["gates"] == s["gates"]
        and d["screen_pass"] == {a: all(r.values()) for a, r in gates.items()},
        "Primary score mismatch",
    )
    for a, block in m["all_holdout_gaps"].items():
        require(
            all(value == stats["gaps"]["arms"][a][k] for k, value in block.items()),
            "Demo score mismatch",
        )
    require(g["summary"] == geometry.stats(g["rows"]), "Geometry mismatch")
    new = {(r["case"], r["seed"]) for r in d["rows"] if r["group"] in ev.GROUPS}
    require(new == {(r["case"], r["seed"]) for r in g["rows"]}, "Wrong terrain subset")
    require(
        x["protocol"]["cases"] == z["protocol"]["cases"]
        and x["scenes"] == z["scenes"]
        and x["protocol"]["source_sha256"] == z["protocol"]["arrival_sha256"]
        and x["repeated"]
        and z["repeated"]
        and t["repeated"],
        "Additional trials differ",
    )
    for module, report in ((arrival, x), (confirm, z)):
        require(
            report["scores"]
            == module.summarize(report["rows"], report["protocol"]["cases"]),
            "Arrival mismatch",
        )
    for r in z["rows"]:
        if r["arm"] == "selective" and r["group"] == "steady":
            require(not r["modified"], "Selective controller modified nominal input")
    ix = {(r["case"], r["seed"]): r for r in d["rows"]}
    require(
        len(t["rows"]) == 80 and {(r["case"], r["seed"]) for r in t["rows"]} == set(ix),
        "Timing coverage",
    )
    for r in t["rows"]:
        row = ix[r["case"], r["seed"]]
        require(
            row["group"] == r["group"]
            and all(row["arms"]["body"][k] == n for k, n in r["body"].items())
            and r["steps"] == len(r["shift_ms"]) == len(r["gains_mm"]),
            "Changed timing",
        )
    target = [r for r in t["rows"] if r["group"] in ev.GROUPS]
    require(
        t["stats"]
        == {
            a: {
                k: sum(r[a][k] for r in target)
                for k in ("passed", "fall", "clean_pass", "stop")
            }
            for a in ("body", "refined")
        },
        "Timing score mismatch",
    )
    combined = decoded["sync"]
    require(
        source("tools/strata_sync.py") == combined["source_sha256"]
        and combined["repeated"]
        and not combined["promote"]
        and combined["patch_sha256"] == t["patch_sha256"]
        and combined["header_sha256"] == t["header_sha256"]
        and combined["matrix_sha256"] == audit["matrix_sha256"]
        and combined["stats"] == sync.stats(combined["rows"]),
        "Combined search mismatch",
    )
    require(
        {(r["case"], r["seed"]) for r in combined["rows"]} == set(ix),
        "Combined coverage",
    )
    for r in combined["rows"]:
        row = ix[r["case"], r["seed"]]
        require(
            row["group"] == r["group"]
            and all(row["arms"]["strata"][k] == n for k, n in r["strata"].items())
            and r["steps"] == len(r["shift_ms"]),
            "Combined source mismatch",
        )
    added = [r for r in combined["rows"] if r["group"] in ev.GROUPS]
    limit = decoded["slew"]
    require(
        source("tools/strata_slew.py") == limit["source_sha256"]
        and limit["repeated"]
        and not limit["promote"]
        and digest(slew.projected().encode()) == limit["header_sha256"]
        and limit["matrix_sha256"] == audit["matrix_sha256"]
        and limit["stats"] == slew.stats(limit["rows"])
        and {(r["case"], r["seed"]) for r in limit["rows"]} == set(ix),
        "Receiver slew mismatch",
    )
    for r in limit["rows"]:
        row = ix[r["case"], r["seed"]]
        baseline = row["arms"]["strata"]
        require(
            row["group"] == r["group"]
            and all(baseline[k] == r["strata"][k] for k in (*slew.KEYS, "before_high"))
            and baseline["after_high"] == r["strata"]["above600"]
            and baseline["after_max"] == r["strata"]["peak"]
            and all(
                0 <= r[k]["forced600"] <= r[k]["above600"]
                and 0 <= r[k]["above950"] <= r[k]["above600"]
                for k in ("strata", "slew")
            ),
            "Receiver slew reference mismatch",
        )
    points = []
    geo = {(r["case"], r["seed"]): r for r in g["rows"]}
    for row in d["rows"]:
        arms = {
            a: {
                k: r[k]
                for k in (
                    "passed",
                    "fall",
                    "clean_pass",
                    "stop",
                    "max_lateral_m",
                    "end_x_m",
                    "first_ms",
                    "ff",
                    "plans",
                    "course",
                    "adjusted",
                    "corrected",
                    "before_max",
                    "after_max",
                    "first_install_ms",
                )
            }
            for a, r in row["arms"].items()
        }
        points.append(dict(row, arms=arms, geo=geo.get((row["case"], row["seed"]))))
    payload = dict(
        rows=points,
        arms=ev.ARMS,
        pairs=contact.PAIRS,
        groups=("gaps", *ev.GROUPS, "regression", "nongap"),
        audit=audit,
        stats=stats,
        gates=gates,
        files=(*EXTRA, *INPUTS),
        courses=routes(d["rows"]),
        hold=h["summary"],
        drive=v["summary"],
        external=ext["scores"],
        geometry=g["summary"],
        slew=limit["stats"],
        arrival={k: dict(x["scores"][k], **z["scores"][k]) for k in x["scores"]},
        sync=dict(
            **combined["stats"],
            steps=sum(r["steps"] for r in added),
            changed=sum(not r["same"] for r in added),
        ),
        timing=dict(
            **t["stats"],
            steps=sum(r["steps"] for r in target),
            changed=sum(not r["same"] for r in target),
        ),
    )
    template = Path("tools/strata_view.html").read_text(encoding="utf8")
    require(
        template.count("__STRATA__") == 1
        and s["template_sha256"] == digest(template.encode()),
        "Template changed",
    )
    return template.replace(
        "__STRATA__",
        json.dumps(
            payload, ensure_ascii=False, allow_nan=False, separators=(",", ":")
        ).replace("<", "\\u003c"),
    ).encode()


def package():
    entries = {k: (ev.REVIEW / k).read_bytes() for k in INPUTS}
    d = json.loads(entries["strata.json"])
    audit = ev.read(ev.ROOT.parent / "audit.json")
    require(
        audit["matrix_sha256"] == digest((ev.ROOT / "matrix.json").read_bytes())
        and audit["summary_sha256"] == digest((ev.ROOT / "summary.json").read_bytes()),
        "Native study changed",
    )
    protocol = ev.read(ev.ROOT / "matrix.json")["protocol"]
    for file, expected in protocol["sources"].items():
        require(
            digest(Path(file).read_bytes()) == expected,
            "Frozen build input changed " + file,
        )
    entries["scores.csv"] = scores(d)
    entries["summary.json"] = encode(
        dict(
            audit=audit,
            protocol=protocol,
            gates=d["gates"],
            promote=False,
            template_sha256=digest(Path("tools/strata_view.html").read_bytes()),
            files={k: digest(v) for k, v in entries.items()},
        )
    )
    entries["index.html"] = render(entries)
    with TemporaryDirectory(dir=OUT.parent) as tmp:
        path = Path(tmp) / "review.zip"
        with ZipFile(path, "x") as z:
            for k, v in entries.items():
                z.writestr(ZipInfo(k), v, compress_type=ZIP_DEFLATED)
        with ZipFile(path) as z:
            require(all(z.read(k) == v for k, v in entries.items()), "Archive error")
        require(
            all((ev.REVIEW / k).read_bytes() == entries[k] for k in INPUTS),
            "Input changed",
        )
        for k in (*EXTRA, "index.html"):
            (ev.REVIEW / k).write_bytes(entries[k])
        path.replace(OUT)
    checksum = digest(OUT.read_bytes())
    OUT.with_suffix(".zip.sha256").write_bytes(f"{checksum}  {OUT.name}\n".encode())
    print(OUT, checksum)


if __name__ == "__main__":
    package()
