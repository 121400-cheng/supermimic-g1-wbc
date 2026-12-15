"""Verify the study, rebuild matched statistics and export a self-contained offline review."""

import csv
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipInfo, ZipFile, ZIP_DEFLATED

from tools import eval_tempo as ev, tempo_contact as contact, tempo_dose as dose
from tools import tempo_hold as hold
from tools.pivot_review import digest, require

INPUTS = (
    "tempo.json",
    "debounce.json",
    "pred.json",
    "external.json",
    "drive.json",
    "hold.json",
    "dose.json",
    "refine.json",
    "demo.json",
    "comparison.gif",
)
EXTRA = ("summary.json", "scores.csv")
OUT = ev.ROOT.parent / "G1-Tempo-Review.zip"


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
    def read(k):
        return json.loads(files[k + ".json"])

    def sha(k):
        return digest(files[k])

    s, d, p, v, h, x, z, m, u = map(
        read,
        (
            "summary",
            "tempo",
            "pred",
            "drive",
            "hold",
            "dose",
            "refine",
            "demo",
            "external",
        ),
    )
    audit = s["audit"]
    plan = s["protocol"]
    require(
        set(files) == set((*INPUTS, *EXTRA))
        and s["files"] == {k: sha(k) for k in (*INPUTS, "scores.csv")}
        and files["scores.csv"] == scores(d),
        "Review contents changed",
    )
    require(
        plan["arms"] == list(ev.ARMS)
        and plan["seeds"] == list(ev.SEEDS)
        and plan["screen"] == ev.SCREEN
        and not s["promote"]
        and not d["promote"]
        and audit["native_regenerated"]
        and audit["episodes"] == 630
        and audit["historical_matches"] == 80,
        "Wrong protocol",
    )
    for key in ("summary_sha256", "matrix_sha256"):
        require(audit[key] == m[key] == d[key] == u[key], "Summary changed")
    require(
        audit["matrix_sha256"] == z["matrix_sha256"] == x["protocol"]["matrix_sha256"]
        and audit["ticks"]
        == sum(t["ticks"] for r in d["rows"] for t in r["arms"].values()),
        "Clock changed",
    )
    require(
        m["files"]["comparison.gif"] == sha("comparison.gif")
        and m["verification"]["frames"] == m["frames"]
        and m["roles"] == ["landing", "guard", "tempo"],
        "Animation mismatch",
    )

    def source(f):
        return digest(Path(f).read_bytes())

    debounce = read("debounce")
    require(
        all(source(k) == ref for k, ref in h["source_sha256"].items())
        and digest(hold.local_override().encode()) == h["controller_sha256"],
        "Hold code changed",
    )
    require(
        debounce["summary_sha256"] == audit["summary_sha256"]
        and all(
            debounce["summary"][a]["raw_n"]
            == d["stats"]["gaps"]["arms"][a]["transfers"]
            for a in ev.ARMS
        ),
        "Support sensitivity changed",
    )
    for name, entry in (
        ("contact", d),
        ("pred", p),
        ("drive", v),
        ("debounce", debounce),
        ("dose", x["protocol"]),
        ("refine", z),
        ("external", u),
    ):
        require(
            source("tools/tempo_" + name + ".py") == entry["source_sha256"],
            "Source changed " + name,
        )
    require(
        source("tools/tempo_refine.inc") == z["patch_sha256"]
        and source("tools/tempo_demo.py") == m["scripts"]["tempo_demo.py"]
        and u["forecast_report_sha256"] == sha("pred.json"),
        "Overlay changed",
    )
    for filename, ref in (
        ("forecast_weights", p["weights_sha256"]),
        ("forecast", p["header_sha256"]),
        ("drive", v["header_sha256"]),
    ):
        require(
            plan["sources"]["tools/tempo_rt/" + filename + ".hpp"] == ref,
            "Study model changed",
        )
    stats = contact.aggregate(d["rows"], plan["cases"])
    gates = {a: contact.decide(d["rows"], stats, a) for a in ev.SCREEN["candidates"]}
    require(
        stats == d["stats"]
        and gates == d["gates"] == s["gates"]
        and d["screen_pass"] == {a: all(r.values()) for a, r in gates.items()},
        "Primary score mismatch",
    )
    for a, t in m["all_holdout_gaps"].items():
        require(
            all(value == stats["gaps"]["arms"][a][k] for k, value in t.items()),
            "Demo score mismatch",
        )
    require(
        x["repeated"]
        and z["repeated"]
        and not x["promote"]
        and not z["promote"]
        and x["selected"] == dose.rank(x["calibration"])
        and x["scores"] == dose.stats(x["rows"], x["selected"], x["protocol"]["cases"]),
        "Dose study mismatch",
    )
    ix = {(r["case"], r["seed"]): r for r in d["rows"]}
    require(
        len(z["rows"]) == 70 and {(r["case"], r["seed"]) for r in z["rows"]} == set(ix),
        "Refinement coverage",
    )
    for r in z["rows"]:
        row = ix[r["case"], r["seed"]]
        require(
            row["group"] == r["group"]
            and all(row["arms"]["pace"][k] == n for k, n in r["pace"].items())
            and r["max_loss_mm"] <= 1e-6
            and r["steps"] == len(r["gains_mm"]),
            "Changed refinement",
        )
    target = [r for r in z["rows"] if r["group"] in ev.GROUPS]
    require(
        z["stats"]
        == {
            a: {
                k: sum(r[a][k] for r in target)
                for k in ("passed", "fall", "clean_pass", "stop")
            }
            for a in ("pace", "refined")
        },
        "Refinement score mismatch",
    )
    require(
        h["protocol"]["new_branches"] == 137
        and dict(
            hold.aggregate(h["episodes"]),
            stair_sweep=hold.sweep_stats(h["stair_sweep"]),
        )
        == h["summary"],
        "Hold mismatch",
    )
    points = []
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
                    "held",
                    "plans",
                    "course",
                )
            }
            for a, r in row["arms"].items()
        }
        points.append(dict(row, arms=arms))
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
        drive=v["summary"]["nonideal"],
        pred=p["scores"]["holdout"]["load"],
        external=u["totals"],
        debounce=debounce["summary"],
        dose=dict(selected=x["selected"], table=x["calibration"], scores=x["scores"]),
        refine=dict(
            **z["stats"],
            steps=sum(r["steps"] for r in target),
            changed=sum(not r["same"] for r in target),
        ),
    )
    template = Path("tools/tempo_view.html").read_text(encoding="utf8")
    require(
        template.count("__TEMPO__") == 1
        and s["template_sha256"] == digest(template.encode()),
        "Template changed",
    )
    return template.replace(
        "__TEMPO__",
        json.dumps(
            payload, ensure_ascii=False, allow_nan=False, separators=(",", ":")
        ).replace("<", "\\u003c"),
    ).encode()


def package():
    entries = {k: (ev.REVIEW / k).read_bytes() for k in INPUTS}
    d = json.loads(entries["tempo.json"])
    audit = ev.read(ev.ROOT.parent / "audit.json")
    require(
        audit["matrix_sha256"] == digest((ev.ROOT / "matrix.json").read_bytes())
        and audit["summary_sha256"] == digest((ev.ROOT / "summary.json").read_bytes()),
        "Native study changed",
    )
    entries["scores.csv"] = scores(d)
    entries["summary.json"] = encode(
        dict(
            audit=audit,
            protocol=ev.read(ev.ROOT / "matrix.json")["protocol"],
            gates=d["gates"],
            promote=False,
            template_sha256=digest(Path("tools/tempo_view.html").read_bytes()),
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
