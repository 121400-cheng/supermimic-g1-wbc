"""Verify the study, rebuild matched statistics and export a self-contained offline review."""

import csv
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipInfo, ZipFile, ZIP_DEFLATED

from tools import (
    eval_landing as ev,
    landing_contact as contact,
    landing_choice as choice,
    landing_phase as phase,
)
from tools import landing_hold as hold
from tools.pivot_review import digest, require

INPUTS = (
    "landing.json",
    "choice.json",
    "phase.json",
    "revision.json",
    "pred.json",
    "drive.json",
    "hold.json",
    "recover.json",
    "demo.json",
    "comparison.gif",
)
EXTRA = ("summary.json", "scores.csv")
OUT = ev.ROOT.parent / "G1-Landing-Review.zip"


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

    s, d, c, p, v, h, u, m = map(
        read,
        ("summary", "landing", "choice", "pred", "drive", "hold", "recover", "demo"),
    )
    stages = read("phase")
    audit = s["audit"]
    plan = s["protocol"]
    require(
        all(sha(f) == s["files"][f] for f in (*INPUTS, "scores.csv"))
        and scores(d) == files["scores.csv"],
        "Mixed reports",
    )
    require(
        audit["native_regenerated"]
        and audit["historical_matches"] == 40
        and audit["episodes"] == 600
        and audit["ticks"]
        == sum(v["ticks"] for r in d["rows"] for v in r["arms"].values())
        and all(o["summary_sha256"] == audit["summary_sha256"] for o in (m, d))
        and all(
            o["matrix_sha256"] == audit["matrix_sha256"] for o in (m, d, c["protocol"])
        ),
        "Mixed campaign",
    )
    require(
        plan["cases"] == ev.matrix()
        and plan["arms"] == list(ev.ARMS)
        and plan["screen"] == ev.SCREEN
        and plan["anchor_sha256"] == ev.PRIOR
        and not s["promote"]
        and not d["promote"],
        "Protocol mismatch",
    )
    require(
        contact.aggregate(d["rows"]) == d["stats"]
        and contact.decide(d["rows"], d["stats"]) == d["gates"] == s["gates"]
        and d["screen_pass"] == all(d["gates"].values()),
        "Study altered",
    )
    require(
        c["repeated"]
        and not c["promote"]
        and c["protocol"]["cases"] == choice.cases()
        and c["protocol"]["patch"] == choice.PATCH
        and c["protocol"]["criteria"] == choice.CRITERIA
        and all(c[k] == x for k, x in choice.summarize(c["rows"]).items()),
        "Solver study altered",
    )
    require(
        v["anchor_summary_sha256"] == ev.PRIOR
        and len(v["rows"]) == 450
        and v["summary"]["nonideal"]["n"] == 360
        and v["header_sha256"] == plan["sources"]["tools/landing_rt/inverse.hpp"]
        and p["cpp"]["ticks"] == 693887
        and p["cpp"]["reset_exact"]
        and p["cpp"]["peak_risk_error"] < 1e-10
        and p["capture_sha256"] == v["capture_sha256"],
        "Unmatched model",
    )
    require(
        h["protocol"]["branches"] == 180
        and len(h["negative"]) == 12
        and hold.aggregate(h["episodes"]) == h["summary"]
        and u["prior_sha256"] == sha("hold.json")
        and u["protocol"]["new_branches"] == 32
        and u["controller_sha256"] == h["controller_sha256"],
        "Holdout error",
    )
    refs = {
        "tools/landing_phase.py": stages["source_sha256"],
        "tools/landing_pred.py": p["source_sha256"],
        "tools/landing_rt/landing.hpp": p["header_sha256"],
        "tools/landing_rt/landing_weights.hpp": p["weights_sha256"],
        "tools/landing_contact.py": d["source_sha256"],
        "tools/landing_choice.py": c["protocol"]["source_sha256"],
        "tools/landing_recover.py": u["source_sha256"],
        "tools/landing_drive.py": v["source_sha256"],
        "tools/landing_view.html": s["template_sha256"],
    }
    for links in (
        plan["sources"],
        refs,
        h["source_sha256"],
        v["sources"],
        {
            ("tools/" + k if "/" not in k else k): x
            for k, x in p["dependencies"].items()
        },
        {"tools/" + k: x for k, x in m["scripts"].items()},
    ):
        for f, expected in links.items():
            if not f.startswith("runs/") or Path(f).exists():
                require(
                    digest(Path(f).read_bytes()) == expected, "Source mismatch " + f
                )
    ix = {(r["case"], r["actor"]): r for pt in d["rows"] for r in pt["arms"].values()}
    require(
        len(ix) == 600
        and len(m["episodes"]) == 6
        and m["frames"] == m["verification"]["frames"]
        and m["files"]["comparison.gif"] == sha("comparison.gif")
        and m["roles"] == ["short", "rescue", "landing"]
        and all(
            all(
                ix[r["case"], r["actor"]][k] == r[k]
                for k in (*ev.HASHES.values(), "passed", "fall", "clean_pass")
            )
            for r in m["episodes"]
        ),
        "Animation mismatch",
    )
    for r in c["rows"]:
        if r["group"] == "regression" and r["arm"] not in choice.VARIANTS:
            require(
                all(
                    r[k] == ix[r["case"], r["arm"] + "_" + r["seed"]][k]
                    for k in choice.KEYS
                ),
                "Unmatched regression",
            )
    require(
        stages["repeated"]
        and stages["posthoc"]
        and not stages["promote"]
        and stages["summary_sha256"] == audit["summary_sha256"]
        and phase.summarize(stages["rows"]) == stages["stats"]
        and all(
            all(
                r["arms"][a][k] == ix[r["case"], a + "_" + r["seed"]][k]
                for k in phase.KEYS
            )
            for a in ("rescue", "drive")
            for r in stages["rows"]
        ),
        "Different phase anchors",
    )
    pts = []
    for r in d["rows"]:
        arms = {
            k: {
                field: y[field]
                for field in (
                    "passed",
                    "clean_pass",
                    "fall",
                    "stop",
                    "retries",
                    "forecast_plans",
                    "active_ms",
                    "plans",
                )
            }
            for k, y in r["arms"].items()
        }
        pts.append(dict(r, arms=arms))
    payload = dict(
        rows=pts,
        stats=d["stats"],
        audit=audit,
        gates=d["gates"],
        courses=routes(d["rows"]),
        groups=contact.GROUPS,
        pairs=contact.PAIRS,
        arms=ev.ARMS,
        files=(*EXTRA, *INPUTS),
        choice=c["stats"],
        phase=stages["stats"],
        decisions=c["decisions"],
        pred={k: p["scores"]["holdout"][k] for k in ("adaptive_first", "load")},
        drive=v["summary"]["nonideal"],
        hold={k: h["summary"][k]["all"]["arms"] for k in ("quiet", "pulse")},
        reverse={k: a["arms"] for k, a in u["summary"].items()},
    )
    template = Path("tools/landing_view.html").read_text(encoding="utf8")
    require(template.count("__LANDING__") == 1, "Missing template hook")
    return template.replace(
        "__LANDING__",
        json.dumps(
            payload, ensure_ascii=False, allow_nan=False, separators=(",", ":")
        ).replace("<", "\\u003c"),
    ).encode()


def package():
    entries = {k: (ev.REVIEW / k).read_bytes() for k in INPUTS}
    d = json.loads(entries["landing.json"])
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
            template_sha256=digest(Path("tools/landing_view.html").read_bytes()),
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
