"""Build and independently check the portable Accord review from the frozen reports."""

import csv
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo
from tools import (
    eval_accord as ev,
    accord_contact as ac,
    accord_geometry as geom,
    accord_hold as hold,
    accord_transition as transition,
    accord_switch as switch,
    accord_loss as loss,
    accord_timing as timing,
    accord_drive as drive,
    accord_risk_external as ext,
)
from tools.pivot_review import digest, require
from tools.strata_review import encode
from tools.step_data import sha, check

LOCAL = Path("runs/g1_accord")
TEMPLATE = Path("tools/accord_view.html")
REPORTS = "contact geometry transition loss switch timing drive risk risk_external hold demo".split()
INPUTS = [k + ".json" for k in REPORTS] + ["comparison.gif"]
OUT = LOCAL / "G1-Accord-Review.zip"


def scores(doc):
    out = io.StringIO()
    rows = [r["arms"][a] for r in doc["rows"] for a in ev.ARMS]
    writer = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return out.getvalue().encode()


def gates(d, g):
    results = {}
    for a, base in d["gates"].items():
        test = base.copy()
        for b in ev.SCREEN["comparators"]:
            x = g["summary"]["pairs"][a + "_vs_" + b]["swept_mm"]
            test[b + "_geometry"] = (
                x["n"] >= ev.SCREEN["min_geometry_pairs"]
                and x["median"] >= ev.SCREEN["min_clearance_delta_mm"]
            )
        results[a] = test
    return results


def render(files):
    require(
        set(files) == set(INPUTS + ["scores.csv", "summary.json"]),
        "Incomplete evidence",
    )
    s = json.loads(files["summary.json"])
    require(
        s["files"] == {k: digest(files[k]) for k in INPUTS + ["scores.csv"]}
        and sha(TEMPLATE) == s["template_sha256"],
        "Changed evidence",
    )
    docs = {k: json.loads(files[k + ".json"]) for k in REPORTS}
    d, g, t, outage, w, m, v, r, e, h, f = [docs[k] for k in REPORTS]
    a = s["audit"]
    plan = s["protocol"]
    require(
        s["promote"] is False
        and plan["screen"] == ev.SCREEN
        and plan["pact_sha256"] == ev.PRIOR
        and plan["arms"] == list(ev.ARMS)
        and plan["seeds"] == list(ev.SEEDS)
        and a["episodes"] == 560
        and a["historical_matches"] == 120
        and a["native_regenerated"]
        and a["ticks"]
        == sum(x["ticks"] for row in d["rows"] for x in row["arms"].values())
        and scores(d) == files["scores.csv"],
        "Audit",
    )
    for key in REPORTS:
        if key not in ("hold", "demo"):
            check(Path("tools/accord_" + key + ".py"), docs[key]["source_sha256"])
    for key in (
        "contact",
        "geometry",
        "risk_external",
        "timing",
        "loss",
        "switch",
        "demo",
    ):
        require(docs[key]["matrix_sha256"] == a["matrix_sha256"], "Matrix " + key)
    require(
        all(doc["summary_sha256"] == a["summary_sha256"] for doc in (d, g, t, w, f)),
        "Campaign",
    )
    stats = ac.aggregate(d["rows"], plan["cases"])
    require(
        stats == d["stats"]
        and d["gates"]
        == {k: ac.decide(d["rows"], stats, k) for k in ev.SCREEN["candidates"]}
        and s["gates"] == gates(d, g)
        and not any(all(z.values()) for z in s["gates"].values()),
        "Admission",
    )
    require(
        g["summary"] == geom.stats(g["rows"])
        and t["stats"] == transition.stats(t["rows"])
        and t["bearing_sha256"] == sha(Path("tools/pact_bearing.py")),
        "Physical alignment",
    )
    require(
        outage["stats"] == loss.matched(outage["rows"], outage["schedule"])
        and outage["prior_summary_sha256"] == ev.PRIOR
        and w["stats"] == switch.summarize(w["rows"])
        and all(item["repeated"] and not item["promote"] for item in (w, outage)),
        "Additional trials",
    )
    require(
        all(m[k] == x for k, x in timing.summarize(m["rows"]).items())
        and m["probe_sha256"] == sha(timing.PROBE),
        "Timing",
    )
    require(
        v["header_sha256"] == plan["sources"]["tools/accord_rt/link.hpp"]
        and v["pact_summary_sha256"] == ev.PRIOR
        and v["summary"] == drive.summarize(v["rows"]),
        "Drive",
    )
    require(
        r["summary_sha256"] == e["training_summary_sha256"] == ev.PRIOR
        and e["risk_sha256"] == digest(files["risk.json"])
        and r["features_sha256"] == sha(Path("tools/accord_risk_data.py")),
        "Training",
    )
    require(
        h["summary"] == hold.aggregate(h["episodes"])
        and all(sha(Path(k)) == x for k, x in h["source_sha256"].items()),
        "Hold",
    )
    require(
        f["files"]["comparison.gif"] == digest(files["comparison.gif"])
        and f["frames"] == f["verification"]["frames"]
        and f["scripts"]["accord_demo.py"] == sha(Path("tools/accord_demo.py")),
        "Animation",
    )

    def index(rows):
        return {(row["case"], row["seed"]): row for row in rows}

    ix = index(d["rows"])
    new = {k for k, y in ix.items() if y["group"] in ev.GROUPS}
    shape = index(g["rows"])
    require(
        set(ix) == set(index(w["rows"])) and set(shape) == set(index(t["rows"])) == new,
        "Pairs",
    )
    for k, item in index(w["rows"]).items():
        for variant in ("release", "forecast", "accord"):
            require(
                all(item[variant][j] == ix[k]["arms"][variant][j] for j in switch.KEYS),
                "Unmatched switched control",
            )
    rows = []
    for k, y in ix.items():
        arms = {
            key: {
                z: u[z]
                for z in "passed fall clean_pass window_rmse pose_sha256".split()
            }
            for key, u in y["arms"].items()
        }
        rows.append(
            dict(
                case=k[0],
                seed=k[1],
                group=y["group"],
                arms=arms,
                geo=shape[k]["arms"] if k in new else None,
            )
        )
    payload = dict(
        rows=rows,
        arms=ev.ARMS,
        stats=stats,
        timeline=t,
        timing=m["arms"],
        drive=v["summary"],
        risk=e["probabilities"],
        hold=h["summary"],
        loss=outage["stats"],
        switch=w["stats"],
        audit=a,
        files=INPUTS + ["scores.csv", "summary.json"],
    )
    page = TEMPLATE.read_text("utf8")
    require(page.count("__ACCORD__") == 1, "Template")
    return page.replace(
        "__ACCORD__",
        json.dumps(
            payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False
        ).replace("<", "\\u003c"),
    ).encode()


def package():
    audit = ev.read(LOCAL / "audit.json")
    for k in ("matrix", "summary"):
        check(LOCAL / "eval" / (k + ".json"), audit[k + "_sha256"])
    plan = ev.read(LOCAL / "eval/matrix.json")["protocol"]
    full = ev.read(LOCAL / "eval/summary.json")
    for name, h in plan["sources"].items():
        check(Path(name), h)
    files = {k: (ev.REVIEW / k).read_bytes() for k in INPUTS}
    doc = json.loads(files["contact.json"])
    ref = {(r["actor"], r["case"]): r for r in full["episodes"]}
    require(
        all(
            all(ref[x["actor"], x["case"]][j] == x[j] for j in switch.KEYS)
            for row in doc["rows"]
            for x in row["arms"].values()
        ),
        "Physical records",
    )
    snapshot = ext.prefix(full, plan["cases"])
    require(
        ext.digest(snapshot)
        == json.loads(files["risk_external.json"])["prefix_sha256"],
        "Risk test sample",
    )
    files["scores.csv"] = scores(doc)
    files["summary.json"] = encode(
        dict(
            protocol=plan,
            audit=audit,
            gates=gates(doc, json.loads(files["geometry.json"])),
            promote=False,
            template_sha256=sha(TEMPLATE),
            files={k: digest(v) for k, v in files.items()},
        )
    )
    files["index.html"] = render(files)
    with TemporaryDirectory(dir=LOCAL) as tmp:
        path = Path(tmp) / "out.zip"
        with ZipFile(path, "x") as z:
            for k, v in files.items():
                name = ZipInfo(k)
                name.create_system = 3
                z.writestr(name, v, compress_type=ZIP_DEFLATED)
        with ZipFile(path) as z:
            require(all(z.read(k) == v for k, v in files.items()), "Zip mismatch")
        for k in ("scores.csv", "index.html", "summary.json"):
            (ev.REVIEW / k).write_bytes(files[k])
        path.replace(OUT)
    tag = sha(OUT)
    OUT.with_suffix(".zip.sha256").write_bytes(f"{tag}  {OUT.name}\n".encode())
    print(OUT, tag)


if __name__ == "__main__":
    package()
