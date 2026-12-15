"""Recompute Pact's promotion gates and produce a deterministic offline review."""

import json
import csv
import io
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED
from tools import (
    eval_pact as ev,
    pact_contact as pc,
    pact_bearing as bearing,
    pact_geometry as geo,
    pact_loss as loss,
    pact_hold as hold,
    pact_factor as factor,
    pact_interaction as interaction,
    pact_release as release,
    pact_challenge as challenge,
)
from tools.pivot_review import digest, require
from tools.strata_review import encode

INPUTS = (
    "contact.json",
    "bearing.json",
    "factor.json",
    "interaction.json",
    "release.json",
    "challenge.json",
    "geometry.json",
    "drive.json",
    "loss.json",
    "risk.json",
    "risk_external.json",
    "hold.json",
    "demo.json",
    "comparison.gif",
)
EXTRA = ("scores.csv", "summary.json")
TEMPLATE = Path("tools/pact_view.html")
OUT = ev.ROOT.parent / "G1-Pact-Review.zip"


def scores(data):
    buf = io.StringIO()
    grid = [r["arms"][a] for r in data["rows"] for a in ev.ARMS]
    writer = csv.DictWriter(buf, fieldnames=list(grid[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(grid)
    return buf.getvalue().encode()


def gates(d, g):
    geometry = g["summary"]["pairs"]
    result = {}
    for k, x in d["gates"].items():
        item = x.copy()
        for a in ev.SCREEN["comparators"]:
            z = geometry[k + "_vs_" + a]["swept_mm"]
            item[a + "_clearance"] = (
                z["n"] >= ev.SCREEN["min_geometry_pairs"]
                and z["median"] >= ev.SCREEN["min_clearance_delta_mm"]
            )
        result[k] = item
    return result


def render(files):
    require(set(files) == set(INPUTS + EXTRA), "Inventories")
    docs = {k[:-5]: json.loads(v) for k, v in files.items() if k.endswith(".json")}
    s, d, g, v, j, r, e, h, m = (
        docs[k]
        for k in (
            "summary",
            "contact",
            "geometry",
            "drive",
            "loss",
            "risk",
            "risk_external",
            "hold",
            "demo",
        )
    )
    audit = s["audit"]
    plan = s["protocol"]
    require(
        s["files"] == {k: digest(files[k]) for k in (*INPUTS, "scores.csv")}
        and files["scores.csv"] == scores(d)
        and digest(TEMPLATE.read_bytes()) == s["template_sha256"],
        "Changed evidence",
    )
    require(
        s["promote"] is False
        and not d["promote"]
        and not j["promote"]
        and plan["arms"] == list(ev.ARMS)
        and plan["screen"] == ev.SCREEN
        and plan["seeds"] == list(ev.SEEDS)
        and plan["strata_sha256"] == ev.PRIOR
        and audit["native_regenerated"]
        and audit["episodes"] == 800
        and audit["historical_matches"] == 90
        and audit["ticks"]
        == sum(a["ticks"] for row in d["rows"] for a in row["arms"].values()),
        "Run metadata",
    )
    for name, report in (
        ("contact", d),
        ("geometry", g),
        ("loss", j),
        ("drive", v),
        ("risk", r),
        ("risk_external", e),
    ):
        require(
            digest(Path("tools/pact_" + name + ".py").read_bytes())
            == report["source_sha256"],
            "Script mismatch " + name,
        )
    require(
        all(
            a["matrix_sha256"] == audit["matrix_sha256"]
            and a["summary_sha256"] == audit["summary_sha256"]
            for a in (d, g, m, e)
        )
        and j["matrix_sha256"] == audit["matrix_sha256"]
        and j["repeated"]
        and j["prior_summary_sha256"] == ev.PRIOR
        and v["strata_summary_sha256"]
        == r["summary_sha256"]
        == e["training_sha256"]
        == ev.PRIOR
        and e["risk_sha256"] == digest(files["risk.json"])
        and e["contact_source_sha256"] == d["source_sha256"]
        and e["header_sha256"]
        == r["header_sha256"]
        == plan["sources"]["tools/pact_rt/risk.hpp"]
        and v["header_sha256"] == plan["sources"]["tools/pact_rt/link.hpp"],
        "Study identity",
    )
    stats = pc.aggregate(d["rows"], plan["cases"])
    require(
        d["stats"] == stats
        and d["gates"]
        == {a: pc.decide(d["rows"], stats, a) for a in ev.SCREEN["candidates"]},
        "Scores",
    )
    require(
        g["summary"] == geo.stats(g["rows"])
        and s["gates"] == gates(d, g)
        and s["screen_pass"] == {k: all(v.values()) for k, v in s["gates"].items()},
        "Geometry",
    )
    bear = docs["bearing"]
    require(
        bearing.summarize(bear["rows"]) == bear["stats"]
        and bear["source_sha256"] == digest(Path("tools/pact_bearing.py").read_bytes())
        and bear["summary_sha256"] == audit["summary_sha256"]
        and bear["plans"]
        == len(bear["rows"]) + len(bear["missing"])
        == stats["gaps"]["arms"]["contact"]["plans"],
        "Bearing",
    )
    require(j["stats"] == loss.matched(j["rows"], j["schedule"]), "Loss tests")
    require(
        h["summary"] == hold.aggregate(h["episodes"])
        and all(
            digest(Path(k).read_bytes()) == a for k, a in h["source_sha256"].items()
        )
        and digest(hold.local_override().encode()) == h["controller_sha256"],
        "Hold controller changed",
    )
    require(
        m["files"]["comparison.gif"] == digest(files["comparison.gif"])
        and m["verification"]["frames"] == m["frames"]
        and digest(Path("tools/pact_demo.py").read_bytes())
        == m["scripts"]["pact_demo.py"],
        "Animation",
    )
    for k, rec in m["all_holdout_gaps"].items():
        require(
            all(stats["gaps"]["arms"][k][key] == n for key, n in rec.items()),
            "GIF totals",
        )
    for name, module in (
        ("factor", factor),
        ("interaction", interaction),
        ("release", release),
        ("challenge", challenge),
    ):
        pinned = {
            (r["case"], r["seed"]): r
            for r in d["rows"]
            if (r["group"] in ev.GROUPS) == (name != "challenge")
        }
        ab = docs[name]
        require(
            ab["matrix_sha256"] == audit["matrix_sha256"]
            and ab["repeated"]
            and not ab["promote"]
            and digest(Path("tools/pact_" + name + ".py").read_bytes())
            == ab["source_sha256"]
            and module.summarize(ab["rows"]) == ab["stats"],
            "Experiment mismatch " + name,
        )
        require(
            set(pinned) == {(r["case"], r["seed"]) for r in ab["rows"]},
            "Coverage " + name,
        )
        for trial in ab["rows"]:
            source = pinned[trial["case"], trial["seed"]]
            require(
                source["group"] == trial["group"]
                and all(
                    trial[arm][k] == source["arms"][arm][k]
                    for arm in module.ARMS
                    if arm in ev.ARMS
                    for k in module.KEYS
                ),
                "Parent " + name,
            )
    require(
        digest(release.PATCH.read_bytes()) == docs["release"]["patch_sha256"]
        and docs["challenge"]["release_sha256"] == digest(files["release.json"])
        and docs["challenge"]["patched_sources"] == docs["release"]["patched_sources"],
        "Support patch changed",
    )
    shapes = {(a["case"], a["seed"]): a for a in g["rows"]}
    require(
        set(shapes)
        == {(a["case"], a["seed"]) for a in d["rows"] if a["group"] in ev.GROUPS},
        "Geometry coverage",
    )
    switched = {}
    for trial in docs["release"]["rows"]:
        key = trial["case"], trial["seed"]
        state = shapes[key]["arms"]
        for name in ("strata", "contact"):
            x = trial[name]["start"]
            y = state.get(name) if state else None
            require(
                (not x and not y)
                or (
                    x
                    and y
                    and x["signature"] == y["signature"]
                    and abs(x["height"] - y["z_eta_mm"]) < 1e-8
                ),
                "Switched reference changed",
            )
        switched[key] = {a: trial[a]["start"] for a in release.ARMS}
    rows = []
    for a in d["rows"]:
        arms = {
            k: {key: v for key, v in info.items() if not key.endswith("_sha256")}
            for k, info in a["arms"].items()
        }
        rows.append(
            dict(
                a,
                arms=arms,
                geo=shapes.get((a["case"], a["seed"])),
                switched=switched.get((a["case"], a["seed"])),
            )
        )
    payload = dict(
        rows=rows,
        groups=("gaps", *ev.GROUPS, "regression", "nongap"),
        bearing=bear["stats"],
        factor=docs["factor"]["stats"],
        interaction=docs["interaction"]["stats"],
        release=docs["release"]["stats"],
        challenge=docs["challenge"]["stats"],
        arms=ev.ARMS,
        pairs=pc.PAIRS,
        stats=stats,
        gates=s["gates"],
        audit=audit,
        files=(*EXTRA, *INPUTS),
        geometry=g["summary"],
        drive=v["summary"],
        risk=e["arms"],
        risk_comparisons=e["comparisons"],
        hold=h["summary"],
        loss=j["stats"],
        demo=m["matches"],
        roles=m["roles"],
    )
    page = TEMPLATE.read_text(encoding="utf8")
    require(page.count("__PACT__") == 1, "Template marker")
    return page.replace(
        "__PACT__",
        json.dumps(
            payload, ensure_ascii=False, allow_nan=False, separators=(",", ":")
        ).replace("<", "\\u003c"),
    ).encode()


def package():
    entries = {k: (ev.REVIEW / k).read_bytes() for k in INPUTS}
    d, g = (json.loads(entries[k]) for k in ("contact.json", "geometry.json"))
    audit = ev.read(ev.ROOT.parent / "audit.json")
    require(
        all(
            audit[k + "_sha256"] == digest((ev.ROOT / (k + ".json")).read_bytes())
            for k in ("matrix", "summary")
        ),
        "Native study changed",
    )
    sources = ev.read(ev.ROOT / "matrix.json")["protocol"]
    for k, h in sources["sources"].items():
        require(h == digest(Path(k).read_bytes()), "Changed build input " + k)
    tests = gates(d, g)
    entries["scores.csv"] = scores(d)
    entries["summary.json"] = encode(
        dict(
            audit=audit,
            protocol=sources,
            gates=tests,
            screen_pass={k: all(v.values()) for k, v in tests.items()},
            promote=False,
            files={k: digest(v) for k, v in entries.items()},
            template_sha256=digest(TEMPLATE.read_bytes()),
        )
    )
    entries["index.html"] = render(entries)
    with TemporaryDirectory(dir=OUT.parent) as folder:
        path = Path(folder) / "review.zip"
        with ZipFile(path, "x") as z:
            for k, v in entries.items():
                entry = ZipInfo(k)
                # Do not let the packager's Windows/Unix host tag alter the digest.
                entry.create_system = 3
                z.writestr(entry, v, compress_type=ZIP_DEFLATED)
        with ZipFile(path) as z:
            require(all(z.read(k) == v for k, v in entries.items()), "ZIP roundtrip")
        require(
            all((ev.REVIEW / k).read_bytes() == entries[k] for k in INPUTS),
            "Inputs changed during build",
        )
        for k in (*EXTRA, "index.html"):
            (ev.REVIEW / k).write_bytes(entries[k])
        path.replace(OUT)
    tag = digest(OUT.read_bytes())
    OUT.with_suffix(".zip.sha256").write_bytes(f"{tag}  {OUT.name}\n".encode())
    print(OUT, tag)


if __name__ == "__main__":
    package()
