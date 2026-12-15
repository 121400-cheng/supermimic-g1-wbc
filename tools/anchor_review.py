"""Reconstruct the Anchor study from portable reports and render a file:// review."""

import argparse
import json
from pathlib import Path
import tempfile
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from tools import anchor_check, anchor_trace
from tools import eval_anchor as ev, report_anchor as rp, anchor_edge as edge
from tools import anchor_stress as stress, anchor_split as split, anchor_hold as hold
from tools.pivot_review import digest, records, require

FILES = (
    "summary.json",
    "scores.csv",
    "events.json",
    "edge.json",
    "split.json",
    "replication.json",
    "trace.json",
    "stress.json",
    "body.json",
    "lag.json",
    "hold.json",
    "bench.json",
    "demo.json",
    "comparison.gif",
)


def follow(rows):
    result = {}
    for a in ev.ARMS:
        pts = [
            (r["arms"][a], r["onset_ms"])
            for r in edge.matched(rows)
            if r["arms"][a]["window"]["clear_since_alert_120ms"]
        ]
        result[a] = dict(
            n=len(pts),
            passed=sum(v["passed"] for v, t in pts),
            fall=sum(v["fall"] for v, t in pts),
            next_600=sum(
                v["window"]["next_onset_ms"] is not None
                and v["window"]["next_onset_ms"] <= t + 600
                for v, t in pts
            ),
        )
    return result


def render(files):
    def h(k):
        return digest(files[k])

    def read(k):
        return json.loads(files[k + ".json"])

    def verify(refs):
        for k, d in refs.items():
            if k.startswith("runs/") and not Path(k).exists():
                continue
            require(digest(Path(k).read_bytes()) == d, "Source mismatch " + k)

    s, events, e, fac, ab, b, lag, post, bench, demo = map(
        read,
        (
            "summary",
            "events",
            "edge",
            "stress",
            "split",
            "body",
            "lag",
            "hold",
            "bench",
            "demo",
        ),
    )
    rep = read("replication")
    plan = s["protocol"]
    audit = s["audit"]
    require(
        audit["native_regenerated"]
        and audit["episodes"] == 720
        and audit["historical_matches"] == 24
        and plan["cases"] == ev.matrix()
        and plan["arms"] == list(ev.ARMS)
        and plan["reach_sha256"] == ev.PRIOR
        and plan["screen"] == ev.SCREEN
        and not s["promote"],
        "Wrong Anchor matrix",
    )
    require(
        all(
            s[k + "_sha256"] == h(k + ext)
            for k, ext in (("scores", ".csv"), ("events", ".json"), ("edge", ".json"))
        )
        and all(
            o["summary_sha256"] == audit["summary_sha256"]
            for o in (e, events, demo, bench, ab)
        )
        and all(
            o["matrix_sha256"] == audit["matrix_sha256"]
            for o in (e, demo, bench, ab, fac["protocol"])
        ),
        "Mismatched artifacts",
    )
    for refs in (
        plan["sources"],
        s["scoring_sha256"],
        e["sources"],
        ab["sources"],
        lag["sources"],
        post["source_sha256"],
        bench["sources"],
        {
            ("tools/" + k if "/" not in k else k): v
            for k, v in b["dependencies"].items()
        },
        {
            "tools/anchor_rt/body.hpp": b["header_sha256"],
            "tools/anchor_body.py": b["source_sha256"],
            "tools/anchor_rt/body_weights.hpp": b["weights_sha256"],
            "tools/anchor_stress.py": fac["protocol"]["source_sha256"],
        },
        {"tools/" + k: v for k, v in demo["scripts"].items()},
    ):
        verify(refs)
    check = rep["protocol"]
    conditions = {c["case"]: c["group"] for c in anchor_check.cases()}
    require(
        check["split_sha256"] == h("split.json")
        and check["matrix_sha256"] == audit["matrix_sha256"]
        and check["cases"] == anchor_check.cases()
        and check["arms"] == list(anchor_check.ARMS)
        and check["source_sha256"] == digest(Path("tools/anchor_check.py").read_bytes())
        and rep["repeated"]
        and not rep["promote"]
        and all(r["group"] == conditions.get(r["case"]) for r in rep["rows"])
        and anchor_check.summarize(rep["rows"]) == rep["stats"],
        "Invalid replication",
    )
    comparison = rep["stats"]["all"]
    lite = comparison["lite"]
    require(
        rep["criterion_met"]
        == all(
            lite["passed"] > comparison[a]["passed"]
            and lite["fall"] <= comparison[a]["fall"]
            for a in ("confirm", "short")
        ),
        "Incorrect replication decision",
    )
    trace = read("trace")
    require(
        trace["posthoc"]
        and trace["repeated"]
        and not trace["promote"]
        and trace["replication_sha256"] == h("replication.json")
        and trace["source_sha256"] == digest(Path("tools/anchor_trace.py").read_bytes())
        and anchor_trace.summarize(trace["rows"], rep["rows"]) == trace["stats"],
        "Invalid post-hoc replay",
    )
    rows = records(files["scores.csv"])
    ix = {(r["actor"], r["case"]): r for r in rows}
    require(
        sum(r["ticks"] for r in rows) == audit["ticks"]
        and rp.aggregate(rows, events["episodes"]) == s["stats"]
        and edge.aggregate(e["rows"]) == e["stats"]
        and all(s[k] == v for k, v in rp.decide(s["stats"], e).items()),
        "Score reconstruction",
    )
    require(
        {(r["seed"], r["case"]) for r in e["rows"]}
        == {
            (seed, c["case"])
            for c in ev.matrix()
            if c["group"] in ev.GROUPS[:6]
            for seed in ev.SEEDS
        }
        and len(e["rows"]) == 60
        and all(
            all(
                v[key] == ix[arm + "_" + r["seed"], r["case"]][key]
                for key in ("passed", "fall", "stop")
            )
            for r in e["rows"]
            for arm, v in r["arms"].items()
        ),
        "Unpaired geometry",
    )
    require(
        fac["repeated"]
        and fac["protocol"]["links"] == {k: list(v) for k, v in stress.LINKS.items()}
        and stress.aggregate(fac["rows"]) == fac["stats"]
        and ab["repeated"]
        and split.summarize(ab["rows"]) == ab["stats"]
        and all(
            all(
                r["arms"][k][j] == ix[k + "_" + r["seed"], r["case"]][j]
                for j in ev.HASHES.values()
            )
            for r in ab["rows"]
            for k in ("short", "confirm")
        ),
        "Inconsistent decomposition",
    )
    require(
        len(post["episodes"]) == 48
        and post["protocol"]["branches"] == 203
        and len(post["negative"]) == 15
        and hold.aggregate(post["episodes"]) == post["summary"]
        and lag["replay_matches"] == 60
        and lag["summary_sha256"] == ev.PRIOR
        and len(lag["rows"]) == 90
        and b["cpp"]["ticks"] == 693887
        and b["cpp"]["reset_exact"]
        and b["cpp"]["peak_up_error"] < 1e-10
        and b["cpp"]["peak_support_error"] < 1e-10,
        "Model or handoff evidence",
    )
    require(
        demo["files"]["comparison.gif"] == h("comparison.gif")
        and demo["frames"] == demo["verification"]["frames"]
        and demo["roles"] == ["tide", "confirm", "anchor"]
        and len(demo["chapters"]) == 2
        and len(demo["episodes"]) == 6
        and all(
            all(
                ix[r["actor"], r["case"]][k] == r[k]
                for k in (*ev.HASHES.values(), "passed", "clean_pass", "fall", "ticks")
            )
            for r in demo["episodes"]
        ),
        "Mismatched animation",
    )
    timing = []
    require(bench["trials"], "Missing timing audit")
    for run in bench["trials"]:
        require(
            len(run["episodes"]) == 20
            and all(
                set(r["sha256"]) == set(ev.HASHES.values())
                and all(
                    ix[r["actor"], r["case"]][k] == v for k, v in r["sha256"].items()
                )
                for r in run["episodes"]
            ),
            "Changed timing inputs",
        )
        for k, n in (
            ("all", "全部调用"),
            ("preparation", "准备预案"),
            ("anchor_accepted", "确认并规划"),
        ):
            t = run["pooled"][k]["anchor"]
            require(t["n"] == 2 * run["unique_ticks"][k], "Wrong timing samples")
            timing.append(f"{n} {t['over_2ms']}/{t['n']}")
    fields = "case actor group passed clean_pass fall stop active_ms confirmations suppressed lagged".split()
    data = dict(
        audit=audit,
        files=FILES,
        failed=sum(not x for x in s["gates"].values()),
        stats=s["stats"],
        edge=e["stats"],
        points=edge.matched(e["rows"]),
        follow=follow(e["rows"]),
        results=[{k: r[k] for k in fields} for r in rows],
        stress=fac["stats"],
        split=ab["stats"],
        replication=rep["stats"],
        criterion=rep["criterion_met"],
        trace_stats=trace["stats"],
        traces=[
            dict(
                case=r["case"],
                seed=r["seed"],
                diff=r["diff"],
                outcome={
                    k: ("通过" if v["passed"] else "跌倒" if v["fall"] else "未通过")
                    for k, v in r["arms"].items()
                },
            )
            for r in trace["rows"]
        ],
        body={
            k: b["scores"]["holdout"][k]["angle_deg"]
            for k in ("first", "later", "alarm")
        },
        lag=lag["summary"]["jitter"],
        hold=post["summary"],
        timing="共享 WSL 中，Anchor 超过 2 ms 的调用占比为 "
        + "、".join(timing)
        + "。仅测控制器，未包含策略网络、通信与物理仿真，不能保证板端实时性。",
    )
    raw = json.dumps(
        data, ensure_ascii=False, allow_nan=False, separators=(",", ":")
    ).replace("<", "\\u003c")
    template = Path("tools/anchor_view.html").read_text(encoding="utf8")
    require(template.count("__ANCHOR_DATA__") == 1, "Broken template")
    return template.replace("__ANCHOR_DATA__", raw).encode()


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
    p.add_argument("--folder", type=Path, default=Path("review/g1-anchor"))
    p.add_argument(
        "--output", type=Path, default=Path("runs/g1_anchor/G1-Anchor-Review.zip")
    )
    args = p.parse_args()
    package(args.folder, args.output)
