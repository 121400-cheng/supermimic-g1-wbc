"""Trigger a 16 ms link outage at each prescribed swing peak on historical data."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np

from tools import eval_accord as ev, pact_contact as pc
from tools.arc_toe import columns, prefix
from tools.step_data import check, sha
from tools.train_step import write_json
from tools.servo_stress import require

OUT = ev.REVIEW / "loss.json"
ARMS = ("strata", "release", "paired", "forecast", "accord")
PHASES = ("clean", "first", "second")
KEYS = ("passed", "clean_pass", "fall", "stop", "ticks", *ev.HASHES.values())


def schedule(hist, prior):
    by_case = {r["case"]: r for r in prior["protocol"]["cases"]}
    rows = []
    for r in hist["episodes"]:
        if not r["actor"].startswith("strata_") or r["group"] != "both":
            continue
        f = ev.prior_stage.ROOT / r["diag"]
        check(f, r["diag_sha256"])
        d = columns(f.read_bytes(), ["skip", "trigger", "rise"])
        start = np.flatnonzero((d["trigger"] >= 0) & (d["skip"] == 0))
        require(start.size > 0, "Historical plan missing")
        origin = int(start[0]) * 2
        peak = origin + 2 * round(d["rise"][start[0]] / 2)
        c = by_case[r["case"]]
        require(
            c["timed"] and c["dynamic"] and "--drop-at-ms" not in c["flags"],
            "Control changed",
        )
        for phase, at in zip(PHASES, [None, peak - 8, peak + 40], strict=True):
            rows.append(
                dict(
                    case=r["case"],
                    seed=r["actor"][-2:],
                    phase=phase,
                    origin_ms=origin,
                    at_ms=at,
                )
            )
    require(len(rows) == 30, "Outage schedule")
    return rows


def matched(rows, spec):
    ix = {(r["case"], r["seed"], r["phase"], r["arm"]): r for r in rows}
    require(
        len(rows) == len(ix) == len(spec) * len(ARMS) and len(spec) == 30, "Coverage"
    )
    for job in spec:
        for a in ARMS:
            k = (job["case"], job["seed"], job["phase"], a)
            r = ix[k]
            require(all(r[t] == v for t, v in job.items()), "Outage pairing")
            require(
                r["lost"] == (0 if job["at_ms"] is None else 8)
                and r["overlap"] <= r["lost"]
                and r["forced600"] <= r["after_high"],
                "Drop count",
            )
    result = {}
    for g in (*PHASES, "loss"):
        result[g] = {}
        for a in ARMS:
            b = [
                r
                for r in rows
                if r["arm"] == a
                and (r["phase"] != "clean" if g == "loss" else r["phase"] == g)
            ]
            before = [ix[r["case"], r["seed"], "clean", a] for r in b]
            result[g][a] = dict(
                n=len(b),
                **{
                    key: sum(r[key] for r in b)
                    for key in (
                        "passed",
                        "clean_pass",
                        "fall",
                        "stop",
                        "lost",
                        "overlap",
                        "forced600",
                        "after_high",
                        "above950",
                        "held",
                        "window_high",
                    )
                },
                added_fall=sum(
                    r["fall"] and not v["fall"] for r, v in zip(b, before, strict=True)
                ),
                avoided_fall=sum(
                    v["fall"] and not r["fall"] for r, v in zip(b, before, strict=True)
                ),
                max_age=max(r["max_age"] for r in b),
                peak=max(r["after_max"] for r in b),
                outage_peak=max(r["outage_peak"] for r in b),
            )
    return result


def run():
    spec = ev.read(ev.ROOT / "matrix.json")
    for k, h in spec["protocol"]["sources"].items():
        check(Path(k), h)
    check(ev.prior_stage.ROOT / "summary.json", ev.PRIOR)
    hist = ev.read(ev.prior_stage.ROOT / "summary.json")
    check(ev.prior_stage.ROOT / "matrix.json", hist["matrix_sha256"])
    prior = ev.read(ev.prior_stage.ROOT / "matrix.json")
    cases = {r["case"]: r for r in prior["protocol"]["cases"]}
    base = {(r["case"], r["actor"]): r for r in hist["episodes"]}
    switched = {
        (r["case"], r["seed"]): r["release"]
        for r in ev.read(Path("review/g1-pact/release.json"))["rows"]
    }
    jobs = schedule(hist, prior)
    plan = spec["protocol"]
    files = {
        "g1_span_sim": (ev.BUILD / "g1_accord_sim", plan["native"]["g1_accord_sim"]),
        "meta.txt": (
            ev.pv.old.OLD / "relay_s1/meta.txt",
            ev.pv.old.relay.prior.CONTROL_SHA,
        ),
    }
    for k, h in plan["models"].items():
        files[k + ".onnx"] = (
            Path("runs/g1_" + k.split("_")[0]) / "models" / k / "perceptive.onnx",
            h,
        )
    for k in jobs:
        name = cases[k["case"]]["course"]
        files[name + ".mjb"] = (
            ev.prior_stage.ROOT / (name + ".mjb"),
            prior["scenes"][name]["sha256"],
        )
    timing = ev.pv.old.timings()
    with (
        TemporaryDirectory(prefix="accord-loss-") as tmp,
        ThreadPoolExecutor(3) as pool,
    ):
        root = Path(tmp)
        for name, (src, h) in files.items():
            check(src, h)
            ev.stream(src, root / name)
            check(root / name, h)
        (root / "g1_span_sim").chmod(0o700)

        def batch(repeat):
            for phase in PHASES:
                folder = root / repeat / phase
                for a in ARMS:
                    for seed in ev.SEEDS:
                        (folder / (a + "_" + seed)).mkdir(parents=True)

            def evaluate(a, job):
                actor = a + "_" + job["seed"]
                c = cases[job["case"]].copy()
                t = job["at_ms"]
                if t is not None:
                    c["flags"] = [
                        *c["flags"],
                        "--drop-at-ms",
                        str(t),
                        "--drop-ms",
                        "16",
                    ]
                work = root / repeat / job["phase"]
                for file in files:
                    # Directories prepared before dispatch, no mutable shared policy state.
                    require((work / file).exists(), "Missing input")
                r = ev.sim.execute(root, work, actor, c, timing, prior["scenes"])
                original = base[c["case"], "strata_" + job["seed"]]
                if t is None and a == "release":
                    release = switched[c["case"], job["seed"]]
                    require(
                        all(
                            release[k] == r[k]
                            for k in (
                                "csv_sha256",
                                "pose_sha256",
                                "servo_sha256",
                                "drive_sha256",
                            )
                        ),
                        "Switched baseline",
                    )
                if t is None and a == "strata":
                    require(
                        all(
                            original[k] == r[k]
                            for k in (
                                "csv_sha256",
                                "pose_sha256",
                                "servo_sha256",
                                "drive_sha256",
                            )
                        ),
                        "Historical baseline",
                    )
                current = work / r["pose"]
                if t is not None:
                    old = root / repeat / "clean" / r["pose"]
                    prefix(
                        np.fromfile(old, "<f8").reshape(-1, 37),
                        np.fromfile(current, "<f8").reshape(-1, 37),
                        t // 2,
                    )
                d = columns((work / r["diag"]).read_bytes(), pc.DIAG)
                p = columns(
                    (work / r["csv"]).read_bytes(),
                    list(dict.fromkeys([*pc.OBS, "dropped"])),
                )
                pc.previous_stage.validate(d, "strata")
                m = pc.link(p, d, "fusion" if a in ("paired", "accord") else "strata")
                dropped = np.diff(p["dropped"], prepend=0)
                lost = np.flatnonzero(dropped > 0)
                require(
                    np.array_equal(
                        lost,
                        np.arange(t // 2, t // 2 + 8)
                        if t is not None
                        else np.array([], int),
                    ),
                    "Injection clock",
                )
                channels = pc.slew.channels(d, "out")
                step = np.abs(np.diff(channels, axis=0, prepend=np.zeros((1, 6)))).max(
                    axis=1
                )
                start = (t if t is not None else job["origin_ms"]) // 2
                window = step[start : start + 24] if t is not None else np.zeros(1)
                return dict(
                    job,
                    arm=a,
                    **{k: r[k] for k in KEYS},
                    lost=len(lost),
                    overlap=int((d["stage"][lost] > 0).sum()),
                    max_age=float(d["arrival_ms"][d["receiving"] > 0].max(initial=0)),
                    outage_peak=float(window.max()),
                    window_high=int((window > 0.95001).sum()),
                    held=int(((d["receiving"] > 0) & (d["fresh"] == 0)).sum()),
                    **{
                        k: m[k]
                        for k in ("after_max", "after_high", "above950", "forced600")
                    },
                )

            out = []
            for phase in PHASES:
                work = root / repeat / phase
                for name in files:
                    (work / name).symlink_to(root / name)
                futures = [
                    pool.submit(evaluate, a, j)
                    for a in ARMS
                    for j in jobs
                    if j["phase"] == phase
                ]
                out.extend(f.result() for f in futures)
                print(repeat, phase, len(out), flush=True)
            return out

        rows = batch("first")
        stats = matched(rows, jobs)
        require(rows == batch("second"), "Outage replay mismatch")
        write_json(
            OUT,
            dict(
                source_sha256=sha(Path(__file__)),
                matrix_sha256=sha(ev.ROOT / "matrix.json"),
                prior_summary_sha256=ev.PRIOR,
                schedule=jobs,
                rows=rows,
                stats=stats,
                repeated=True,
                promote=False,
            ),
        )
        print(stats["loss"])


if __name__ == "__main__":
    run()
