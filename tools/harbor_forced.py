"""Complete the paired 6/0 ms treatment archive on Confluence's rest panel."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
from tempfile import TemporaryDirectory
from tools import eval_confluence as ec, confluence_review as cr
from tools.eval_bridge import ev, sha, check, require, write_json

OUT = Path("review/g1-harbor")


def measure(dst, v):
    try:
        return ec.metrics(dst, v, "cfbase")
    except ValueError as err:
        if str(err) != "Unpaired plan":
            raise
    # A cancelled request may be read early but must never be installed.
    # A terminal transition can occur with one post still in flight. Do
    # not synthesize an admission, or discard the fall that ended the run.
    r = ec.ep.metrics(dst, v, "pulse")
    d = ec.ac.columns(
        (dst / v["diag"]).read_bytes(),
        list(
            dict.fromkeys(
                [
                    "planPost",
                    "planRead",
                    "arrival_ms",
                    "packet",
                    "lag_ms",
                    "eta",
                    "adaptive",
                    "activeAlternate",
                    "useAlternate",
                    "useFeedback",
                    "mismatch",
                    "planAdmit",
                    "planDrop",
                ]
                + ec.b.FIELDS
                + list(ec.AUDIT)
            )
        ),
    )
    posts = np.flatnonzero(d["planPost"])
    reads = np.flatnonzero(d["planRead"])
    pending = r["unresolved"]
    n = len(reads)
    print(
        "exceptional posts",
        r["case"],
        r["actor"],
        posts,
        reads,
        r["ticks"],
        d["planDrop"][reads],
        flush=True,
    )
    require(
        n > 0
        and pending in (0, 1)
        and len(posts) == n + pending
        and (not pending or v["ticks"] <= posts[-1] + 3)
        and not np.any(d["activeAlternate"])
        and not np.any(d["mismatch"] * d["planAdmit"]),
        "Unexplained unpaired plan",
    )
    for t, end in zip(posts[:n], reads):
        require(
            end == t + 3
            or (
                t <= end < t + 3 and d["planDrop"][end] == 1 and not d["planAdmit"][end]
            ),
            "Bad early cancellation",
        )
    if pending:
        r["terminal_post_tick"] = int(posts[-1])
    r["preview"] = {k: float(d[k][reads[0]]) for k in ec.AUDIT}
    r["requests"] = []
    for j, t in enumerate(posts):
        ack, _ = ec.b.replay_choice("pulse", d["arrival_ms"], d["packet"], int(t))
        require(
            ack == [int(d[k][t]) for k in ec.b.FIELDS[:5]]
            and ack[0] >= 0
            and d["useFeedback"][t]
            and not d["useAlternate"][t],
            "Feedback echo",
        )
        if j < n:
            r["requests"].append(
                dict(
                    tick=int(t),
                    ack=ack,
                    bus=float(d["lag_ms"][t]),
                    eta=float(d["eta"][t]),
                    side=int(d["adaptive"][t]),
                    lead=int(d["cfLead"][reads[j]]),
                    drop=int(d["planDrop"][reads[j]]),
                )
            )
    return r


def collect(binary, targets, arms, jobs):
    schedule = ev.pv.old.timings()
    with (
        TemporaryDirectory(dir="/dev/shm", prefix="hp-") as folder,
        ThreadPoolExecutor(jobs) as pool,
    ):
        root = Path(folder)
        build, files, scenes = ec.prepare(root, targets)
        loader = build / "harbor"
        loader.mkdir()
        (loader / "g1_span_sim").symlink_to(binary)

        def trial(task):
            c, s, arm = task
            actor = arm + "_" + s
            with TemporaryDirectory(dir=root) as temp:
                dst = Path(temp)
                (dst / actor).mkdir()
                for f in files + [root / (c["course"] + ".mjb")]:
                    (dst / f.name).symlink_to(f)
                v = ev.sim.execute(loader, dst, actor, c, schedule, scenes)
                return measure(dst, v)

        rows = []
        tasks = [(c, s, arm) for c, s in targets for arm in arms]
        for i, row in enumerate(pool.map(trial, tasks), 1):
            rows.append(row)
            if i % 24 == 0:
                print(i, len(tasks), flush=True)
    return rows, scenes


def run(jobs=6):
    spec = cr.read("rest")["protocol"]
    targets = [(spec["cases"][k], s) for k, s in spec["pairs"]]
    require(len(targets) == 97, "Expected rest panel")
    native = sha(ec.BIN)
    check(ec.BIN, spec["native"])
    # Stress the known cancellation before the full batch. Preserve protocol order on disk.
    ordered = sorted(
        targets,
        key=lambda pair: (pair[0]["case"] != "gap259_offset-115_v79_stress", pair[1]),
    )
    result, scenes = collect(ec.BIN, ordered, ["cfzero"], jobs)
    keyed = {(r["case"], r["actor"].split("_")[-1]): r for r in result}
    rows = [keyed[c["case"], seed] for c, seed in targets]
    check(ec.BIN, native)
    sources = {
        p.as_posix(): sha(p)
        for p in [Path("tools/harbor_forced.py"), ec.OUT / "rest.json"]
    }
    OUT.mkdir(exist_ok=True)
    write_json(
        OUT / "forced.json",
        dict(native=native, sources=sources, scenes=scenes, rows=rows),
    )
    print(len(rows), sum(r["passed"] for r in rows))


if __name__ == "__main__":
    run()
