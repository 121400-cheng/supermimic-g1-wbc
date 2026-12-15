"""Small serialized, immutable handoff batches. Linux MuJoCo runner only."""

import argparse
import fcntl
from hashlib import sha256
import os
from pathlib import Path
from shutil import disk_usage
from tempfile import TemporaryDirectory
import time

import numpy as np
from tools import harbor_contact_run as hc, bridge_review as br
from tools.harbor_handoff import protocol as pr
from tools.eval_bridge import ev, ep, ac, require

WORK = Path("/tmp/g1_harbor_handoff")
BIN = (
    WORK
    / "build/bridge/guard/pulse/accord/pact/strata/tempo/landing/anchor/runner/g1_harbor_handoff_sim"
)
FIELDS = list(
    dict.fromkeys(
        hc.DIAG + "planRead planDrop solveUs mismatch planLead packet".split()
    )
)
# Sensor fields through the decision tick. Output and physics through the preceding tick.
CURRENT = (
    hc.raw.DIAG
    + hc.bd.COLUMNS
    + [
        "hLong",
        "hShort",
        "hBlend",
        "hLatch",
        "hLocal",
        "planAdmit",
        "planPost",
        "packet",
    ]
)
PREVIOUS = hc.OBS + ["stance", "waist", "hScale", "hApplied"]


def check_resources():
    def stat():
        v = list(map(int, Path("/proc/stat").read_text().splitlines()[0].split()[1:9]))
        return np.array([sum(v), v[3] + v[4]])

    a = stat()
    time.sleep(0.6)
    elapsed, idle = stat() - a
    jobs = []
    for path in Path("/proc").glob("[0-9]*/comm"):
        try:
            name = path.read_text().strip()
        except (OSError, UnicodeError):
            continue
        if name.startswith(("g1_", "mujoco")):
            jobs.append(name)
    free = disk_usage("/dev/shm").free
    mem = int(Path("/proc/meminfo").read_text().split("MemAvailable:")[1].split()[0])
    state = dict(
        other_simulators=jobs,
        idle_fraction=float(idle / max(1, elapsed)),
        shm_bytes=free,
        available_kib=mem,
        cpu_count=os.cpu_count(),
        load1=os.getloadavg()[0],
    )
    print("Preflight", state, flush=True)
    require(
        not jobs
        and state["idle_fraction"] > 0.50
        and mem > 3 * 1024**2
        and free > 2 * 1024**3,
        "Pause for other workloads",
    )
    return state


def prefix(d, stop):
    h = sha256()
    for names, end in ((CURRENT, stop + 1), (PREVIOUS, stop)):
        for key in names:
            h.update(key.encode() + b"\0")
            h.update(np.asarray(d[key][:end], dtype="<f8").tobytes())
    return h.hexdigest()


def indices(mask):
    return np.flatnonzero(mask).tolist()


def interval(d, t, end):
    n = min(96, end - t)
    ix = slice(t, t + n)
    require(
        t >= 7
        and d["planPost"][t - 3]
        and d["planAge"][t] == 6
        and d["adaptive"][t - 3] == d["leg"][t]
        and np.array_equal(d["hLocal"][ix], np.arange(n)),
        "Handoff clock",
    )
    p = d["hBlend"][ix]
    require(
        np.isfinite(p).all()
        and np.all((0 <= p) & (p <= 1))
        and np.allclose(
            p, 0.25 * d["hLong"][ix] + 0.75 * d["hShort"][ix], atol=1e-9, rtol=0
        ),
        "Prediction mismatch",
    )
    # Force may enter this recorder only after the simulator process exits.
    f = np.stack(
        [d[k][t - 6 : t + 100] for k in ("left_support_fz", "right_support_fz")], axis=1
    )
    require(np.isfinite(f).all() and (f >= 0).all(), "Bad load")
    above = f > 60.0
    stable = (
        above[6:]
        & (np.lib.stride_tricks.sliding_window_view(above, 7, axis=0).sum(axis=-1) >= 5)
    ).all(axis=1)

    def runs(v):
        return np.packbits(v).tobytes().hex()

    info = dict(
        t=t,
        side=int(d["leg"][t]),
        length=end - t,
        n=n,
        probability=[round(float(v), 10) for v in p],
        truth=runs(stable),
        truth_count=len(stable),
        peak_n=float(f[6:].max()),
        ds_ms=2 * int(stable.sum()),
        warning=indices(d["hLatch"][t:end] > 0)[:1],
        grant=indices(d["hScale"][t:end] < 1)[:1],
        applied=runs(d["hApplied"][t:end] > 0),
        cost_us=[round(float(v), 4) for v in d["hCost"][t:end]],
        scale=[round(float(v), 9) for v in d["hScale"][t:end]],
    )
    return info


def simulate(loader, root, files, scenes, schedule, case, seed, arm):
    actor = arm + "_" + seed
    with TemporaryDirectory(dir=root) as f:
        dst = Path(f)
        (dst / actor).mkdir()
        for p in files + [root / (case["course"] + ".mjb")]:
            (dst / p.name).symlink_to(p)
        value = ev.sim.execute(loader, dst, actor, case, schedule, scenes)
        row = ep.metrics(dst, value, "pulse")
        d = ac.columns((dst / value["diag"]).read_bytes(), FIELDS)
        d.update(ac.columns((dst / value["csv"]).read_bytes(), hc.OBS))
    require(
        not d["hReject"].any()
        and not (d["mismatch"] * d["planAdmit"]).any()
        and np.allclose(d["t"], 0.002 * (1 + d["tick"]), atol=1e-8, rtol=0)
        and np.array_equal(
            d["hApplied"], (d["hScale"] < 1) & ((d["stance"] > 0) | (d["waist"] > 0))
        )
        and not np.any((d["hScale"] != 1) & (d["stage"] == 0)),
        "Controller authorization",
    )
    posted = indices(d["planPost"])
    reads = indices(d["planRead"])
    require(len(posted) == len(reads) + row["unresolved"], "Post count")
    windows = []
    for t in indices(d["planAdmit"]):
        cut = indices(d["stage"][t:] == 0)
        end = t + cut[0] if cut else row["ticks"]
        windows.append(interval(d, t, end))
    require(
        len(windows) == row["plans"]
        and sum(w["length"] for w in windows) == int((d["stage"] > 0).sum()),
        "Stage duration",
    )
    record = {
        key: row[key]
        for key in (
            "actor",
            "case",
            "ticks",
            "passed",
            "clean_pass",
            "fall",
            "wall",
            "pit",
            "stop",
            "window_rmse",
            "above950",
            "end_x_m",
            "diag_sha256",
            "events",
            *br.PHYSICAL,
        )
    }
    record.update(windows=windows, posts=posted)
    return record, d


def simulate_pair(loader, root, files, scenes, schedule, item, case):
    _, seed = item["key"].split("/")
    rows = []
    watch = None
    for arm in item["arms"]:
        r, d = simulate(loader, root, files, scenes, schedule, case, seed, arm)
        if arm == "hwatch":
            watch = d
        scaled = indices(d["hScale"] < 1)
        stop = scaled[0] if scaled else r["ticks"]
        require(stop <= len(watch["t"]), "Missing baseline")
        r["prefix"] = dict(tick=stop, watch=prefix(watch, stop), actual=prefix(d, stop))
        require(
            r["prefix"]["watch"] == r["prefix"]["actual"], "Diverged before permission"
        )
        rows.append(r)
        print(
            item["key"],
            arm,
            "pass",
            r["passed"],
            "fall",
            r["fall"],
            "first",
            scaled[:1],
            flush=True,
        )
    return rows


def run(batch):
    plan = pr.locked()
    group = [p for p in plan["pairs"] if p["batch"] == batch]
    require(1 <= len(group) <= 3, "Unknown or oversized batch")
    dest = pr.OUT / (batch + ".json")
    require(not dest.exists(), "Batch already archived")
    resources = check_resources()
    targets = [
        (plan["cases"][k], seed) for p in group for k, seed in [p["key"].split("/")]
    ]
    require(
        br.digest(BIN.with_name("harbor_pack.inc")) == plan["pack"],
        "Different predictors",
    )
    inputs = [
        pr.HERE / name
        for name in (
            "protocol.py",
            "grant.hpp",
            "run.py",
            "overlay.py",
            "build.sh",
            "CMakeLists.txt",
        )
    ]
    inputs += [
        Path("tools") / name
        for name in (
            "eval_confluence.py",
            "eval_pulse.py",
            "harbor_contact_run.py",
            "pulse_rt/dispatch.hpp",
            "bridge_rt/overlay.py",
        )
    ]
    inputs.append(pr.OUT / "protocol.json")
    sources = {
        p.resolve().relative_to(br.ROOT).as_posix(): br.digest(p) for p in inputs
    }
    native = br.digest(BIN)
    pr.save_once(pr.OUT / "build.json", dict(native=native, sources=sources))
    schedule = ev.pv.old.timings()
    rows = []
    with TemporaryDirectory(dir="/dev/shm", prefix="harbor-handoff-") as tmp:
        root = Path(tmp)
        _, files, scenes = hc.ec.prepare(root, targets)
        loader = root / "handoff"
        loader.mkdir()
        (loader / "g1_span_sim").symlink_to(BIN)
        for item, (case, seed) in zip(group, targets, strict=True):
            rows.extend(
                simulate_pair(loader, root, files, scenes, schedule, item, case)
            )
    br.verify_sources(sources)
    require(native == br.digest(BIN), "Recompiled during execution")
    doc = dict(
        batch=batch,
        build=br.digest(pr.OUT / "build.json"),
        resources=resources,
        scenes=scenes,
        rows=rows,
    )
    pr.save_once(dest, doc)
    print("Saved", dest, br.digest(dest))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("batch")
    args = parser.parse_args()
    with (WORK / "handoff.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args.batch)
