"""Small serial pairs against the original, unmodified entry rule."""

import argparse
import fcntl
from pathlib import Path
from tempfile import TemporaryDirectory

from tools.harbor_handoff import run as native, protocol as pr, review as rr
from tools.harbor_expiry import plan
from tools.bridge_review import ROOT, digest, require, verify_sources

BIN = Path(str(native.BIN).replace("g1_harbor_handoff", "g1_harbor_expiry"))


def execute(loader, root, files, scenes, schedule, item, case, archive):
    k = item["key"]
    seed = k.split("/")[-1]
    rows = []
    watch = None
    previous = None
    for arm in item["arms"]:
        r, d = native.simulate(loader, root, files, scenes, schedule, case, seed, arm)
        if arm == "hwatch":
            watch = d
        grants = native.indices(d["hScale"] < 1)
        first = grants[0] if grants else r["ticks"]
        base = (
            native.prefix(watch, first)
            if watch is not None
            else archive[k]["records"]["hpersist"]["prefix"]["watch"]
        )
        r["prefix"] = dict(tick=first, watch=base, actual=native.prefix(d, first))
        require(base == r["prefix"]["actual"], "Pre-entry divergence")
        if arm == "hpersist":
            if k in archive:
                require(
                    rr.same_motion(r, archive[k]["records"][arm]),
                    "Parent trajectory changed",
                )
            previous = d
        if arm == "hexpire":
            n = min(len(previous["tick"]), r["ticks"])
            edits = native.indices(previous["hScale"][:n] != d["hScale"][:n])
            end = edits[0] if edits else n
            r["until_release"] = dict(
                tick=end,
                latched=native.prefix(previous, end),
                candidate=native.prefix(d, end),
            )
            require(
                r["until_release"]["latched"] == r["until_release"]["candidate"],
                "Pre-expiry divergence",
            )
        rows.append(r)
        print(
            k,
            arm,
            r["passed"],
            r["clean_pass"],
            r["fall"],
            int(d["hApplied"].sum()),
            flush=True,
        )
    return rows


def run(batch):
    spec = plan.locked()
    group = [p for p in spec["pairs"] if p["batch"] == batch]
    require(len(group) == 2, "Unknown batch")
    out = plan.OUT / (batch + ".json")
    require(not out.exists(), "Already archived")
    sources = {
        p.relative_to(ROOT).as_posix(): digest(p)
        for p in [
            plan.OUT / "protocol.json",
            *(
                plan.HERE / f
                for f in (
                    "build.sh",
                    "plan.py",
                    "overlay.py",
                    "CMakeLists.txt",
                    "run.py",
                    "expiry.hpp",
                )
            ),
        ]
    }
    verify_sources(pr.raw(pr.OUT / "build.json")["sources"])
    require(
        digest(BIN.with_name("harbor_pack.inc")) == spec["pack"],
        "Prediction parameters",
    )
    build = dict(native=digest(BIN), sources=sources)
    pr.save_once(plan.OUT / "build.json", build)
    original = plan.originals()
    state = native.check_resources()
    schedule = native.ev.pv.old.timings()
    targets = [(spec["cases"][c], s) for r in group for c, s in [r["key"].split("/")]]
    rows = []
    with TemporaryDirectory(dir="/dev/shm", prefix="harbor-expiry-") as tmp:
        root = Path(tmp)
        _, files, scenes = native.hc.ec.prepare(root, targets)
        loader = root / "control"
        loader.mkdir()
        (loader / "g1_span_sim").symlink_to(BIN)
        for p, (case, _) in zip(group, targets, strict=True):
            rows.extend(
                execute(loader, root, files, scenes, schedule, p, case, original)
            )
    verify_sources(sources)
    require(build["native"] == digest(BIN), "Executable changed")
    pr.save_once(
        out,
        dict(
            batch=batch,
            resources=state,
            build=digest(plan.OUT / "build.json"),
            scenes=scenes,
            rows=rows,
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("batch")
    name = parser.parse_args().batch
    with (native.WORK / "handoff.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(name)
