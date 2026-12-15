"""Only reproduce rejected observations. Preserve timing evidence before classification."""

import argparse
import fcntl
import os
from tempfile import TemporaryDirectory
from pathlib import Path

from tools.bridge_review import digest, verify_sources, require
from tools.harbor_fork import review
from tools.harbor_handoff.protocol import raw, save_once
from tools.harbor_next import experiment as e, protocol as p


def record(key, arm):
    p.locked()
    out = p.OUT / f"{key}-{arm}.json"
    fail = p.OUT / f"attempt-{key}-{arm}-01.json"
    require(
        fail.is_file()
        and raw(fail)["failure"] == "ValueError: Bad intervention order"
        and not out.exists(),
        "Only replay an existing order failure once",
    )
    gate = p.OUT / f"{key}-noop.json"
    base = raw(gate)
    identity = base["identity"]
    verify_sources(identity["sources"])
    require(
        identity["binary"] == digest(e.BIN)
        and identity["key"] == key
        and base["arm"] == "noop"
        and e.stable(base["normal"]) == e.stable(base["child"])
        and not any(base["first_change"].values()),
        "Invalid no-op gate",
    )
    g = e.wall.plan.locked()["groups"][key]
    case = g["case"]
    old = raw(e.wall.plan.OUT / (key + ".json"))
    require(
        not {"G1_HARBOR_FORK", "HARBOR_PROBE"}.intersection(os.environ),
        "Inherited probe",
    )
    preflight = e.native.check_resources()
    with TemporaryDirectory(dir="/dev/shm", prefix="g1-order-") as tmp:
        root = Path(tmp)
        _, assets, scenes = e.native.hc.ec.prepare(root, [(case, "s2")])
        require(
            scenes[case["course"]] == old["scene"]
            and {f.name: digest(f) for f in assets if f.name in old["assets"]}
            == old["assets"],
            "Different assets",
        )
        parent = root / e.ACTOR
        parent.mkdir()
        loader = root / "isolated"
        loader.mkdir()
        (loader / "g1_span_sim").symlink_to(e.BIN)
        os.environ.update(G1_HARBOR_FORK="shadow", HARBOR_PROBE=arm)
        try:
            e.SIM.execute(
                loader, root, e.ACTOR, case, e.native.ev.pv.old.timings(), scenes
            )
        finally:
            del os.environ["G1_HARBOR_FORK"], os.environ["HARBOR_PROBE"]
        normal, a, _ = e.extract(root, parent, g)
        child, b, payload = e.extract(root, parent / "child", g)
    require(
        e.stable(normal) == e.stable(base["normal"])
        and identity["binary"] == digest(e.BIN),
        "Parent drift",
    )
    verify_sources(identity["sources"])
    diffs = {
        k: review.first_difference(a, b, k)
        for k in [*review.CLOCK, *review.HASHES, "changed"]
        if k in a[0]
    }
    evidence = []
    for x, y in zip(a, b):
        i = int(x["tick"])
        fields = [k for k in diffs if x[k] != y[k]]
        if fields and i < g["entry"] + 36:
            evidence.append(dict(tick=i, packet=int(x["packet"]), different=fields))
    error = None
    try:
        e.certify(normal, child, a, b, g, arm, old)
    except ValueError as exc:
        error = str(exc)
    name = f"{key}-{arm}.npz"
    data = dict(
        identity=identity,
        resources=preflight,
        arm=arm,
        gate=digest(gate),
        normal=normal,
        child=child,
        first_change=diffs,
        matched_ticks=min(len(a), len(b)),
        trace=name,
        sha256=e.fork.sha(payload),
        diagnostic=dict(
            failed_attempt=digest(fail),
            collector=digest(Path(__file__)),
            error=error,
            evidence=evidence,
        ),
    )
    with (p.OUT / name).open("xb") as f:
        f.write(payload)
    save_once(out, data)
    print(key, arm, "original gate", error, "differences", diffs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("key", choices=p.GROUPS)
    parser.add_argument("arm", choices=p.ARMS[1:])
    arg = parser.parse_args()
    with (e.native.WORK / "handoff.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        record(arg.key, arg.arm)
