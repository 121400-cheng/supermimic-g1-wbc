"""Serialize a single local matched pair with passive per-joint taps. WSL only."""

import argparse
import csv
import fcntl
import io
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import mujoco as mj
import numpy as np

from tools.bridge_review import ROOT, digest, require, verify_sources
from tools.harbor_next import experiment as e
from tools.harbor_handoff.protocol import raw, save_once
from tools.harbor_response import records as rec

BUILD = Path(os.environ.get("RESPONSE_BUILD", "/tmp/g1_response_v2"))
BIN = BUILD / "probe" / e.BIN.parent.relative_to(e.BUILD) / "g1_response_sim"
LOCK = "18625ebfcfc8083fb109f335e563f745f693f7603045ba9966be6452c683d870"


def identity():
    require(
        digest(rec.DRIVE / "protocol.json") == LOCK and rec.frozen(), "Unfrozen plan"
    )
    src = {
        f.relative_to(ROOT).as_posix(): digest(f)
        for f in (
            rec.HERE / k
            for k in (
                "CMakeLists.txt",
                "overlay.py",
                "tap.hpp",
                "build.sh",
                "collect.py",
                "records.py",
            )
        )
    }
    return dict(native=digest(BIN), sources=src, protocol=LOCK, mujoco=mj.__version__)


def archive(folder, pair, receipt, arrays):
    buf = io.BytesIO()
    np.savez_compressed(buf, **arrays)
    path = folder / (pair + ".npz")
    with path.open("xb") as f:
        f.write(buf.getvalue())
    save_once(folder / (pair + ".json"), dict(receipt, sha256=digest(path)))


def audit_window(dir, case, start):
    with (dir / "audit.csv").open(encoding="ascii") as f:
        rows = list(csv.DictReader(f))
    n = start - rec.old.EDGE
    require(
        len(rows) >= n + rec.STEPS and int(rows[n]["tick"]) == start,
        "Incomplete late audit",
    )
    prefix = e.fork.sha(str(rows[:n]).encode())
    keys = "tick now sensor packet sent source rx_source seq applied_seq pre input policy tx rx applied post".split()
    return dict(
        prefix=prefix, rows=[{k: x[k] for k in keys} for x in rows[n : n + rec.STEPS]]
    )


def prepare(pair, loop):
    key, arm = pair.split("-")
    out = rec.LOOP if loop else rec.DRIVE
    out.mkdir(parents=True, exist_ok=True)
    require(
        not any((out / (pair + ext)).exists() for ext in (".json", ".npz")),
        "Existing archive",
    )
    ident = identity()
    if arm != "noop":
        gate = raw(rec.DRIVE / f"{key}-noop.json")
        require(
            gate["identity"] == ident
            and gate["verified_noop"]
            and gate["sha256"] == digest(rec.DRIVE / f"{key}-noop.npz"),
            "Need matching no-op",
        )
    if loop:
        require(arm == "half", "Loop defined on half-depth pairs only")
        base = raw(rec.DRIVE / (pair + ".json"))
        require(
            base["identity"] == ident
            and base["sha256"] == digest(rec.DRIVE / (pair + ".npz")),
            "Native trace mismatch",
        )
    source = raw(rec.old.OUT / f"{pair}.json")
    verify_sources(source["identity"]["sources"])
    plan = raw(rec.old.plan.OUT / "protocol.json")
    group = plan["groups"][key]
    case = group["case"]
    ref = raw(rec.old.plan.OUT / (key + ".json"))
    require(
        digest(BIN.with_name("harbor_pack.inc")) == plan["pack"]
        and mj.__version__ == source["identity"]["mujoco"]
        and not case["dynamic"]
        and not case["timed"],
        "Inputs changed",
    )
    verify_sources(raw(rec.old.plan.OUT / "build.json")["sources"])
    preflight = e.native.check_resources()
    with TemporaryDirectory(dir="/dev/shm", prefix="g1-response-") as work:
        root = Path(work)
        _, files, scenes = e.native.hc.ec.prepare(root, [(case, "s2")])
        require(
            scenes[case["course"]] == ref["scene"]
            and {f.name: digest(f) for f in files if f.name in ref["assets"]}
            == ref["assets"],
            "Inputs changed",
        )
        names = mj_names(root)
        loader = root / "isolated"
        loader.mkdir()
        (loader / "g1_span_sim").symlink_to(BIN)
        parent = root / e.ACTOR
        parent.mkdir()
        require(
            not {"G1_HARBOR_FORK", "HARBOR_PROBE", "HARBOR_LOCAL_PHYSICS"}.intersection(
                os.environ
            ),
            "Inherited control settings",
        )
        os.environ.update(
            G1_HARBOR_FORK="noop" if arm == "noop" else "shadow", HARBOR_PROBE=arm
        )

        def execute():
            e.SIM.execute(
                loader, root, e.ACTOR, case, e.native.ev.pv.old.timings(), scenes
            )

        extra = {}
        payload = {}
        try:
            if loop:
                from tools.harbor_response import worker

                extra, payload = worker.run(root, case, pair, names, execute)
            else:
                execute()
        finally:
            for var in ("G1_HARBOR_FORK", "HARBOR_PROBE", "HARBOR_LOCAL_PHYSICS"):
                os.environ.pop(var, None)
        audit = {}
        for side, dir in (("normal", parent), ("child", parent / "child")):
            matrix = np.fromfile(dir / "response.bin", "<f8").reshape(-1, 800)
            data = rec.layout(matrix)
            require(np.all(data["meta"][:, 6] == (side == "child")), "Wrong branch")
            audit[side] = audit_window(dir, case, rec.START[key])
            payload[side] = matrix
            if not loop:
                record, _, _ = e.extract(root, dir, group)
                require(
                    e.stable(record) == e.stable(source[side]),
                    "Historical branch drift",
                )
            else:
                with np.load(rec.DRIVE / (pair + ".npz")) as z:
                    require(
                        np.array_equal(z[side][:81], matrix[:81])
                        or (
                            np.array_equal(z[side][:80], matrix[:80])
                            and np.array_equal(z[side][80, :700], matrix[80, :700])
                        ),
                        "Prefix state drift",
                    )
                require(
                    base["audit"][side]["prefix"] == audit[side]["prefix"],
                    "Prefix audit drift",
                )
        if arm == "noop":
            a, b = payload["normal"], payload["child"]
            require(
                np.array_equal(np.delete(a, 6, axis=1), np.delete(b, 6, axis=1))
                and audit["normal"] == audit["child"],
                "No-op differed",
            )
        require(identity() == ident, "Changed collector")
    receipt = dict(
        pair=pair,
        identity=ident,
        resources=preflight,
        verified_noop=arm == "noop",
        joint_names=names,
        audit=audit,
        historical=digest(rec.old.OUT / (pair + ".json")),
        **extra,
    )
    archive(out, pair, receipt, payload)
    print(pair, "hybrid" if loop else "native", "verified", flush=True)


def mj_names(root):
    meta = dict(
        line.split("=", 1) for line in (root / "meta.txt").read_text().splitlines()
    )
    names = meta["joint_names"].split(",")
    require(len(names) == len(set(names)) == 29, "Joint names")
    return names


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("pair", choices=rec.PAIRS)
    cli.add_argument("--loop", action="store_true")
    args = cli.parse_args()
    e.native.WORK.mkdir(exist_ok=True, parents=True)
    with (e.native.WORK / "handoff.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        prepare(args.pair, args.loop)
