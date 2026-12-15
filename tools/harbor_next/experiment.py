"""Run one serialized Linux SIL pair. The archived gate is mandatory."""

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
from tools.harbor_fork import run as fork, review
from tools.harbor_fork.compare import packets
from tools.harbor_handoff.protocol import raw, save_once
from tools.harbor_next import protocol as p
from tools.harbor_wall import measure, run as wall
from tools.strata_slew import channels

native = wall.native
SIM = fork.SIM
BUILD = Path(os.environ.get("HARBOR_PROBE_BUILD", "/tmp/g1_harbor_probe_v1"))
BIN = (
    BUILD
    / "isolation/wall"
    / wall.BIN.parent.relative_to(wall.WORK / "build")
    / "g1_intervention_sim"
)
ACTOR = "hexpire_s2"


def extract(root, folder, g):
    case = g["case"]
    paths = {k: folder / (case["case"] + ext) for k, ext in SIM.FILES.items()}
    score = fork.score(root, paths, case, ACTOR, g["scene"])
    with (folder / "audit.csv").open(encoding="ascii") as f:
        rows = list(csv.DictReader(f))
    t = score["ticks"]
    linked = packets(rows, p.EDGE, t)
    require(
        all(
            r["split_tasks"] == "1"
            and r["nstate"] == "363"
            and r["prefix_replies"] == rows[0]["prefix_replies"]
            for r in rows
        )
        and int(rows[0]["prefix_replies"]) > 0
        and all(a["post"] == b["pre"] for a, b in zip(rows, rows[1:])),
        "Broken replay",
    )
    diag = paths["diag"].read_bytes()
    keep = set(native.FIELDS) | set("packet receiving leg out_h out_k out_a".split())
    d = native.ac.columns(diag, sorted(keep))
    d.update(native.ac.columns(paths["csv"].read_bytes(), wall.OBS))
    pose = np.fromfile(paths["pose"], "<f8").reshape(-1, 37)
    require(
        len(pose) == t + 1
        and np.allclose(pose[1:, 0], (1 + np.arange(t)) * 0.002, rtol=0, atol=1e-8)
        and not d["hReject"].any()
        and not (d["mismatch"] * d["planAdmit"]).any()
        and np.all(d["stage"][d["hScale"] < 1] > 0)
        and native.prefix(d, g["entry"]) == g["prefix"],
        "Authority, clock or input drift",
    )
    delta = np.diff(channels(d, "out"), axis=0, prepend=np.zeros((1, 6)))
    jumps = native.indices(abs(delta).max(axis=1) > 0.95001)
    require(len(jumps) == score["above950"], "Jump mismatch")
    read = native.indices(d["planAdmit"])
    first = read[0]
    walls = native.indices((d["left_wall"] > 0) | (d["right_wall"] > 0))
    first_wall = measure.first_wall(d)
    require(bool(walls) == score["wall"], "Wall mismatch")
    low = native.indices(d["hBlend"][g["entry"] : first + 96] < 0.5)
    envelope = [[i, float(d["hScale"][i])] for i in native.indices(d["hScale"] < 1)]
    peak = max(
        float(d[s + "_support_fz"][first : first + 100].max()) for s in measure.SIDES
    )
    # Bind diagnostics excluding the two wall-clock cost columns.
    lines = diag.splitlines()
    cols = lines[0].split(b",")
    ignore = {cols.index(k) for k in (b"hCost", b"solveUs")}
    normalized = b"\n".join(
        b",".join(x for i, x in enumerate(line.split(b",")) if i not in ignore)
        for line in lines
    )
    outcome = dict(
        score={k: score[k] for k in review.SCORE},
        linked=linked,
        audit=fork.sha((folder / "audit.csv").read_bytes()),
        diag=fork.sha(normalized),
        pre=rows[0]["pre"],
        prefix_replies=int(rows[0]["prefix_replies"]),
        grant_probability=float(d["hBlend"][g["entry"]]),
        release=g["entry"] + low[0] if low else first + 96,
        envelope=envelope,
        receipts=measure.arrivals(d),
        admissions=read,
        posts=native.indices(d["planPost"]),
        events=score["events"],
        jumps=jumps,
        walls=walls,
        first_side=measure.SIDES[first_wall[1]] if first_wall else None,
        peak_n=peak,
    )
    keys = "left_support_fz right_support_fz left_wall right_wall hScale hApplied packet hBlend".split()
    buf = io.BytesIO()
    np.savez_compressed(buf, pose=pose, **{k: d[k] for k in keys})
    return outcome, rows, buf.getvalue()


def stable(result):
    return {k: v for k, v in result.items() if k != "events"}


def certify(parent, child, a, b, g, arm, ref):
    base = ref["rows"]["hexpire"]
    require(
        all(v == base[k] for k, v in parent["score"].items())
        and parent["peak_n"] == base["peak_n"]
        and parent["release"] == base["release"]
        and parent["receipts"] == base["rx"],
        "Baseline mismatch",
    )
    diff = {
        k: review.first_difference(a, b, k)
        for k in [
            *review.CLOCK,
            "pre",
            "input",
            "policy",
            "tx",
            "rx",
            "applied",
            "post",
            "changed",
        ]
    }
    require(
        all(diff[k] is None for k in review.CLOCK)
        and parent["pre"] == child["pre"]
        and parent["prefix_replies"] == child["prefix_replies"]
        and parent["grant_probability"] == child["grant_probability"]
        and all(r["shadow"] == "0" and r["changed"] == "0" for r in a)
        and all(int(r["shadow"]) == (arm != "noop") for r in b),
        "Mismatched fork or exogenous clock",
    )
    if arm == "noop":
        require(a == b and stable(parent) == stable(child), "No-op diverged")
    else:
        first = g["entry"] if arm == "half" else parent["release"]
        require(
            diff["changed"] == first
            and diff["tx"] is not None
            and first
            <= diff["tx"]
            <= diff["rx"]
            <= diff["applied"]
            == diff["post"]
            < diff["input"],
            "Bad intervention order",
        )
        x, y = [dict(v["envelope"]) for v in (parent, child)]
        require(min(x) == min(y) == g["entry"], "Different grants")
        if arm == "half":
            require(
                abs((1 - y[first]) - 0.5 * (1 - x[first])) < 1e-8, "Half not applied"
            )
        else:
            require(
                all(y[i] == x[i] for i in range(g["entry"], first))
                and child["release"] == first
                and y[first] == x[first + 1],
                "Fast withdrawal drift",
            )
    return diff


def collect(key, arm):
    spec = p.locked()
    receipt = p.OUT / f"{key}-{arm}.json"
    require(not receipt.exists(), "Pair already archived")
    group = wall.plan.locked()["groups"][key]
    ref = raw(wall.plan.OUT / (key + ".json"))
    original = raw(wall.plan.OUT / "build.json")
    verify_sources(original["sources"])
    verify_sources(raw(review.OUT / "noop.json")["sources"])
    require(
        mj.__version__ == original["mujoco"]
        and digest(BIN.with_name("harbor_pack.inc")) == wall.plan.locked()["pack"],
        "Environment drift",
    )
    files = [
        p.HERE / name
        for name in (
            "experiment.py",
            "protocol.py",
            "overlay.py",
            "build.sh",
            "CMakeLists.txt",
        )
    ]
    files.extend([p.OUT / "protocol.json", review.HERE / "compare.py"])
    sources = {f.relative_to(ROOT).as_posix(): digest(f) for f in files}
    identity = dict(
        sources=sources,
        binary=digest(BIN),
        mujoco=mj.__version__,
        seed=spec["cases"][key]["seed"],
        key=key,
    )
    gate = None
    if arm != "noop":
        path = p.OUT / f"{key}-noop.json"
        prior = raw(path)
        require(
            prior["identity"] == identity
            and prior["arm"] == "noop"
            and stable(prior["normal"]) == stable(prior["child"])
            and not any(prior["first_change"].values()),
            "Need a matching no-op first",
        )
        gate = digest(path)
    case = group["case"]
    require(
        "G1_HARBOR_FORK" not in os.environ and "HARBOR_PROBE" not in os.environ,
        "Inherited mode",
    )
    resources = native.check_resources()
    with TemporaryDirectory(dir="/dev/shm", prefix="g1-grant-") as tmp:
        root = Path(tmp)
        _, assets, scenes = native.hc.ec.prepare(root, [(case, "s2")])
        require(
            scenes[case["course"]] == ref["scene"]
            and {f.name: digest(f) for f in assets if f.name in ref["assets"]}
            == ref["assets"],
            "Assets changed",
        )
        loader = root / "isolated"
        loader.mkdir()
        (loader / "g1_span_sim").symlink_to(BIN)
        parent = root / ACTOR
        parent.mkdir()
        os.environ.update(
            G1_HARBOR_FORK="noop" if arm == "noop" else "shadow", HARBOR_PROBE=arm
        )
        try:
            SIM.execute(loader, root, ACTOR, case, native.ev.pv.old.timings(), scenes)
        finally:
            del os.environ["G1_HARBOR_FORK"], os.environ["HARBOR_PROBE"]
        normal, a, x = extract(root, parent, group)
        child, b, y = extract(root, parent / "child", group)
        diff = certify(normal, child, a, b, group, arm, ref)
        if gate:
            require(
                stable(normal) == stable(prior["normal"]), "Changed normal trajectory"
            )
        else:
            require(x == y, "No-op payload differs")
        require(identity["binary"] == digest(BIN), "Changed native runner")
        verify_sources(sources)
    name = f"{key}-" + ("base" if arm == "noop" else arm) + ".npz"
    payload = x if arm == "noop" else y
    data = dict(
        identity=identity,
        resources=resources,
        arm=arm,
        gate=gate,
        normal=normal,
        child=child,
        first_change=diff,
        matched_ticks=min(len(a), len(b)),
        trace=name,
        sha256=fork.sha(payload),
    )
    with (p.OUT / name).open("xb") as f:
        f.write(payload)
    save_once(receipt, data)
    print(
        key,
        arm,
        "accepted audit",
        diff["applied"],
        "wall",
        child["walls"][:1],
        "fall",
        child["score"]["fall"],
        "passed",
        child["score"]["passed"],
        "jumps",
        len(child["jumps"]),
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=p.GROUPS)
    parser.add_argument("arm", choices=p.ARMS)
    args = parser.parse_args()
    native.WORK.mkdir(exist_ok=True, parents=True)
    with (native.WORK / "handoff.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        collect(args.case, args.arm)
