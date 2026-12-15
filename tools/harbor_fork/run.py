"""Run exactly one matched SIL episode, plus one serialized in-memory continuation."""

import argparse
import csv
import fcntl
import gzip
import hashlib
import io
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from tools.bridge_review import ROOT, digest, require, verify_sources
from tools.harbor_fork import review as audit
from tools.harbor_handoff import run as native
from tools.harbor_handoff.protocol import raw, save_once
from tools.harbor_wall import measure, run as wall

SIM = native.ev.sim
K = audit.K
BIN = (
    Path("/tmp/g1_harbor_fork/isolated/wall")
    / wall.BIN.parent.relative_to(wall.WORK / "build")
    / "g1_harbor_fork_sim"
)
OUT = audit.OUT


def sha(data):
    return hashlib.sha256(data).hexdigest()


def score(root, files, case, actor, scene):
    stride = SIM.pv.old.relay.prior.stride
    info = stride.old.score(files["csv"], case, scene["gaps_m"])
    v = stride.command_score(dict(case, **info, actor=actor))
    ticks = files["pose"].stat().st_size // 296 - 1
    require(
        files["pose"].stat().st_size == 296 * (ticks + 1) and K < ticks <= 3500,
        "Pose size",
    )
    v["ticks"] = ticks
    SIM.check_servo(raw(files["servo_file"]), "combined", ticks, v["stop"])
    drive = raw(files["drive_file"])
    require(
        drive["profile"] == "nominal"
        and drive["joint_ticks"] == ticks * 29
        and drive["invalid_inputs"] == drive["dynamic_clipped"] == 0
        and drive["peak_output_ratio"] <= 1.000001,
        "Drive",
    )
    for k, h in SIM.HASHES.items():
        v[k] = str(files[k].relative_to(root))
        v[h] = digest(files[k])
    return native.ep.metrics(root, v, "pulse")


def capture(root, directory, case, actor, scene):
    paths = {k: directory / (case["case"] + ext) for k, ext in SIM.FILES.items()}
    result = score(root, paths, case, actor, scene)
    physical = paths["csv"].read_bytes().splitlines()
    poses = paths["pose"].read_bytes()
    diag = paths["diag"].read_bytes().splitlines()
    header = diag[0].split(b",")
    omit = {header.index(k) for k in (b"solveUs", b"hCost")}
    cols = "planPost planRead planAge planAdmit planDrop stage leg".split()
    indices = [header.index(k.encode()) for k in cols]
    d = native.ac.columns(paths["csv"].read_bytes(), wall.OBS)
    d.update(native.ac.columns(paths["diag"].read_bytes(), native.FIELDS))
    with (directory / "audit.csv").open(encoding="ascii") as f:
        rows = list(csv.DictReader(f))
    require(
        len(rows) + K == len(diag) - 1 == len(physical) - 1 == result["ticks"],
        "Row count",
    )
    prefix = dict(
        csv=sha(b"\n".join(physical[: K + 1])),
        diag=sha(b"\n".join(diag[: K + 1])),
        pose=sha(poses[: (K + 1) * 296]),
    )
    pending = [int(t) for t in native.indices(d["planPost"]) if t < K]
    require(pending == [882, 2041] and d["planRead"][K] == 1, "Pending plan")
    for i, r in enumerate(rows, K):
        fields = diag[i + 1].split(b",")
        require(
            len(fields) == len(header)
            and int(r["packet"]) == int(d["packet_seq"][i])
            and int(r["sensor"]) == int(d["sensor_us"][i]),
            "Trace identity",
        )
        r.update(
            zip(
                "request read age admit drop stage leg".split(),
                [fields[j].decode() for j in indices],
                strict=True,
            )
        )
        r["csv"] = sha(physical[i + 1])
        r["pose"] = sha(poses[(i + 1) * 296 : (i + 2) * 296])
        r["diagnostic"] = sha(
            b",".join(v for j, v in enumerate(fields) if j not in omit)
        )
        r["support"] = (
            "".join(s[0].upper() for s in measure.phase(d, i)["loaded"]) or "-"
        )
        r["wall"] = (
            "".join(s[0].upper() for s in ("left", "right") if d[s + "_wall"][i]) or "-"
        )
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    payload = gzip.compress(stream.getvalue().encode("ascii"), mtime=0)
    return dict(
        prefix=prefix,
        pending=[pending[-1], K, int(d["planAge"][K])],
        trace=sha(payload),
        diagnostic_columns=len(header),
        ignored_timing=["solveUs", "hCost"],
        sensor_rows=len(rows),
        score={k: result[k] for k in audit.SCORE},
        read_events=result["events"],
        predict_max_us=float(d["hCost"].max()),
    ), payload


def run(mode):
    spec = audit.protocol()
    require(not list(OUT.glob(mode + "*")), "Existing experiment")
    prior = audit.verified_noop() if mode == "shadow" else None
    code = [
        audit.HERE / f
        for f in [
            "overlay.py",
            "CMakeLists.txt",
            "build.sh",
            "branch.hpp",
            "prefix_runner.hpp",
            "threads.cpp",
            "run.py",
            "review.py",
        ]
    ]
    code.extend(
        ROOT / p
        for p in [
            "tools/harbor_wall/run.py",
            "tools/harbor_wall/measure.py",
            "tools/harbor_handoff/run.py",
            "cpp_deploy/include/command_transport.hpp",
            "cpp_deploy/src/mujoco_backend.cpp",
            "tools/eval_span.py",
            "tools/eval_pulse.py",
        ]
    )
    sources = {p.relative_to(ROOT).as_posix(): digest(p) for p in code}
    native_sha = digest(BIN)
    if prior:
        require(
            prior["sources"] == sources and native_sha == prior["native"],
            "No-op build changed",
        )
    ref = raw(OUT.parent / "wall/267.json")
    verify_sources(raw(OUT.parent / "wall/build.json")["sources"])
    group = raw(OUT.parent / "wall/protocol.json")["groups"]["267"]
    require(
        digest(BIN.with_name("harbor_pack.inc"))
        == raw(OUT.parent / "wall/protocol.json")["pack"],
        "Predictors",
    )
    case = group["case"]
    actor = spec["actor"]
    preflight = native.check_resources()
    schedule = native.ev.pv.old.timings()
    with TemporaryDirectory(dir="/dev/shm", prefix="harbor-fork-") as tmp:
        root = Path(tmp)
        _, files, scenes = native.hc.ec.prepare(root, [(case, "s2")])
        assets = {p.name: digest(p) for p in files if p.name in ref["assets"]}
        require(
            scenes[case["course"]] == ref["scene"] and assets == ref["assets"],
            "Input assets",
        )
        loader = root / "isolated"
        loader.mkdir()
        (loader / "g1_span_sim").symlink_to(BIN)
        parent = root / actor
        parent.mkdir()
        require("G1_HARBOR_FORK" not in os.environ, "Do not inherit branch mode")
        os.environ["G1_HARBOR_FORK"] = mode
        try:
            SIM.execute(loader, root, actor, case, schedule, scenes)
        finally:
            del os.environ["G1_HARBOR_FORK"]
        normal, x = capture(root, parent, case, actor, ref["scene"])
        child, y = capture(root, parent / "child", case, actor, ref["scene"])
        scratch = sum(p.stat().st_size for p in parent.rglob("*") if p.is_file())
    require(native_sha == digest(BIN), "Executable changed")
    verify_sources(sources)
    summary = dict(
        mode=mode,
        protocol=audit.LOCK,
        sources=sources,
        native=native_sha,
        assets=assets,
        resources=preflight,
        scratch_logs_bytes=scratch,
        normal=normal,
        child=child,
        gate=digest(OUT / "noop-review.json") if prior else None,
        normal_deterministic=dict(trace=normal["trace"], score=normal["score"]),
    )
    used = sum(p.stat().st_size for p in OUT.rglob("*") if p.is_file())
    require(used + len(x) + len(y) + 1024**2 < spec["max_bytes"], "Storage budget")
    for label, data in (("normal", x), ("child", y)):
        with (OUT / f"{mode}-{label}.csv.gz").open("xb") as f:
            f.write(data)
    save_once(OUT / (mode + ".json"), summary)
    print(mode, "logs", scratch, "retained", len(x) + len(y), "bytes")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=("noop", "shadow"))
    arg = cli.parse_args().mode
    with (native.WORK / "handoff.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(arg)
