"""Controlled replay and bitwise parity tests for the G1 Pulse SIL."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import argparse
import tempfile
import numpy as np
from tools import eval_accord as ev, accord_contact as ac
from tools.pulse_rt.overlay import FIELDS
from tools.step_data import check, sha
from tools.servo_stress import require
from tools.train_step import write_json

ROOT = Path("/tmp/g1_pulse")
RUNNER = ROOT / "build/accord/pact/strata/tempo/landing/anchor/runner"
REVIEW = Path("review/g1-pulse")
ARMS = ("mirror", "driveonly", "defer", "advance", "pulse", "tail", "stall")
LIMIT = dict(mirror=0, driveonly=0, defer=6, advance=6, pulse=6, tail=10, stall=16)
PHYSICAL = ("csv_sha256", "servo_sha256", "pose_sha256", "drive_sha256")
SUMMARY = "bfdc8ac743f0c25d726b1136b8090220692045a72a127c722195b4a6eae04f6c"


def prepare(root):
    check(ev.ROOT / "summary.json", SUMMARY)
    prior = ev.read(ev.ROOT / "summary.json")
    check(ev.ROOT / "matrix.json", prior["matrix_sha256"])
    spec = ev.read(ev.ROOT / "matrix.json")
    plan = spec["protocol"]
    for name, digest in plan["sources"].items():
        check(Path(name), digest)
    files = {
        "meta.txt": (
            ev.pv.old.OLD / "relay_s1/meta.txt",
            ev.pv.old.relay.prior.CONTROL_SHA,
        )
    }
    for name, h in plan["models"].items():
        files[name + ".onnx"] = (
            Path("runs/g1_" + name.split("_")[0]) / "models" / name / "perceptive.onnx",
            h,
        )
    for c in plan["cases"]:
        k = c["course"]
        files[k + ".mjb"] = (ev.ROOT / (k + ".mjb"), spec["scenes"][k]["sha256"])
    for name, (src, h) in files.items():
        check(src, h)
        if src.is_absolute():
            (root / name).symlink_to(src)
        else:
            ev.stream(src, root / name)
    (root / "g1_span_sim").symlink_to(RUNNER / "g1_pulse_sim")
    return spec, {(r["actor"], r["case"]): r for r in prior["episodes"]}


def metrics(dst, v, arm):
    d = ac.columns((dst / v["diag"]).read_bytes(), ac.DIAG + FIELDS)
    obs = ac.columns((dst / v["csv"]).read_bytes(), ac.OBS)
    pose = np.fromfile(dst / v["pose"], "<f8").reshape(-1, 37)
    require(np.array_equal(d["tick"], np.arange(v["ticks"])), "Clock mismatch")
    start = (d["stage"] > 0) & (d["elapsed"] == 0)
    admission = d["planAdmit"] > 0
    pending = np.cumsum(d["planPost"] - d["planRead"])
    require(
        np.all((pending == 0) | (pending == 1))
        and np.array_equal(admission, start)
        and np.all(d["planRead"] == admission + (d["planDrop"] > 0).astype(int))
        and np.all(d["planAge"][start] <= 10)
        and not np.any((d["planDrop"] > 0) & start),
        "Async contract",
    )
    if arm in LIMIT:
        require(np.all(d["planAge"][start] == LIMIT[arm]), "Replay delay")
    require(
        np.all(
            d["feedbackOn"][d["stage"] > 0]
            == (arm in ("driveonly", "pulse", "tail", "stall", "worker"))
        ),
        "Feedback mismatch",
    )
    link = ac.pc.link(obs, d, "fusion")
    # ETA in the original alarm channel may be absent at adoption.
    at = np.flatnonzero(start)
    for i in at:
        j = i - int(d["planAge"][i] / 2)
        require(
            j >= 0 and d["planPost"][j] and d["adaptive"][j] == d["leg"][i],
            "Wrong source",
        )
        d["eta"][i] = d["eta"][j] - d["planAge"][i]
    tr = ac.tracking(d, pose, start)
    if arm == "stall":
        require(not np.any(start) and not link["rx_ticks"], "Expired result installed")
    return dict(
        **{
            k: v[k]
            for k in (
                "case",
                "group",
                "actor",
                "ticks",
                "passed",
                "clean_pass",
                "fall",
                "stop",
                "wall",
                "pit",
                "end_x_m",
                *ev.HASHES.values(),
            )
        },
        **{
            k: link[k]
            for k in (
                "rx_ticks",
                "after_high",
                "above950",
                "forced600",
                "avoidable600",
                "after_max",
                "reclip",
                "tx_veto",
            )
        },
        **tr,
        plans=len(at),
        first_ms=int(2 * at[0]) if len(at) else None,
        posted=int(d["planPost"].sum()),
        blocked=int(d["planBlocked"].sum()),
        unresolved=int(pending[-1]),
        drops=[int((d["planDrop"] == k).sum()) for k in range(1, 5)],
        events=[
            dict(
                tick=int(i),
                age=int(d["planAge"][i]),
                reason=int(d["planDrop"][i]),
                solver_us=float(d["solveUs"][i]),
            )
            for i in np.flatnonzero(d["planRead"])
        ],
    )


def run(jobs, smoke):
    binary = RUNNER / "g1_pulse_sim"
    native = sha(binary)
    source = {
        str(f): sha(f)
        for f in [
            Path(__file__),
            *sorted(Path("tools/pulse_rt").glob("*.*")),
            Path("tools/accord_timing/probe.hpp"),
        ]
    }
    schedule = ev.pv.old.timings()
    rows = []
    with (
        tempfile.TemporaryDirectory(prefix="pulse-", dir="/dev/shm") as tmp,
        ThreadPoolExecutor(jobs) as pool,
    ):
        root = Path(tmp)
        spec, ref = prepare(root)
        cases = spec["protocol"]["cases"]
        if smoke:
            cases = cases[13:15] + cases[17:18]
        for arm in ARMS:

            def trial(pair):
                c, s = pair
                actor = arm + "_" + s
                with tempfile.TemporaryDirectory(dir=root) as sub:
                    dst = Path(sub)
                    for f in root.iterdir():
                        if f.is_symlink() or f.is_file():
                            (dst / f.name).symlink_to(f)
                    (dst / actor).mkdir()
                    v = ev.sim.execute(root, dst, actor, c, schedule, spec["scenes"])
                    row = metrics(dst, v, arm)
                    if arm == "mirror":
                        baseline = ref["accord_" + s, c["case"]]
                        require(
                            all(v[k] == baseline[k] for k in PHYSICAL),
                            "Parity " + s + " " + v["case"],
                        )
                    return row

            group = list(pool.map(trial, [(c, s) for c in cases for s in ev.SEEDS]))
            rows.extend(group)
            print(
                arm,
                len(group),
                {
                    k: sum(r[k] for r in group)
                    for k in ("passed", "fall", "plans", "posted", "above950")
                },
                flush=True,
            )
            check(binary, native)
            for name, digest in source.items():
                check(Path(name), digest)
            if not smoke:
                write_json(ROOT / (arm + ".json"), dict(native=native, rows=group))
    if not smoke:
        write_json(
            REVIEW / "async.json",
            dict(
                arms=list(ARMS),
                source=source,
                prior=SUMMARY,
                native=native,
                delays_ms=LIMIT,
                rows=rows,
            ),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--jobs", type=int, default=6)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    run(args.jobs, args.smoke)
