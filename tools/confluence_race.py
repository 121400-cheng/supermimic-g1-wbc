"""Verify concurrent publication, timings and packet clocks in the two-worker build."""

from __future__ import annotations

import os
from pathlib import Path
import platform
from subprocess import run, DEVNULL
from tempfile import TemporaryDirectory
from time import get_clock_info

import numpy as np
from tools import eval_bridge as b, eval_confluence as ec
from tools.eval_bridge import ac, ev, check, sha, require, write_json
from tools.pulse_live import stats
from tools import confluence_review as cr
from tools.bridge_review import group

BINARY = (
    ec.ROOT
    / "parallel/bridge/guard/pulse/accord/pact/strata/tempo/landing/anchor/runner/g1_confluence_parallel_sim"
)


def trial(root, case, seed, arm, scene):
    with TemporaryDirectory(dir=root) as name:
        td = Path(name)
        files = {k: td / ("episode" + ext) for k, ext in ev.sim.FILES.items()}
        args = [
            BINARY,
            root / (case["course"] + ".mjb"),
            root / ("relay_" + seed + ".onnx"),
            root / "meta.txt",
            str(case["duration_s"]),
            str(case["speed_cm_s"] / 100),
            "0",
            "0",
            "0.73",
            files["csv"],
            *case["flags"],
            "--response",
            arm + "@" + str(case["budget_ms"]),
            "--diagnostics",
            files["diag"],
            "--pose-log",
            files["pose"],
            "--servo-report",
            files["servo_file"],
            "--drive-profile",
            "dynamic" if case["dynamic"] else "nominal",
            "--drive-report",
            files["drive_file"],
            "--durations",
            "live",
            "--fallback",
            root / ("lead_" + seed + ".onnx"),
        ]
        run(args, check=True, stdout=DEVNULL, timeout=55)
        keys = (
            "planRead planPost planAdmit planDrop planAge solveUs wallMs mismatch planLead arrival_ms packet".split()
            + b.FIELDS
            + ["cfLead", "cfAccept", "cfActive", "raced", "ready", "alternateUs"]
        )
        d = ac.columns(files["diag"].read_bytes(), keys)
        stamps = ac.columns(
            Path(str(files["diag"]) + ".wall").read_bytes(),
            "tick begin controller fast finished write".split(),
        )
        n = len(stamps["tick"])
        require(
            np.array_equal(stamps["tick"], np.arange(n))
            and len(d["planRead"]) == n
            and files["pose"].stat().st_size == (n + 1) * 37 * 8,
            "Incomplete live log",
        )
        motor = ev.read(files["drive_file"])
        require(
            motor["joint_ticks"] == 29 * n
            and not motor["invalid_inputs"]
            and motor["peak_output_ratio"] <= 1.000001,
            "Motor audit",
        )
        scorer = ev.pv.old.relay.prior.stride
        episode = scorer.command_score(
            dict(
                case,
                **scorer.old.score(files["csv"], case, scene["gaps_m"]),
                actor=arm + "_" + seed,
            )
        )
        ev.sim.check_servo(ev.read(files["servo_file"]), "combined", n, episode["stop"])
        requests = []
        depth = 0
        for i in np.flatnonzero(d["planRead"] + d["planPost"]):
            if d["planPost"][i]:
                require(depth == 0, "Overwrote unread plan")
                depth = 1
                obs, decision = b.replay_choice(
                    "pulse",
                    d["arrival_ms"],
                    d["packet"],
                    int(i),
                )
                require(
                    obs == [int(d[k][i]) for k in b.FIELDS[:5]]
                    and decision
                    == (d["planLead"][i], d["useFeedback"][i], d["useAlternate"][i]),
                    "Noncausal choice",
                )
                requests.append(dict(tick=int(i), lead=decision[0], history=obs))
            if d["planRead"][i]:
                require(
                    depth == 1 and d["planAge"][i] == 2 * (i - requests[-1]["tick"]),
                    "Unexpected read",
                )
                depth = 0
                ok = bool(d["planAdmit"][i])
                require(
                    ok == (d["planDrop"][i] == 0)
                    and (
                        not ok
                        or max(d["planAge"][i], d["wallMs"][i]) <= 10
                        and not d["mismatch"][i]
                    ),
                    "Invalid adoption",
                )
                race, ready = bool(d["raced"][i]), bool(d["ready"][i])
                require(
                    (not ready or race)
                    and (not race or len(requests) == 1 and arm == "cfworker")
                    and ready == bool(d["cfActive"][i]),
                    "Mixed requests",
                )
                if not ready:
                    require(
                        not d["cfAccept"][i] and d["cfLead"][i] == 6,
                        "Unpublished trajectory accessed",
                    )
                requests[-1].update(
                    raced=race, ready=ready, alternate_us=float(d["alternateUs"][i])
                )
                lead = int(d["cfLead"][i])
                require(
                    lead == (3 if d["cfAccept"][i] else 6)
                    and (
                        not d["cfActive"][i]
                        or (arm == "cfworker" and len(requests) == 1)
                    ),
                    "Live decision",
                )
                requests[-1].update(
                    lead=lead,
                    paired=bool(d["cfActive"][i]),
                    admit=ok,
                    drop=int(d["planDrop"][i]),
                    age_ms=int(d["planAge"][i]),
                    wall_ms=float(d["wallMs"][i]),
                    solver_us=float(d["solveUs"][i]),
                )
        timing = dict(
            reflex=stamps["finished"] - stamps["fast"],
            loop=stamps["write"] - stamps["begin"],
            deadline=stamps["write"] - 2000000 * stamps["tick"],
        )
        require(all((t >= 0).all() for t in timing.values()), "Timing mismatch")
        row = {
            key: episode[key]
            for key in ("case", "actor", "passed", "fall", "stop", "clean_pass")
        }
        row.update(
            requests=requests,
            ticks=n,
            unread=depth,
            hashes={k: sha(f) for k, f in files.items()},
        )
        return row, {k: t / 1000 for k, t in timing.items()}


def main():
    path = ec.OUT / "routes.json"
    frozen = ev.read(path)["protocol"]
    native = sha(BINARY)
    cases = [c for c in frozen["cases"].values() if c["group"] == "stress"]
    arms = ["worker", "cfworker"]
    timings = {a: [] for a in arms}
    rows = []
    sources = {
        p.as_posix(): sha(p)
        for p in [
            Path("tools/confluence_race.py"),
            *Path("tools/confluence_parallel").glob("*.*"),
        ]
    }
    parity = []
    with TemporaryDirectory(dir="/dev/shm", prefix="confluence-race-") as folder:
        root = Path(folder)
        _, _, scenes = ec.prepare(root, [(c, "s1") for c in cases])
        require(
            scenes == frozen["scenes"],
            "Live scene mismatch",
        )
        # In fixed-clock mode both mailboxes always complete. The winner
        # and all physical digests must match the serial two-hypothesis search.
        loader = root / "pair"
        loader.mkdir()
        (loader / "g1_span_sim").symlink_to(BINARY)
        serial = group(cr.read("routes")["rows"])["cfjoint"]
        schedule = ev.pv.old.timings()
        inputs = [p for p in root.iterdir() if p.suffix in (".txt", ".onnx")]
        for i, c in enumerate(cases):
            for seed in ev.SEEDS:
                actor = "cfjoint_" + seed
                k = c["case"] + "/" + seed
                with TemporaryDirectory(dir=root) as part:
                    dst = Path(part)
                    (dst / actor).mkdir()
                    for f in inputs + [root / (c["course"] + ".mjb")]:
                        (dst / f.name).symlink_to(f)
                    v = ev.sim.execute(loader, dst, actor, c, schedule, scenes)
                    record = ec.metrics(dst, v, "cfjoint")
                    require(
                        cr.same(record, serial[k])
                        and record["requests"] == serial[k]["requests"],
                        "Parallel parity",
                    )
                    parity.append(dict(key=k, pose=record["pose_sha256"]))
        print("Paired", len(parity), flush=True)
        for i, c in enumerate(cases):
            for arm in arms[:: 1 if i % 2 == 0 else -1]:
                row, samples = trial(root, c, ev.SEEDS[i % 2], arm, scenes[c["course"]])
                timings[arm].append(samples)
                row["timing_us"] = {k: stats(t) for k, t in samples.items()}
                rows.append(row)
                print(
                    row["case"], row["actor"], row["timing_us"]["deadline"], flush=True
                )
    totals = {
        a: {k: stats(np.concatenate([s[k] for s in series])) for k in series[0]}
        for a, series in timings.items()
    }
    check(BINARY, native)
    write_json(
        ec.OUT / "race.json",
        dict(
            native=native,
            parity=parity,
            files=sources,
            parent=sha(path),
            source=sha(Path(__file__)),
            resolution_s=get_clock_info("monotonic").resolution,
            kernel=platform.release(),
            cpus=len(os.sched_getaffinity(0)),
            rows=rows,
            timing_us=totals,
        ),
    )


if __name__ == "__main__":
    main()
