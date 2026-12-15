"""Post-hoc intervention timing study. Switch drive mode only at an accepted plan boundary."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import numpy as np
from tools import eval_landing as ev, eval_span as sim
from tools.arc_toe import columns, prefix
from tools.landing_rt.overlay import replace
from tools.servo_stress import require
from tools.step_data import check, sha
from tools.train_step import write_json

MODES = {"first": "drive", "later": "landing"}
KEYS = ("passed", "clean_pass", "fall", "stop", "ticks", *ev.HASHES.values())


def build(folder):
    subprocess.run(
        ["bash", "tools/landing_rt/build.sh", folder],
        check=True,
        stdout=subprocess.DEVNULL,
    )
    runner = folder / "anchor/runner"
    src = runner / "control_reach.hpp"
    s = src.read_text()
    s = replace(s, 'risk_(mode_=="balance" || mode_=="landing")', "risk_(false)")
    s = replace(
        s, "landing::Drive inverse_;", "landing::Drive inverse_; int ordinal_{};"
    )
    s = replace(
        s,
        "forecast_.reset(); inverse_.reset();",
        "ordinal_=0; forecast_.reset(); inverse_.reset();",
    )
    s = replace(
        s,
        "e.compensated=use_inverse_ && allowed && m.stage;",
        """
        if(m.stage && m.millis==0){
            ++ordinal_;
            drive_.reset(); inverse_.reset();
        }
        const bool on=use_inverse_ && (mode_=="drive" ? ordinal_==1 : ordinal_>1);
        e.compensated=on && allowed && m.stage;""",
    )
    s = replace(s, "const auto tau=use_inverse_ ?", "const auto tau=on ?")
    src.write_text(s)
    h = sha(src)
    subprocess.run(
        ["cmake", "--build", folder, "--target", "g1_reach_sim", "-j", "2"],
        check=True,
        stdout=subprocess.DEVNULL,
    )
    check(src, h)
    (folder / "g1_span_sim").symlink_to(runner / "g1_landing_sim")
    return h


def summarize(rows):
    require(
        len(rows) == 50
        and {(r["case"], r["seed"]) for r in rows}
        == {
            (r["case"], s)
            for r in ev.matrix()
            if r["group"] in ev.GROUPS
            for s in ev.SEEDS
        },
        "Incomplete phase study",
    )
    return {
        g: {
            a: {
                k: sum(
                    r["arms"][a][k] for r in rows if g in ("all", r["group"], r["seed"])
                )
                for k in ("passed", "fall", "clean_pass", "stop")
            }
            for a in ("rescue", "first", "later", "drive")
        }
        for g in ("all", *ev.GROUPS, *ev.SEEDS)
    }


def run():
    report = ev.read(ev.ROOT / "summary.json")
    spec = ev.read(ev.ROOT / "matrix.json")
    check(ev.ROOT / "matrix.json", report["matrix_sha256"])
    for k, v in spec["protocol"]["sources"].items():
        check(Path(k), v)
    ref = {(r["case"], r["actor"]): r for r in report["episodes"]}
    jobs = [r for r in ev.matrix() if r["group"] in ev.GROUPS]
    timing = ev.pv.old.timings()
    with (
        TemporaryDirectory(prefix="landing-phase-") as tmp,
        ThreadPoolExecutor(5) as pool,
    ):
        root = Path(tmp)
        header = build(root / "bin")
        check(
            root / "bin/anchor/runner/base/libg1_controller.so",
            spec["protocol"]["native"]["libg1_controller.so"],
        )
        files = {}
        for k, h in spec["protocol"]["models"].items():
            files[k + ".onnx"] = (
                Path("runs/g1_" + k.split("_")[0]) / "models" / k / "perceptive.onnx",
                h,
            )
        files["meta.txt"] = (
            ev.pv.old.OLD / "relay_s1/meta.txt",
            ev.pv.old.relay.prior.CONTROL_SHA,
        )
        for c in jobs:
            name = c["course"]
            files[name + ".mjb"] = (
                ev.ROOT / (name + ".mjb"),
                spec["scenes"][name]["sha256"],
            )

        def block(i):
            dst = root / str(i)
            dst.mkdir()
            for name, (f, h) in files.items():
                check(f, h)
                (dst / name).symlink_to(f.resolve())
            tasks = {}
            for a, mode in MODES.items():
                for seed in ev.SEEDS:
                    actor = mode + "_" + seed
                    (dst / actor).mkdir()
                    for c in jobs:
                        tasks[a, seed, c["case"]] = pool.submit(
                            sim.execute,
                            root / "bin",
                            dst,
                            actor,
                            c,
                            timing,
                            spec["scenes"],
                        )
            return {k: v.result() for k, v in tasks.items()}

        raw = block(0)
        require(raw == block(1), "Native phase replay changed")
        rows = []

        def trace(folder, r):
            for k in ("pose", "diag"):
                check(folder / r[k], r[k + "_sha256"])
            return (
                np.fromfile(folder / r["pose"], "<f8").reshape(-1, 37),
                columns(
                    (folder / r["diag"]).read_bytes(),
                    "stage elapsed compensated caution".split(),
                ),
            )

        for s in ev.SEEDS:
            for c in jobs:
                k = c["case"]
                arms = {}
                switch = {}
                for a, b in [("first", "drive"), ("later", "rescue")]:
                    prior = ref[k, b + "_" + s]
                    after = raw[a, s, k]
                    x, d = trace(ev.ROOT, prior)
                    y, z = trace(root / "0", after)
                    seq = np.cumsum((z["stage"] > 0) & (z["elapsed"] == 0))
                    active = (seq == 1 if a == "first" else seq > 1) & (z["stage"] > 0)
                    require(
                        np.array_equal(active, z["compensated"] > 0)
                        and not np.any(z["caution"]),
                        "Unintended intervention",
                    )
                    idx = np.flatnonzero((d["stage"] > 0) & (d["elapsed"] == 0))
                    t = int(idx[1]) if len(idx) > 1 else None
                    prefix(x, y, t)
                    if t is not None:
                        require(seq[t] == 2, "Switch before second plan")
                    switch[a] = None if t is None else 2 * t
                    for arm, v in ((a, after), (b, prior)):
                        arms[arm] = {f: v[f] for f in KEYS}
                rows.append(
                    dict(case=k, seed=s, group=c["group"], arms=arms, switch_ms=switch)
                )
        stats = summarize(rows)
        write_json(
            ev.REVIEW / "phase.json",
            dict(
                rows=rows,
                stats=stats,
                header=header,
                posthoc=True,
                repeated=True,
                promote=False,
                source_sha256=sha(Path(__file__)),
                summary_sha256=sha(ev.ROOT / "summary.json"),
            ),
        )
        print(stats["all"])


if __name__ == "__main__":
    run()
