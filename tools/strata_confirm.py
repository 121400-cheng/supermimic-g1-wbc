"""Repeat the additional delay tests with the complete adaptive controller."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
from tools import eval_strata as ev, eval_span as sim
from tools.strata_arrival import cases, build, PATCH, KEYS
from tools.arc_toe import columns
from tools.servo_stress import require
from tools.step_data import check, sha
from tools.train_step import write_json

OUT = ev.REVIEW / "confirm.json"
MODES = dict(strata="strata", selective="strata", adapt="adapt")


def summarize(rows, jobs):
    require(
        len(rows) == 72
        and {(r["arm"], r["case"], r["seed"]) for r in rows}
        == {(a, c["case"], s) for a in MODES for c in jobs for s in ev.SEEDS},
        "Transfer coverage",
    )
    scores = {}
    for group in ("all", "steady", "late", "drop"):
        scores[group] = {}
        for a in MODES:
            block = [r for r in rows if r["arm"] == a and group in ("all", r["group"])]
            scores[group][a] = {
                k: sum(r[k] for r in block)
                for k in (
                    "passed",
                    "fall",
                    "clean_pass",
                    "stop",
                    "modified",
                    "drops",
                    "drop_during_plan",
                    "high",
                )
            }
            scores[group][a]["peak"] = max(r["peak"] for r in block)
    return scores


def run():
    spec = ev.read(ev.ROOT / "matrix.json")
    plan = spec["protocol"]
    for k, h in plan["sources"].items():
        check(Path(k), h)
    check(ev.BUILD / "g1_strata_sim", plan["native"]["g1_strata_sim"])
    jobs = cases()
    protocol = dict(
        matrix_sha256=sha(ev.ROOT / "matrix.json"),
        source_sha256=sha(Path(__file__)),
        cases=jobs,
        arms=list(MODES),
        patch=PATCH,
        arrival_sha256=sha(Path("tools/strata_arrival.py")),
    )
    stamp = ev.ROOT.parent / "confirm_protocol.json"
    if not stamp.exists():
        write_json(stamp, protocol)
    require(ev.read(stamp) == protocol, "Arrival protocol changed")
    with (
        TemporaryDirectory(prefix="strata-aux-") as tmp,
        ThreadPoolExecutor(4) as pool,
    ):
        root = Path(tmp)
        binary = pool.submit(build, root / "trial")
        files = {}
        for k, h in plan["models"].items():
            files[k + ".onnx"] = (
                Path("runs/g1_" + k.split("_")[0]) / "models" / k / "perceptive.onnx",
                h,
            )
        files["meta.txt"] = (
            ev.pv.old.OLD / "relay_s1/meta.txt",
            ev.pv.old.relay.prior.CONTROL_SHA,
        )
        scenes = {}
        for name, c in {c["course"]: c for c in jobs}.items():
            f = root / (name + ".mjb")
            gaps = ev.pv.old.relay.prior.step.new_scene(f, c)
            scenes[name] = dict(sha256=sha(f), gaps_m=[list(x) for x in gaps])
            ev.pv.old.relay.prior.stride.old.validate_geometry(
                c, scenes[name]["gaps_m"]
            )
            files[f.name] = (f, scenes[name]["sha256"])
        timing = ev.pv.old.timings()
        test, h = binary.result()
        check(test / "base/libg1_controller.so", plan["native"]["libg1_controller.so"])
        for name, (f, digest) in files.items():
            check(f, digest)

        def collect(dst, a, s, c):
            r = sim.execute(dst, dst, MODES[a] + "_" + s, c, timing, scenes)
            d = columns(
                (dst / r["diag"]).read_bytes(),
                "stage in_h in_k in_a out_h out_k out_a arrival_ms".split(),
            )
            p = columns((dst / r["csv"]).read_bytes(), ["dropped"])
            delta = np.diff(p["dropped"], prepend=0)
            require(
                delta.sum() == (8 if c["group"] == "drop" else 0),
                "Fault injection changed",
            )

            def axes(k):
                return np.stack([d[k + "_" + x] for x in "hka"], axis=1)

            raw = axes("in")
            final = axes("out")
            jumps = np.max(
                np.abs(np.diff(final, axis=0, prepend=np.zeros((1, 3)))), axis=1
            )
            require(
                np.all(np.abs(final) <= np.abs(raw) + 1e-6)
                and np.all(final * raw >= 0),
                "Expanded envelope",
            )
            return dict(
                arm=a,
                seed=s,
                case=c["case"],
                group=c["group"],
                drops=int(delta.sum()),
                drop_during_plan=bool(np.any((delta > 0) & (d["stage"] > 0))),
                modified=int((raw != final).any(axis=1).sum()),
                peak=float(jumps.max()),
                high=int((jumps > 0.95 + 1e-5).sum()),
                **{k: r[k] for k in KEYS},
            )

        def block(label):
            tasks = []
            for a, mode in MODES.items():
                dst = root / (label + a)
                dst.mkdir()
                exe = test if a == "selective" else ev.BUILD
                (dst / "g1_span_sim").symlink_to(exe / "g1_strata_sim")
                for name, (f, _) in files.items():
                    (dst / name).symlink_to(f.resolve())
                for s in ev.SEEDS:
                    (dst / (mode + "_" + s)).mkdir()
                    for c in jobs:
                        tasks.append(pool.submit(collect, dst, a, s, c))
            return [x.result() for x in tasks]

        rows = block("a")
        scores = summarize(rows, jobs)
        print(scores["all"], flush=True)
        require(rows == block("b"), "Unstable independent runs")
        write_json(
            OUT,
            dict(
                protocol=protocol,
                header_sha256=h,
                scenes=scenes,
                rows=rows,
                scores=scores,
                repeated=True,
                promote=False,
            ),
        )


if __name__ == "__main__":
    run()
