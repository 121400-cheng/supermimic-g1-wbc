"""Post-hoc continuous polishing of the deployed-in-simulation Pace trajectory."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import numpy as np
from tools import eval_tempo as ev, eval_span as sim
from tools.arc_toe import columns, prefix
from tools.landing_rt.overlay import replace
from tools.servo_stress import require
from tools.step_data import check, sha
from tools.train_step import write_json

PATCH = Path("tools/tempo_refine.inc")
OUT = ev.REVIEW / "refine.json"


def build(folder):
    subprocess.run(
        ["bash", "tools/tempo_rt/build.sh", folder],
        check=True,
        stdout=subprocess.DEVNULL,
    )
    runner = folder / "landing/anchor/runner"
    plan = runner / "anchor_plan.hpp"
    code = replace(
        plan.read_text(),
        "int choice{-1};",
        "int choice{-1}; double refine_mm{},loss_mm{};",
    )
    code = replace(
        code, "tr.prepared=nullptr;", PATCH.read_text() + "tr.prepared=nullptr;"
    )
    plan.write_bytes(code.encode())
    io = runner / "control.hpp"
    code = replace(
        io.read_text(), "pair_p,next_risk", "pair_p,next_risk,refine_mm,loss_mm"
    )
    code = replace(
        code,
        " << e.next_risk <<",
        " << e.next_risk << ',' << e.refine_mm << ',' << e.loss_mm <<",
    )
    io.write_bytes(code.encode())
    stamp = sha(plan)
    subprocess.run(
        ["cmake", "--build", folder, "--target", "g1_reach_sim", "-j", "2"],
        check=True,
        stdout=subprocess.DEVNULL,
    )
    check(plan, stamp)
    (folder / "g1_span_sim").symlink_to(runner / "g1_tempo_sim")
    return stamp


def run():
    report = ev.read(ev.ROOT / "summary.json")
    spec = ev.read(ev.ROOT / "matrix.json")
    check(ev.ROOT / "matrix.json", report["matrix_sha256"])
    for k, v in spec["protocol"]["sources"].items():
        check(Path(k), v)
    ref = {(r["case"], r["actor"]): r for r in report["episodes"]}
    jobs = spec["protocol"]["cases"]
    timing = ev.pv.old.timings()
    with (
        TemporaryDirectory(prefix="tempo-refine-") as tmp,
        ThreadPoolExecutor(5) as pool,
    ):
        root = Path(tmp)
        header = build(root / "bin")
        check(
            root / "bin/landing/anchor/runner/base/libg1_controller.so",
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

        def collect(i, seed, c):
            actor = "pace_" + seed
            dst = root / str(i)
            r = sim.execute(root / "bin", dst, actor, c, timing, spec["scenes"])
            base = ref[c["case"], actor]
            d = columns(
                (dst / r["diag"]).read_bytes(),
                "refine_mm loss_mm stage elapsed progress trigger skip".split(),
            )
            changed = (d["refine_mm"] > 0) & (d["skip"] == 0) & (d["trigger"] >= 0)
            require(
                (d["progress"][changed] > 0).all() and d["loss_mm"].max() <= 0.000001,
                "Infeasible step",
            )
            t = np.flatnonzero(changed)

            def pose(f, item):
                check(f / item["pose"], item["pose_sha256"])
                return np.fromfile(f / item["pose"], "<f8").reshape(-1, 37)

            prefix(pose(ev.ROOT, base), pose(dst, r), int(t[0]) if t.size else None)
            return dict(
                case=c["case"],
                seed=seed,
                group=c["group"],
                steps=len(t),
                gains_mm=list(d["refine_mm"][t]),
                max_loss_mm=float(d["loss_mm"].max()),
                same=r["pose_sha256"] == base["pose_sha256"],
                **{
                    k: {
                        x: item[x]
                        for x in (
                            "passed",
                            "fall",
                            "clean_pass",
                            "stop",
                            *ev.HASHES.values(),
                        )
                    }
                    for k, item in (("pace", base), ("refined", r))
                },
            )

        def block(i):
            dst = root / str(i)
            dst.mkdir()
            for name, (f, h) in files.items():
                check(f, h)
                (dst / name).symlink_to(f.resolve())
            for seed in ev.SEEDS:
                (dst / ("pace_" + seed)).mkdir()
            return [
                f.result()
                for f in [pool.submit(collect, i, s, c) for s in ev.SEEDS for c in jobs]
            ]

        rows = block(0)
        gaps = [r for r in rows if r["group"] in ev.GROUPS]
        stats = {
            a: {
                k: sum(r[a][k] for r in gaps)
                for k in ("passed", "fall", "clean_pass", "stop")
            }
            for a in ("pace", "refined")
        }
        print(stats, sum(not r["same"] for r in gaps), flush=True)
        require(rows == block(1), "Refinement changed")
        write_json(
            OUT,
            dict(
                rows=rows,
                stats=stats,
                matrix_sha256=sha(ev.ROOT / "matrix.json"),
                source_sha256=sha(Path(__file__)),
                patch_sha256=sha(PATCH),
                header_sha256=header,
                repeated=True,
                promote=False,
            ),
        )


if __name__ == "__main__":
    run()
