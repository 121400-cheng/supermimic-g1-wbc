"""Test the extra time search with both receiver compensation and adaptive gain active."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
from tools import eval_strata as ev, strata_retime as retime, strata_contact as contact
from tools.arc_toe import prefix
from tools.step_data import check, sha
from tools.train_step import write_json
from tools.servo_stress import require

OUT = ev.REVIEW / "sync.json"
KEYS = ("passed", "fall", "stop", "clean_pass", "ticks", *ev.HASHES.values())


def stats(rows):
    gaps = [r for r in rows if r["group"] in ev.GROUPS]
    require(len(gaps) == 50 and len(rows) == 80, "Missing temporal search trial")
    return {
        k: {
            f: sum(r[k][f] for r in gaps)
            for f in ("passed", "fall", "clean_pass", "stop")
        }
        for k in ("strata", "sync")
    }


def run():
    spec = ev.read(ev.ROOT / "matrix.json")
    data = ev.read(ev.ROOT / "summary.json")
    check(ev.ROOT / "matrix.json", data["matrix_sha256"])
    plan = spec["protocol"]
    for f, h in plan["sources"].items():
        check(Path(f), h)
    jobs = [r for r in data["episodes"] if r["actor"].startswith("strata_")]
    timing = ev.pv.old.timings()
    with (
        TemporaryDirectory(prefix="strata-sync-") as tmp,
        ThreadPoolExecutor(6) as pool,
    ):
        root = Path(tmp)
        binary = pool.submit(retime.build, root / "bin")
        files = {
            name + ".mjb": (ev.ROOT / (name + ".mjb"), v["sha256"])
            for name, v in spec["scenes"].items()
        }
        for k, h in plan["models"].items():
            files[k + ".onnx"] = (
                Path("runs/g1_" + k.split("_")[0]) / "models" / k / "perceptive.onnx",
                h,
            )
        files["meta.txt"] = (
            ev.pv.old.OLD / "relay_s1/meta.txt",
            ev.pv.old.relay.prior.CONTROL_SHA,
        )
        for name, (f, h) in files.items():
            check(f, h)
        header = binary.result()
        check(
            root / "bin/tempo/landing/anchor/runner/base/libg1_controller.so",
            plan["native"]["libg1_controller.so"],
        )
        cases = {c["case"]: c for c in plan["cases"]}

        def collect(dst, base):
            c = cases[base["case"]]
            actor = base["actor"]
            r = ev.sim.execute(root / "bin", dst, actor, c, timing, spec["scenes"])
            p = contact.columns((dst / r["csv"]).read_bytes(), contact.OBS)
            d = contact.columns((dst / r["diag"]).read_bytes(), contact.DIAG)
            ok = contact.validate(d, "strata")
            rx = contact.receiver_metrics(p, d, "strata")
            t = np.flatnonzero(ok & (d["variant"] >= 20))

            def pose(folder, item):
                check(folder / item["pose"], item["pose_sha256"])
                return np.fromfile(folder / item["pose"], "<f8").reshape(-1, 37)

            prefix(pose(ev.ROOT, base), pose(dst, r), int(t[0]) if t.size else None)
            return dict(
                case=c["case"],
                seed=actor[-2:],
                group=c["group"],
                steps=len(t),
                shift_ms=list(d["rise"][t] - d["ref_rise"][t]),
                receiver=rx,
                same=r["pose_sha256"] == base["pose_sha256"],
                strata={k: base[k] for k in KEYS},
                sync={k: r[k] for k in KEYS},
            )

        def batch(index):
            dst = root / index
            dst.mkdir()
            for name, (f, _) in files.items():
                (dst / name).symlink_to(f.resolve())
            for s in ev.SEEDS:
                (dst / ("strata_" + s)).mkdir()
            return [
                job.result() for job in [pool.submit(collect, dst, r) for r in jobs]
            ]

        rows = batch("first")
        result = stats(rows)
        print(result, flush=True)
        require(rows == batch("second"), "Replayed timing or receipt changed")
        write_json(
            OUT,
            dict(
                rows=rows,
                stats=result,
                source_sha256=sha(Path(__file__)),
                matrix_sha256=data["matrix_sha256"],
                header_sha256=header,
                patch_sha256=sha(retime.PATCH),
                repeated=True,
                promote=False,
            ),
        )


if __name__ == "__main__":
    run()
