"""Challenge the switched-support variant on regressions and non-gap controls."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from tools import eval_pact as ev, pact_release as switched
from tools.servo_stress import require
from tools.step_data import check, sha
from tools.train_step import write_json

ARMS = switched.ARMS
KEYS = switched.KEYS
OUT = ev.REVIEW / "challenge.json"


def summarize(rows):
    def block(sub):
        result = {}
        for arm in ARMS:
            score = {
                k: sum(v[arm][k] for v in sub)
                for k in ("passed", "fall", "clean_pass", "stop")
            }
            score["matched"] = sum(
                all(v[arm][k] == v["strata"][k] for k in KEYS) for v in sub
            )
            score["added_falls"] = sum(
                v[arm]["fall"] and not v["strata"]["fall"] for v in sub
            )
            score["lost_passes"] = sum(
                v["strata"]["passed"] and not v[arm]["passed"] for v in sub
            )
            result[arm] = score
        return result

    require(
        len(rows) == len({(v["case"], v["seed"]) for v in rows}) == 30,
        "Backtest sample",
    )
    return {
        k: block([r for r in rows if r["group"] == k]) for k in ("regression", "nongap")
    }


def run():
    spec = ev.read(ev.ROOT / "matrix.json")
    plan = spec["protocol"]
    for k, h in plan["sources"].items():
        check(Path(k), h)
    data = ev.read(ev.ROOT / "summary.json")
    check(ev.ROOT / "matrix.json", data["matrix_sha256"])
    ref = {(r["case"], r["actor"]): r for r in data["episodes"]}
    cases = [c for c in plan["cases"] if c["group"] not in ev.GROUPS]
    schedule = ev.pv.old.timings()
    with (
        TemporaryDirectory(prefix="pact-challenge-") as tmp,
        ThreadPoolExecutor(8) as pool,
    ):
        root = Path(tmp)
        buildlog = pool.submit(switched.build, root)
        files = {
            "meta.txt": (
                ev.pv.old.OLD / "relay_s1/meta.txt",
                ev.pv.old.relay.prior.CONTROL_SHA,
            )
        }
        for k, h in plan["models"].items():
            files[k + ".onnx"] = (
                Path("runs/g1_" + k.split("_")[0]) / "models" / k / "perceptive.onnx",
                h,
            )
        for c in cases:
            k = c["course"]
            files[k + ".mjb"] = (ev.ROOT / (k + ".mjb"), spec["scenes"][k]["sha256"])
        for name, (src, digest) in files.items():
            ev.stream(src, root / name)
            check(root / name, digest)
        hashes = buildlog.result()
        main = ev.read(switched.OUT)
        require(
            hashes == main["patched_sources"]
            and main["source_sha256"] == sha(Path(switched.__file__))
            and main["patch_sha256"] == sha(switched.PATCH)
            and main["matrix_sha256"] == data["matrix_sha256"],
            "Changed switched model",
        )
        check(
            root / "build/strata/tempo/landing/anchor/runner/base/libg1_controller.so",
            plan["native"]["libg1_controller.so"],
        )

        def batch(repeat):
            dst = root / repeat
            dst.mkdir()
            for name in files:
                (dst / name).symlink_to(root / name)
            for a in ARMS:
                for seed in ev.SEEDS:
                    (dst / (a + "_" + seed)).mkdir()

            def collect(c, seed):
                row = dict(case=c["case"], seed=seed, group=c["group"])
                for a in ARMS:
                    actor = a + "_" + seed
                    if a == "release":
                        r = ev.sim.execute(
                            root, dst, actor, c, schedule, spec["scenes"]
                        )
                    else:
                        r = ref[c["case"], actor]
                        if c == cases[0]:
                            replay = ev.sim.execute(
                                root, dst, actor, c, schedule, spec["scenes"]
                            )
                            require(
                                all(r[k] == replay[k] for k in KEYS),
                                "Parent trajectory changed",
                            )
                    row[a] = {k: r[k] for k in KEYS}
                return row

            return [
                j.result()
                for j in [pool.submit(collect, c, s) for c in cases for s in ev.SEEDS]
            ]

        rows = batch("first")
        stats = summarize(rows)
        print(stats, flush=True)
        require(rows == batch("second"), "Switched replay changed")
        write_json(
            OUT,
            dict(
                arms=ARMS,
                matrix_sha256=data["matrix_sha256"],
                source_sha256=sha(Path(__file__)),
                release_sha256=sha(switched.OUT),
                patched_sources=hashes,
                rows=rows,
                stats=stats,
                repeated=True,
                promote=False,
            ),
        )


if __name__ == "__main__":
    run()
