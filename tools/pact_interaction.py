"""Complete the matched factorial design for contact planning, TX and RX."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from tools import eval_pact as ev, pact_contact as pc
from tools.pact_rt.overlay import change
from tools.servo_stress import require
from tools.step_data import check, sha
from tools.train_step import write_json

OUT = ev.REVIEW / "interaction.json"
ARMS = ("strata", "send", "listen", "duplex", "contact", "csend", "clisten", "fusion")
KEYS = ("passed", "fall", "clean_pass", "stop", "ticks", *ev.HASHES.values())


def build(root):
    with (root / "build.log").open("wb") as log:
        subprocess.run(
            ["bash", "tools/pact_rt/build.sh", root / "build"], check=True, stdout=log
        )
        runner = root / "build/strata/tempo/landing/anchor/runner"
        control = runner / "control_reach.hpp"
        c = change(
            control.read_text(),
            'whole_(mode_=="contact"',
            'whole_(mode_=="csend" || mode_=="clisten" || mode_=="contact"',
        )
        c = change(c, 'tx_(mode_=="send"', 'tx_(mode_=="csend" || mode_=="send"')
        c = change(
            c, 'newRx_(mode_=="listen"', 'newRx_(mode_=="clisten" || mode_=="listen"'
        )
        main = runner / "main.cpp"
        m = change(
            main.read_text(),
            'if(opt.response.starts_with("strata@")',
            'if(opt.response.starts_with("csend@") || opt.response.starts_with("clisten@") || opt.response.starts_with("strata@")',
        )
        for f, s in ((control, c), (main, m)):
            f.write_bytes(s.encode())
        hashes = {f.name: sha(f) for f in (control, main)}
        subprocess.run(
            ["cmake", "--build", root / "build", "--target", "g1_reach_sim", "-j", "2"],
            stdout=log,
            check=True,
        )
        for f in (control, main):
            check(f, hashes[f.name])
        (root / "g1_span_sim").symlink_to(runner / "g1_pact_sim")
        return hashes


def summarize(rows):
    require(
        len(rows) == len({(r["case"], r["seed"]) for r in rows}) == 50,
        "Factor coverage",
    )
    return {
        a: dict(
            **{
                k: sum(r[a][k] for r in rows)
                for k in ("passed", "fall", "clean_pass", "stop")
            },
            paired={
                b: pc.paired([dict(arms=r) for r in rows], a, b) for b in ARMS if a != b
            },
        )
        for a in ARMS
    }


def run():
    spec = ev.read(ev.ROOT / "matrix.json")
    plan = spec["protocol"]
    for k, h in plan["sources"].items():
        check(Path(k), h)
    data = ev.read(ev.ROOT / "summary.json")
    check(ev.ROOT / "matrix.json", data["matrix_sha256"])
    ref = {(r["case"], r["actor"]): r for r in data["episodes"]}
    cases = [c for c in plan["cases"] if c["group"] in ev.GROUPS]
    schedule = ev.pv.old.timings()
    with (
        TemporaryDirectory(prefix="pact-interaction-") as tmp,
        ThreadPoolExecutor(4) as pool,
    ):
        root = Path(tmp)
        buildlog = pool.submit(build, root)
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
                    if a not in ("csend", "clisten"):
                        r = ref[c["case"], actor]
                        if c == cases[0] and a in ("contact", "fusion"):
                            copy = ev.sim.execute(
                                root, dst, actor, c, schedule, spec["scenes"]
                            )
                            require(
                                all(copy[k] == r[k] for k in KEYS), "Parent changed"
                            )
                    else:
                        r = ev.sim.execute(
                            root, dst, actor, c, schedule, spec["scenes"]
                        )
                        log = pc.columns((dst / r["diag"]).read_bytes(), pc.DIAG)
                        ok = pc.previous_stage.validate(log, "strata")
                        require(
                            (log["riskOn"] == 0).all()
                            and (log["projected"][ok] > 0).all()
                            and (log["newRx"][ok] == int(a == "clisten")).all(),
                            "Mode",
                        )
                        measurement = pc.columns((dst / r["csv"]).read_bytes(), pc.OBS)
                        telemetry = pc.link(measurement, log, a[1:])
                        first = next((i for i, v in enumerate(ok) if v), None)
                        base = ref[c["case"], "contact_" + seed]

                        def pose(path, rec):
                            check(path / rec["pose"], rec["pose_sha256"])
                            return pc.np.fromfile(path / rec["pose"], "<f8").reshape(
                                -1, 37
                            )

                        pc.prefix(pose(ev.ROOT, base), pose(dst, r), first)
                    row[a] = {k: r[k] for k in KEYS}
                    if a in ("csend", "clisten"):
                        row[a].update(
                            {
                                k: telemetry[k]
                                for k in (
                                    "tx_changed",
                                    "corrected",
                                    "after_high",
                                    "forced600",
                                    "above950",
                                    "after_max",
                                )
                            }
                        )
                return row

            return [
                j.result()
                for j in [pool.submit(collect, c, s) for c in cases for s in ev.SEEDS]
            ]

        rows = batch("first")
        stats = summarize(rows)
        print(
            {a: (v["passed"], v["fall"], v["clean_pass"]) for a, v in stats.items()},
            flush=True,
        )
        require(rows == batch("second"), "Factor repeat changed")
        write_json(
            OUT,
            dict(
                arms=ARMS,
                matrix_sha256=data["matrix_sha256"],
                source_sha256=sha(Path(__file__)),
                patched_sources=hashes,
                rows=rows,
                stats=stats,
                repeated=True,
                promote=False,
            ),
        )


if __name__ == "__main__":
    run()
