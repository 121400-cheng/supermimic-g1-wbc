"""Complete the conditional replay across all historical Bridge campaigns."""

from concurrent.futures import ThreadPoolExecutor
from tempfile import TemporaryDirectory
from pathlib import Path
from tools import eval_bridge as b, bridge_conditional as tail
from tools.eval_bridge import ev, ep, check, require, sha, write_json


def main():
    panel = ev.read(b.OUT / "conditional.json")
    binary = panel["protocol"]["native"]
    check(tail.BINARY, binary)
    sources = {
        str(f): sha(f)
        for f in (Path("tools/bridge_backtest.py"), b.OUT / "conditional.json")
    }
    results = {}
    controls = {(r["case"], r["actor"][-2:]): r for r in panel["historical"]}
    schedule = ev.pv.old.timings()
    for name in ("old", "near", "repeat", "fresh"):
        source = b.OUT / (name + ".json")
        sources[str(source)] = sha(source)
        doc = ev.read(source)
        plan = doc["protocol"]
        with (
            TemporaryDirectory(dir="/dev/shm", prefix="brtail-") as work,
            ThreadPoolExecutor(9) as pool,
        ):
            root = Path(work)
            cases, scenes, _, _ = b.prepare(root, name)
            require(
                cases == plan["cases"] and scenes == plan["scenes"],
                "Wrong historical matrix",
            )
            build = root / "runner"
            build.mkdir()
            (build / "g1_span_sim").symlink_to(tail.BINARY)
            files = [p for p in root.iterdir() if p.suffix in (".txt", ".onnx")]

            def trial(key):
                case, s = key
                actor = "brtail_" + s
                with TemporaryDirectory(dir=root) as tmp:
                    dst = Path(tmp)
                    for f in files + [root / (case["course"] + ".mjb")]:
                        (dst / f.name).symlink_to(f)
                    (dst / actor).mkdir()
                    v = ev.sim.execute(build, dst, actor, case, schedule, scenes)
                    return tail.metrics(dst, v, "brtail")

            runs = [
                (c, s)
                for c in cases
                for s in ev.SEEDS
                if (c["case"], s) not in controls
            ]
            data = list(pool.map(trial, runs))
            others = [
                controls[c["case"], s]
                for c in cases
                for s in ev.SEEDS
                if (c["case"], s) in controls
            ]
            baseline = {
                (r["case"], r["actor"][-2:]): r
                for r in doc["rows"]
                if r["actor"].startswith("pulse_")
            }
            for r in data + others:
                prev = baseline[r["case"], r["actor"][-2:]]
                if all(d["lead"] == 6 for d in r["requests"]):
                    require(
                        all(r[k] == prev[k] for k in ep.PHYSICAL),
                        "Changed trajectory with unmodified lead",
                    )
            check(tail.BINARY, binary)
            results[name] = data
            print(
                name,
                len(data),
                len(others),
                sum(r["passed"] for r in data + others),
                sum(r["fall"] for r in data + others),
                flush=True,
            )
    require(sum(map(len, results.values())) == 174, "Extra replay size")
    for path, h in sources.items():
        check(Path(path), h)
    write_json(
        b.OUT / "backtest.json", dict(native=binary, sources=sources, rows=results)
    )


if __name__ == "__main__":
    main()
