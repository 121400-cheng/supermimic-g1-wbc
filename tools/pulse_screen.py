"""Paired admission ablation. Same physical scene, logical time and receiver."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
from tools import eval_pulse as ep
from tools.eval_pulse import ev, ac, check, require, sha, write_json

BINARY = (
    ep.ROOT
    / "screen/pulse/accord/pact/strata/tempo/landing/anchor/runner/g1_screen_sim"
)


def prepare(root):
    spec, _ = ep.prepare(root)
    (root / "screen").mkdir()
    (root / "screen/g1_span_sim").symlink_to(BINARY)
    return spec


def metrics(dst, v, arm):
    row = ep.metrics(dst, v, arm)
    d = ac.columns((dst / v["diag"]).read_bytes(), ["planRead", "mismatch", "wallMs"])
    for evt, t in zip(row["events"], np.flatnonzero(d["planRead"]), strict=True):
        evt.update(mismatch=int(d["mismatch"][t]), wall_ms=float(d["wallMs"][t]))
        require(not evt["mismatch"] or evt["reason"] == 4, "Accepted mismatch")
        require(evt["reason"] or evt["wall_ms"] <= 10, "Accepted late")
    return row


def run():
    native = sha(BINARY)
    source = {
        str(f): sha(f)
        for f in [Path(__file__), *sorted(Path("tools/pulse_guard").glob("*.*"))]
    }
    old = ev.read(ep.REVIEW / "async.json")
    baseline = {(r["actor"], r["case"]): r for r in old["rows"]}
    schedule = ev.pv.old.timings()
    rows = []
    with TemporaryDirectory(dir="/dev/shm") as name, ThreadPoolExecutor(8) as pool:
        root = Path(name)
        spec = prepare(root)
        files = [f for f in root.iterdir() if f.is_file()]

        def trial(key):
            actor, c = key
            with TemporaryDirectory(dir=root) as tmp:
                dst = Path(tmp)
                for f in files:
                    (dst / f.name).symlink_to(f)
                (dst / actor).mkdir()
                v = ev.sim.execute(
                    root / "screen", dst, actor, c, schedule, spec["scenes"]
                )
                row = metrics(dst, v, actor.split("_")[0])
                base = baseline[actor, c["case"]]
                row["identical"] = all(v[h] == base[h] for h in ep.PHYSICAL)
                require(
                    row["identical"] or any(t["mismatch"] for t in row["events"]),
                    "Divergence before guard",
                )
                return row

        for a in ("pulse", "tail"):
            sub = list(
                pool.map(
                    trial,
                    [
                        (a + "_" + s, c)
                        for c in spec["protocol"]["cases"]
                        for s in ev.SEEDS
                    ],
                )
            )
            rows.extend(sub)
            print(
                a,
                sum(not r["identical"] for r in sub),
                "changed",
                sum(r["passed"] for r in sub),
                "passed",
                flush=True,
            )
    for k, h in source.items():
        check(Path(k), h)
    check(BINARY, native)
    write_json(ep.REVIEW / "screen.json", dict(native=native, source=source, rows=rows))


if __name__ == "__main__":
    run()
