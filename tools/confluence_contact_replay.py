"""Collect original Pulse reactions to a second, fixed Bridge geometry split."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
import json

from tools import bridge_conditional as sim
from tools import bridge_contact_fresh as extractor
from tools.eval_bridge import OUT, ev, ep, check, require, sha

SOURCE = OUT / "conditional.json"
CACHE = Path("/tmp/g1_confluence_contact/conditional.json")


def collect(jobs=3):
    spec = ev.read(SOURCE)
    protocol = spec["protocol"]
    check(sim.BINARY, protocol["native"])
    schedule = ev.pv.old.timings()
    cases = {c["case"]: c for c in protocol["cases"]}
    rows = [r for r in spec["rows"] if r["actor"].startswith("pulse_")]
    actors = {"pulse_" + s for s in protocol["seeds"]}
    require(
        {(r["case"], r["actor"]) for r in rows}
        == {(k, a) for k in cases for a in actors}
        and len(rows) == 30,
        "Wrong heldout population",
    )
    with (
        TemporaryDirectory(dir="/dev/shm", prefix="confluence-contact-") as work,
        ThreadPoolExecutor(jobs) as pool,
    ):
        root = Path(work)
        ep.prepare(root)
        build = root / "native"
        build.mkdir()
        (build / "g1_span_sim").symlink_to(sim.BINARY)
        files = [p for p in root.iterdir() if p.suffix in (".txt", ".onnx")]
        scenes = protocol["scenes"]
        for c in cases.values():
            dest = root / (c["course"] + ".mjb")
            if not dest.exists():
                ev.pv.old.relay.prior.step.new_scene(dest, c)
                check(dest, scenes[c["course"]]["sha256"])

        def replay(r):
            c = cases[r["case"]]
            with TemporaryDirectory(dir=root) as tmp:
                dst = Path(tmp)
                for f in files + [root / (c["course"] + ".mjb")]:
                    (dst / f.name).symlink_to(f)
                (dst / r["actor"]).mkdir()
                v = ev.sim.execute(build, dst, r["actor"], c, schedule, scenes)
                require(all(v[k] == r[k] for k in ev.HASHES.values()), "Trace changed")
                windows = extractor.extract(dst, v)
                require(
                    len(windows) == r["plans"], "Incomplete heldout plan population"
                )
                return windows

        windows = [w for batch in pool.map(replay, rows) for w in batch]
    check(sim.BINARY, protocol["native"])
    payload = dict(
        episodes=len(rows),
        source=sha(SOURCE),
        extraction=sha(Path(extractor.__file__)),
        runner=sha(Path(__file__)),
        windows=windows,
    )
    CACHE.parent.mkdir(exist_ok=True, parents=True)
    CACHE.write_bytes(
        json.dumps(payload, allow_nan=False, separators=(",", ":")).encode()
    )
    print(CACHE, sha(CACHE), len(windows), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=3)
    collect(parser.parse_args().jobs)
