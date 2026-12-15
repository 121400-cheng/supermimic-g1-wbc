"""Verify frozen walk hashes before scoring the contact predictor on Bridge."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from tools import eval_bridge as eb, bridge_contact_fresh as model
from tools.eval_bridge import ev, sha, check, require, OUT

TEMP = eb.BASE / "matched.json"
FINAL = OUT / "transfer.json"
ACTORS = ("pulse", "brtrim")


def collect(jobs):
    path = OUT / "fresh.json"
    original = ev.read(path)
    plan = original["protocol"]
    check(eb.BIN, plan["native"])
    for name, digest in plan["source"].items():
        check(Path(name), digest)
    rows = [r for r in original["rows"] if r["actor"].split("_")[0] in ACTORS]
    keys = {
        (c["case"], arm + "_" + s)
        for c in plan["cases"]
        for arm in ACTORS
        for s in plan["seeds"]
    }
    require(
        len(keys) == len(rows) and keys == {(r["case"], r["actor"]) for r in rows},
        "Incomplete cohort",
    )
    schedule = ev.pv.old.timings()
    with (
        TemporaryDirectory(dir="/dev/shm", prefix="transfer-") as work,
        ThreadPoolExecutor(jobs) as pool,
    ):
        root = Path(work)
        cases, scenes, _, _ = eb.prepare(root, "fresh")
        require(cases == plan["cases"] and scenes == plan["scenes"], "Changed courses")
        by_case = {c["case"]: c for c in cases}
        build = root / "native"
        build.mkdir()
        (build / "g1_span_sim").symlink_to(eb.BIN)
        files = [p for p in root.iterdir() if p.suffix in (".txt", ".onnx")]

        def trial(r):
            c = by_case[r["case"]]
            with TemporaryDirectory(dir=root) as tmp:
                dst = Path(tmp)
                for f in files + [root / (c["course"] + ".mjb")]:
                    (dst / f.name).symlink_to(f)
                (dst / r["actor"]).mkdir()
                v = ev.sim.execute(build, dst, r["actor"], c, schedule, scenes)
                require(all(v[k] == r[k] for k in ev.HASHES.values()), "Trace mismatch")
                windows = model.extract(dst, v)
                require(len(windows) == r["plans"], "Lost admission")
                return windows

        data = []
        for i, w in enumerate(pool.map(trial, rows), 1):
            data.extend(w)
            if i % 20 == 0:
                print("Matched", i, len(data), flush=True)
    check(eb.BIN, plan["native"])
    path_id = sha(path)
    payload = dict(
        source=path_id,
        extraction=sha(Path(model.__file__)),
        runner=sha(Path(__file__)),
        episodes=len(rows),
        actors=ACTORS,
        windows=data,
    )
    TEMP.write_bytes(
        json.dumps(payload, separators=(",", ":"), allow_nan=False).encode()
    )


def report():
    data = ev.read(TEMP)
    check(OUT / "fresh.json", data["source"])
    check(Path(model.__file__), data["extraction"])
    check(Path(__file__), data["runner"])
    windows = data.pop("windows")
    reference = OUT / "contact-model.json"
    digest = sha(reference)
    metrics = model.score(windows)
    check(reference, digest)
    result = dict(
        **data,
        shadow_only=True,
        model=digest,
        matched_windows=len(windows),
        cache_sha256=sha(TEMP),
        metrics=metrics,
    )
    FINAL.write_bytes(
        (json.dumps(result, separators=(",", ":"), allow_nan=False) + "\n").encode()
    )
    print(FINAL, sha(FINAL))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cached", action="store_true")
    parser.add_argument("--jobs", type=int, default=6)
    args = parser.parse_args()
    if not args.cached:
        collect(args.jobs)
    report()
