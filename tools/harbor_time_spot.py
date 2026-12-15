"""Short follow-up window on the first three stress routes, no case selection."""

import argparse
import os
from pathlib import Path
import platform
from tempfile import TemporaryDirectory
import time

import numpy as np
from tools import harbor_time as h


def main(signal=None):
    fixed = h.ev.read(h.OUT / "time_fixed.json")
    native = h.sha(h.BIN)
    h.require(native == fixed["native"], "Native build changed")
    for p, expected in fixed["sources"].items():
        h.check(Path(p), expected)
    h.check(h.REFERENCE, fixed["reference"])
    frozen = h.ev.read(h.REFERENCE)["protocol"]
    cases = [c for c in frozen["cases"].values() if c["group"] == "stress"]
    h.require(len(cases) == 6, "Stress panel changed")
    rows = []
    streams = {m: [] for m in h.MODES}
    with TemporaryDirectory(dir="/dev/shm", prefix="harbor-spot-") as folder:
        root = Path(folder)
        _, _, scenes = h.ec.prepare(root, [(c, "s1") for c in cases])
        h.require(scenes == frozen["scenes"], "Scene drift")
        if signal:
            print("Ready for the supplemental window", flush=True)
            limit = time.monotonic() + 1200
            while not signal.is_file():
                h.require(time.monotonic() < limit, "Supplemental window timed out")
                time.sleep(0.5)
        for i, c in enumerate(cases[:3]):
            for m in h.MODES[::-1] if i % 2 else h.MODES:
                row, series = h.trial(
                    root, c, h.ev.SEEDS[i % 2], scenes[c["course"]], m, True, None
                )
                print(
                    row["key"],
                    m,
                    row["ticks"],
                    len(row["requests"]),
                    row["late"],
                    flush=True,
                )
                rows.append(row)
                streams[m].append(series)
    h.check(h.BIN, native)
    data = dict(
        study="spot",
        native=native,
        reference=h.sha(h.REFERENCE),
        kernel=platform.release(),
        cpus=sorted(os.sched_getaffinity(0)),
        sources=fixed["sources"],
        spot_source=h.sha(Path(__file__)),
        rows=rows,
        timing_us={
            m: {k: h.summary(np.concatenate([s[k] for s in arm]), 2000) for k in arm[0]}
            for m, arm in streams.items()
        },
    )
    h.write_json(h.OUT / "time_spot.json", data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--start-file", type=Path, help="Optional local marker for a preloaded test"
    )
    main(parser.parse_args().start_file)
