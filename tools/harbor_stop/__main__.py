"""Rebuild the Harbor stop SIL panel or check the saved evidence."""

import argparse
import json
from pathlib import Path
import tempfile
from tools import harbor_stop as hs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--out", type=Path, default=hs.OUT)
    args = parser.parse_args()
    if args.verify:
        hs.verify(json.loads(args.out.read_bytes()))
    else:
        with tempfile.TemporaryDirectory(dir="/tmp", prefix="harbor-stop-") as tmp:
            folder = Path(tmp)
            with hs.b.scenes(folder):
                hs.references()
                panel = hs.c.fixtures()
                exe = hs.c.compile_bench(folder)
                hs.overlay(folder)
                hs.c.simulate(folder, exe, list(hs.jobs(panel)))
                doc = hs.report(*hs.study(folder, panel))
                hs.verify(doc)
                args.out.parent.mkdir(exist_ok=True, parents=True)
                args.out.write_bytes(
                    (
                        json.dumps(doc, allow_nan=False, separators=(",", ":")) + "\n"
                    ).encode()
                )
    print(args.out, hs.sha(args.out))


if __name__ == "__main__":
    main()
