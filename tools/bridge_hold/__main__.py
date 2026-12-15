"""Rebuild or verify the Bridge powered transfer panel."""

import argparse
import json
from pathlib import Path
import tempfile

from tools import bridge_hold as h


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=h.OUT)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.verify:
        h.verify(json.loads(args.out.read_bytes()))
    else:
        with tempfile.TemporaryDirectory(prefix="bridge-hold-", dir="/tmp") as tmp:
            folder = Path(tmp)
            with h.scenes(folder):
                panel = h.fixtures()
                exe = h.compile_bench(folder)
                h.simulate(folder, exe, panel)
                doc = h.report(h.study(folder, panel))
            h.verify(doc)
            args.out.parent.mkdir(exist_ok=True, parents=True)
            args.out.write_bytes(
                (json.dumps(doc, indent=2, allow_nan=False) + "\n").encode()
            )
    print(args.out, h.sha(args.out), flush=True)


if __name__ == "__main__":
    main()
