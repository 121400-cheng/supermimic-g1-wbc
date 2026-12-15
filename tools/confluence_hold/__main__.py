"""Verify the existing Confluence panel or reproduce it in a private fixture."""

import argparse
import json
from pathlib import Path
import tempfile
from tools import confluence_hold as c


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--out", type=Path, default=c.OUT)
    args = parser.parse_args()
    if args.verify:
        c.verify(json.loads(args.out.read_bytes()))
    else:
        with tempfile.TemporaryDirectory(dir="/tmp", prefix="confluence-hold-") as temp:
            d = Path(temp)
            with c.b.scenes(d):
                panel = c.fixtures()
                exe = c.compile_bench(d)
                c.simulate(d, exe, list(c.jobs(panel)))
                doc = c.report(*c.study(d, panel))
                c.verify(doc)
            args.out.parent.mkdir(exist_ok=True, parents=True)
            args.out.write_bytes(
                (
                    json.dumps(doc, allow_nan=False, separators=(",", ":")) + "\n"
                ).encode()
            )
    print(args.out, c.sha(args.out))


if __name__ == "__main__":
    main()
