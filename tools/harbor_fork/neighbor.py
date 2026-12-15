"""Specialize the immutable 267 mm experiment for the single historical 262 mm case."""

import argparse
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from tools.bridge_review import digest, require, ROOT, verify_sources
from tools.harbor_handoff.protocol import raw
from tools.harbor_fork import review as old

OUT = old.OUT / "262"
LOCK = "cf672fcbec0a60d69a2a9d70c9d877a31e9e7f644ca8caaa5df29afbb9fd057b"
BUILD = Path("/tmp/g1_harbor_fork262")
RUNNER = (
    BUILD
    / "wall/expiry/bridge/guard/pulse/accord/pact/strata/tempo/landing/anchor/runner"
)


def checked(s, edits):
    for before, after, n in edits:
        require(s.count(before) == n, "Parent changed: " + before)
        s = s.replace(before, after)
    return s


def protocol():
    path = OUT / "protocol.json"
    require(digest(path) == LOCK, "Wrong scenario")
    spec = raw(path)
    for name, h in spec["source"].items():
        require(digest(old.OUT.parent / name) == h, "Different reference")
    verify_sources(raw(old.OUT / "noop.json")["sources"])
    case = raw(old.OUT.parent / "wall/protocol.json")["groups"]["262"]["case"]
    require(
        not case["timed"]
        and not case["dynamic"]
        and case["seed"] == spec["seed"]
        and case["case"] == spec["case"]
        and not {"--async", "--fallback", "--durations"}.intersection(case["flags"]),
        "Unexpected runner mode",
    )
    return spec


def build():
    import mujoco
    import onnxruntime

    protocol()
    require(not BUILD.exists(), "Use a clean build location")
    subprocess.run(
        [
            "cmake",
            "-S",
            old.HERE,
            "-B",
            BUILD,
            "-G",
            "Ninja",
            "-DCMAKE_BUILD_TYPE=Release",
            "-DPY=" + sys.executable,
            "-DORT_LIB_DIR=" + onnxruntime.__path__[0] + "/capi",
            "-DMUJOCO_DIR=" + mujoco.__path__[0],
        ],
        check=True,
    )
    main = RUNNER / "main.cpp"
    main.write_bytes(
        checked(
            main.read_text(), [("opt.seed!=966326", "opt.seed!=983211", 1)]
        ).encode()
    )
    header = checked(
        (old.HERE / "branch.hpp").read_text(),
        [("edge = 2044", "edge = 2070", 1), ("sent != 2041", "sent != 2067", 1)],
    )
    with (RUNNER / "branch.hpp").open("xb") as f:
        f.write(header.encode())
    subprocess.run(
        ["cmake", "--build", BUILD, "--target", "g1_reach_sim", "-j", "2"], check=True
    )


def sources():
    # Preserve hashed historical scripts. Generate only transient parameter substitutions.
    spec = protocol()
    review = checked(
        (old.HERE / "review.py").read_text(),
        [
            (
                "HERE = Path(__file__).resolve().parent",
                'HERE = ROOT / "tools/harbor_fork"',
                1,
            ),
            ('/g1-harbor-handoff/fork"', '/g1-harbor-handoff/fork/262"', 1),
            (old.LOCK, LOCK, 1),
            ("OUT.parent / ", "OUT.parent.parent / ", 2),
            ("wall/267.json", "wall/262.json", 1),
            ("2044", str(spec["split_tick"]), 2),
            ("2041", str(spec["post_tick"]), 1),
            ("4414", str(spec["first_wall_ms"]), 1),
        ],
    )
    run = checked(
        (old.HERE / "run.py").read_text(),
        [
            (
                "from tools.harbor_fork import review as audit",
                "import neighbor_review as audit",
                1,
            ),
            ("/tmp/g1_harbor_fork/isolated/wall", str(BUILD.as_posix()) + "/wall", 1),
            ("OUT.parent / ", "OUT.parent.parent / ", 4),
            ("wall/267.json", "wall/262.json", 1),
            ('["groups"]["267"]', '["groups"]["262"]', 1),
            ("[882, 2041]", "[886, 2067]", 1),
            ('"threads.cpp",', '"threads.cpp","neighbor.py",', 1),
            (
                "sensor_rows=len(rows),",
                'sensor_rows=len(rows),jump_ticks=jump_ticks(paths["diag"],result["above950"]),',
                1,
            ),
            ("def capture(", JUMP + "\ndef capture(", 1),
        ],
    )
    return review, run


JUMP = """
def jump_ticks(path,total):
    import numpy as np
    from tools.strata_slew import channels
    d=native.ac.columns(path.read_bytes(),"packet receiving leg out_h out_k out_a".split())
    sent=channels(d,"out")
    prev=np.vstack((np.zeros((1,6)),sent[:-1]))
    hits=native.indices(abs(sent-prev).max(axis=1)>0.95001)
    require(len(hits)==total,"Torque scoring changed")
    return hits
"""


def run(mode, collect=False):
    review, runner = sources()
    with TemporaryDirectory(prefix="g1-neighbor-code-") as tmp:
        path = Path(tmp)
        (path / "neighbor_review.py").write_bytes(review.encode())
        (path / "neighbor_run.py").write_bytes(runner.encode())
        for script in (
            ["neighbor_run.py", "neighbor_review.py"]
            if collect
            else ["neighbor_review.py"]
        ):
            subprocess.run(
                [sys.executable, "-B", path / script, mode],
                check=True,
                cwd=ROOT,
                env=dict(os.environ, PYTHONPATH=str(ROOT)),
            )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("build", "noop", "shadow", "check"))
    action = cli.parse_args().action
    if action == "build":
        build()
    elif action == "check":
        for arm in ("noop", "shadow"):
            run(arm)
    else:
        run(action, True)
