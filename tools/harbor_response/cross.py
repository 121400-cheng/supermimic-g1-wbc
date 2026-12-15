"""Replay the hybrid command train on native MuJoCo. Never call the policy."""

from pathlib import Path
import io
import numpy as np

from tools.bridge_review import digest, require
from tools.harbor_response import records as rec
from tools.harbor_handoff.protocol import raw, save_once
from tools.harbor_timing.plan import save_table

OUT = rec.LOOP
PAIRS = ("262-half", "267-half")


def simulate(root, pair, case):
    from tools.harbor_response import worker
    from tools.harbor_next import experiment as e

    _, _, scenes = e.native.hc.ec.prepare(root, [(case, "s2")])
    require(
        scenes[case["course"]] == raw(rec.old.plan.OUT / (pair[:3] + ".json"))["scene"],
        "Changed case",
    )
    meta = raw(OUT / (pair + ".json"))
    require(
        meta["reference"] == digest(rec.DRIVE / (pair + ".npz"))
        and meta["sha256"] == digest(OUT / (pair + ".npz"))
        and meta["worker"] == digest(rec.HERE / "worker.py"),
        "Invalid transfer",
    )
    result = {}
    with (
        np.load(rec.DRIVE / (pair + ".npz"), allow_pickle=False) as a,
        np.load(OUT / (pair + ".npz"), allow_pickle=False) as b,
    ):
        m, _ = worker.prepare_model(
            root / (case["course"] + ".mjb"),
            meta["joint_names"],
            rec.layout(a["normal"]),
        )
        for role in ("normal", "child"):
            native = a[role][-rec.STEPS :]
            live = b[role][-rec.STEPS :]
            out = []
            for frames in (native, live):
                for cast in (False, True):
                    z = frames.copy()
                    if cast:
                        z[0, 8:114] = b[role + "_init"]
                        z[:, 114:178] = frames[:, 114:178].astype("<f4")
                    out.append(worker.native_replay(m, z)[:, 42:71])
            require(np.array_equal(out[0], native[:, 742:771]), "Playback mismatch")
            result[pair + "_" + role] = np.stack(out)
    return result


def collect():
    import fcntl
    from tempfile import TemporaryDirectory
    from tools.harbor_next import experiment as e

    archive = OUT / "cross.npz"
    require(not archive.exists(), "Do not repeat")
    spec = raw(rec.old.plan.OUT / "protocol.json")
    with (e.native.WORK / "handoff.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        resources = e.native.check_resources()
        traces = {}
        for pair in PAIRS:
            with TemporaryDirectory(dir="/dev/shm", prefix="g1-cross-") as tmp:
                traces.update(
                    simulate(Path(tmp), pair, spec["groups"][pair[:3]]["case"])
                )
    buf = io.BytesIO()
    np.savez_compressed(buf, **traces)
    with archive.open("xb") as f:
        f.write(buf.getvalue())
    save_once(
        OUT / "cross.json",
        dict(
            sha256=digest(archive),
            resources=resources,
            source=digest(Path(__file__)),
            inputs={k: digest(OUT / (k + ".json")) for k in PAIRS},
            scope="Native integration on native inputs, rounded native, hybrid inputs, rounded hybrid. Velocities only. No control feedback during cross-replay.",
        ),
    )


def report():
    data = raw(OUT / "cross.json")
    require(
        digest(OUT / "cross.npz") == data["sha256"]
        and digest(Path(__file__)) == data["source"],
        "Probe drift",
    )
    rows = []
    with np.load(OUT / "cross.npz", allow_pickle=False) as probes:
        for pair in PAIRS:
            meta = raw(OUT / (pair + ".json"))
            require(
                data["inputs"][pair] == digest(OUT / (pair + ".json"))
                and meta["sha256"] == digest(OUT / (pair + ".npz")),
                "Source drift",
            )
            with np.load(OUT / (pair + ".npz"), allow_pickle=False) as b:
                for role in ("normal", "child"):
                    n, cast_n, h, cast_h = probes[pair + "_" + role]
                    opened = b[role + "_open"][:, 42:71]
                    closed = b[role + "_closed"][:, 42:71]
                    require(
                        np.array_equal(n, b[role + "_native"][:, 42:71]),
                        "Native mismatch",
                    )
                    # Sum at exactly the same joint and tick, not a sum of norms.
                    t, j = np.unravel_index(abs(closed - n).argmax(), n.shape)
                    idx = int(np.flatnonzero(rec.layout(b[role])["dof"][0] == j + 6)[0])
                    vals = [
                        float(z[t, j])
                        for z in (closed - n, h - n, cast_h - h, closed - cast_h)
                    ]
                    require(abs(vals[0] - sum(vals[1:])) < 1e-12, "Decomposition")
                    rows.append(
                        dict(
                            pair=pair,
                            arm="base" if role == "normal" else "half",
                            peak_ms=int(2 * (t + 1)),
                            joint=meta["joint_names"][idx],
                            signed_total=vals[0],
                            input_contrast=vals[1],
                            rounding_contrast=vals[2],
                            matched_input_backend=vals[3],
                            peak_native_cast=float(abs(cast_n - n).max()),
                            peak_open_aligned=float(abs(opened - cast_n).max()),
                            peak_closed_aligned=float(abs(closed - cast_h).max()),
                        )
                    )
    return rows


if __name__ == "__main__":
    import argparse

    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--collect", action="store_true")
    if cli.parse_args().collect:
        collect()
    rows = report()
    save_table(OUT / "cross.csv", rows)
    print(rows[-1])
