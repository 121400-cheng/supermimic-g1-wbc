"""Run python -m tools.verify_fusion_replay after building g1_replay and exporting both Fusion actors.

G1R2 transports only the 500 Hz sensor packets. The native controller and the
Python oracle each reconstruct the edge pair and policy history independently.
"""

from __future__ import annotations

import argparse
from collections import deque
from hashlib import sha256
import json
from pathlib import Path
import struct
import subprocess
import tempfile

import numpy as np
import onnx
import onnxruntime as ort

from cpp_deploy.verify_replay import CONFIG_KEYS, NO_SCAN_TIMESTAMP, OUTPUT, SEED, pack_frames, synthetic_trace
from fusion_policy import CONTRACT, UNAVAILABLE, filter_history
from tools.step_data import check, sha


def episodes(default_q):
    """Build valid wire records first. Inject single malformed frames after validation."""
    def frames(n, period=1, delay=0):
        x = synthetic_trace(default_q, n)
        tick = np.arange(n)
        sensor = np.maximum(0, tick - 4)
        for key in ("timestamp_us", "projected_gravity", "imu_ang_vel", "q", "dq"):
            x[key] = x[key][sensor]
        scan = x["scan"].reshape(n, 7, 9)
        scan[:, 0, 0] = -0.0  # Signed zero must survive byte-for-byte.
        for t in tick:
            col = 5 - t // 40
            scan[t, 1:6, col:col + 2] = -.61
        acquisition = np.maximum(0, tick - delay) // period * period
        x["scan"] = x["scan"][acquisition]
        x["scan_timestamp_us"] = acquisition * 2000
        x["cmd"][:, 0] = .72 + .07 * np.sin(tick * .04)
        # Raw G1R2 rows use the 997-input scan layout even for a 999-input actor.
        return pack_frames(x, 997, [])

    delayed = frames(180, delay=4)
    yield "delayed", delayed, None
    yield "held", frames(140, period=20, delay=6), None
    missing = frames(30)
    missing["scan_timestamp_us"] = NO_SCAN_TIMESTAMP
    yield "unclocked", missing, None

    altered = frames(100)
    grid = altered["scan"].reshape(-1, 7, 9)
    grid[10] = 0
    grid[20, :, 2] = -.61  # Disjoint depressions.
    grid[30, :, 7:] = -.61  # No visible exit.
    altered["cmd"][[40, 50], 0] = (.34, 1.18)
    grid[60] = 0
    grid[60, :, 0] = -.61  # Clipped entry.
    altered["scan_timestamp_us"][61:71] = 120000  # Changed grid under a repeated timestamp.
    yield "geometry_and_velocity", altered, None

    frozen = frames(54)
    frozen["scan_timestamp_us"][:42] = 0
    frozen["scan"][:42] = frozen["scan"][0]
    # Age 60 ms still contributes, 80 ms bypasses, 82 ms latches a stop until reset.
    yield "frozen", frozen, 41
    for fault in ("future", "reordered", "nonfinite"):
        bad = frames(24)
        if fault == "nonfinite":
            bad["scan"][7, 62] = np.nan
        else:
            bad["scan_timestamp_us"][7] = 14001 if fault == "future" else 11999
        yield fault, bad, 7
    yield "after_reset", delayed.copy(), None


def exact(label, actual, expected):
    # Integer views detect even a changed zero sign. NaNs must never match by accident.
    if not np.isfinite(expected).all():
        raise ValueError(f"{label}: non-finite oracle")
    indices = np.flatnonzero(actual.view("<u4") != expected.view("<u4"))
    if indices.size:
        i = indices[0]
        raise ValueError(f"{label}[{i}] native={actual[i]} oracle={expected[i]}")


def compare(stream, session, config, name, frames, stop):
    default_q, scale = config[:2]
    sample = frames[:stop:10]
    edges = filter_history(sample["scan"], sample["cmd"][:, 0], sample["now_us"], sample["scan_timestamp_us"])
    valid = edges[:, 0] != UNAVAILABLE
    expected = {"unclocked": "000", "geometry_and_velocity": "1000001011", "frozen": "11110"}
    if name in expected and "".join("1" if v else "0" for v in valid) != expected[name]:
        raise ValueError(f"{name}: unexpected edge availability")
    history = deque(maxlen=10)
    action = np.zeros(29, dtype="<f4")
    decisions = 0
    digest = sha256()
    for tick, frame in enumerate(frames):
        label = f"{name} tick {tick}"
        received = stream.read(OUTPUT.itemsize)
        digest.update(received)
        row = np.frombuffer(received, dtype=OUTPUT, count=1)[0]
        stopped = stop is not None and tick >= stop
        if row["estop"] != int(stopped):
            raise ValueError(f"{label}: incorrect stop latch")
        if not stopped and tick % 10 == 0:
            step = (frame["projected_gravity"], frame["imu_ang_vel"], frame["q"] - default_q,
                    frame["dq"], action)
            history.extend([step] * (1 if tick else 10))
            terms = [np.concatenate(column) for column in zip(*history)]
            obs = np.concatenate([*terms, frame["cmd"], frame["scan"], edges[decisions]])
            received = stream.read(999 * 4)
            digest.update(received)
            exact(label + " obs", np.frombuffer(received, dtype="<f4", count=999), obs)
            action = session.run(["actions"], {"obs": obs[None, :]})[0][0]
            decisions += 1
        if row["policy_ticks"] != decisions:
            raise ValueError(f"{label}: incorrect decision count")
        exact(label + " action", row["raw_action"], action)
        target = frame["q"] if stopped else default_q + scale * action
        exact(label + " target", row["q_des"], target)
    return dict(ticks=len(frames), packets=decisions, valid_edges=int(valid.sum()),
                bypass=int((~valid).sum()), stop_tick=stop, output_sha256=digest.hexdigest())


def verify(binary, model):
    manifest = json.loads(model.with_name("manifest.json").read_bytes())
    check(model, manifest["sha256"])
    check(Path("cpp_deploy/include/edge_history.hpp"), manifest["header_sha256"])
    check(Path("fusion_policy.py"), manifest["reference_sha256"])
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = opts.inter_op_num_threads = 1
    session = ort.InferenceSession(str(model), opts, providers=["CPUExecutionProvider"])
    meta = session.get_modelmeta().custom_metadata_map
    if meta.get("fusion_contract") != CONTRACT or session.get_inputs()[0].shape != [1, 999]:
        raise ValueError(f"Invalid Fusion contract in {model}")
    config = np.array([meta[key].split(",") for key in CONFIG_KEYS], dtype="<f4")
    if config.shape != (4, 29) or not np.isfinite(config).all():
        raise ValueError("Malformed joint configuration")
    trials = list(episodes(config[0]))
    with tempfile.TemporaryDirectory() as tmp:
        src, dst = Path(tmp) / "frames.bin", Path(tmp) / "outputs.bin"
        with src.open("wb") as stream:
            stream.write(struct.pack("<4sII", b"G1R2", 999, len(trials)))
            config.tofile(stream)
            for _, frames, _ in trials:
                stream.write(struct.pack("<I", len(frames)))
                frames.tofile(stream)
        proc = subprocess.run([binary, model, src, dst], text=True, stdout=subprocess.PIPE, check=True)
        if proc.stdout.strip() != ort.__version__:
            raise ValueError("Mismatched native and Python ORT versions")
        with dst.open("rb") as stream:
            cases = {name: compare(stream, session, config, name, frames, stop)
                     for name, frames, stop in trials}
            if stream.read(1) or cases["delayed"] != cases["after_reset"]:
                raise ValueError("Trailing output or non-repeatable reset")

        # Mutate only metadata on disposable copies. Require the precise loader error.
        clone = onnx.load(model)
        props = dict(meta)
        props.pop("fusion_contract")
        for variant in ("missing", "wrong"):
            if variant == "wrong":
                props["fusion_contract"] = CONTRACT + "-wrong"
            onnx.helper.set_model_props(clone, props)
            candidate = Path(tmp) / f"{variant}.onnx"
            onnx.save(clone, candidate)
            result = subprocess.run([binary, candidate, src, Path(tmp) / variant], text=True, capture_output=True)
            if result.returncode != 1 or f"fusion_contract={CONTRACT}" not in result.stderr:
                raise ValueError(f"{variant}: incorrect native contract check: {result.stderr}")
        return dict(model_sha256=manifest["sha256"], input_sha256=sha(src), cases=cases,
                    rejected_contracts=["missing", "wrong"], reset_bit_exact=True,
                    packets=sum(case["packets"] for case in cases.values()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build-dir", type=Path, default=Path("/tmp/g1_fusion_sil"))
    parser.add_argument("--root", type=Path, default=Path("runs/g1_fusion"))
    parser.add_argument("--output", type=Path, default=Path("review/g1-fusion/packet.json"))
    args = parser.parse_args()
    binary = args.build_dir / "g1_replay"
    actors = {name: verify(binary, args.root / "models" / name / "perceptive.onnx")
              for name in ("fusion_s1", "fusion_s2")}
    sources = [Path(__file__), Path("fusion_policy.py"), Path("cpp_deploy/verify_replay.py"),
               Path("cpp_deploy/include/edge_history.hpp"), binary, args.build_dir / "libg1_controller.so"]
    report = dict(protocol="G1R2", input_dim=999, contract=CONTRACT, synthetic_seed=SEED,
                  ort=ort.__version__, hashes={p.name: sha(p) for p in sources},
                  bit_exact=["obs", "raw_action", "q_des"], actors=actors, passed=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"{sum(actor['packets'] for actor in actors.values())} bit-exact packets: {args.output}")


if __name__ == "__main__":
    main()
