"""Recover policy-time examples from the previous audited SIL campaign on CPU.

The deployment observation retains its actual sensor delays and action history.
Targets are simultaneous or future simulator measurements in world axes.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np

SUMMARY = "09918cd30861ac45798ba71548ef8d4ed64f04b70b280383a9d2d323c13e9f96"
MATRIX = "8a8b9a81f497a8e9390db079e9ff1a9ea3b25a2a0b1227047d5e0a091c0a6a96"
ACTORS = tuple(f"{name}_s{n}" for name in ("default", "specialist", "route", "plan") for n in (1, 2))
SIDES = ("left", "right")
MAX_TILT = 25.0
FUTURE = 50
STRIDE = 10
TOLERANCE = 1.0e-4


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def check(path, expected):
    if sha(path) != expected:
        raise ValueError(f"SHA-256 mismatch: {path}")


def select(rows):
    split = {}
    selected = []
    seen = set()
    for row in rows:
        actor = row["actor"]
        if actor not in ACTORS:
            raise ValueError("Unexpected policy")
        scene = row["scene"]
        profile = row["profile"]
        keep = (scene == "gap" and profile in ("combined", "clean")) or (
            actor.startswith("default_") and scene in ("flat", "stairs") and profile == "combined"
        )
        if not keep:
            continue
        key = actor, row["case"]
        if key in seen:
            raise ValueError("Duplicate trial")
        seen.add(key)
        if (
            row["split"] not in ("regression", "holdout")
            or split.setdefault(row["course"], row["split"]) != row["split"]
        ):
            raise ValueError("Course crosses the training/validation boundary")
        selected.append(row)
    return selected


def pack(history, cmd, scan):
    """Convert time-major 10x93 history to the native five term-major blocks."""
    n = len(history)
    if history.shape != (n, 10, 93) or cmd.shape != (n, 4) or scan.shape != (n, 63):
        raise ValueError("Wrong observation layout")
    blocks = np.split(history, (3, 6, 35, 64), axis=2)
    obs = np.concatenate([*(x.reshape(n, -1) for x in blocks), cmd, scan], axis=1)
    return np.ascontiguousarray(obs, dtype=np.float32)


def examples(d, obs, raw):
    n = len(d)
    if not np.allclose(d["t"], (1 + np.arange(n)) / 500.0, atol=1e-8, rtol=0):
        raise ValueError("Expected an unbroken 500 Hz post-step clock")
    count = (n + STRIDE - 1) // STRIDE
    if obs.shape != (count, 997) or raw.shape != (count, 29):
        raise ValueError("Missing policy samples")
    # Tick zero has no preceding post-integration state in the CSV.
    tick = np.arange(STRIDE, n - FUTURE + 1, STRIDE, dtype=np.int64)
    if not len(tick):
        raise ValueError("No complete time window")
    now = tick - 1
    future = now + FUTURE
    base = d["x"][now]

    def both(key, indices):
        return np.stack([d[s + "_" + key][indices] for s in SIDES], axis=-1)

    def positions(indices):
        return np.stack(
            (both("ankle_x", indices) - base[:, None], both("sole_z", indices)), axis=-1
        ).astype(np.float32)

    bad = (
        (d["stop"] != 0)
        | (d["survived"] != 1)
        | (d["fail_drop"] != 0)
        | (d["z_stance"] < -0.35)
        | (d["torso_tilt_deg"] > MAX_TILT)
        | (d["pelvis_tilt_deg"] > MAX_TILT)
    )
    invalid = np.r_[0, bad.cumsum()]
    labels = dict(
        tick=tick,
        obs=obs[tick // STRIDE].astype(np.float32),
        raw_action=raw[tick // STRIDE].astype(np.float32),
        foot=positions(now),
        future=positions(future),
        load=both("support_fz", now).astype(np.float32),
        future_load=both("support_fz", future).astype(np.float32),
        valid=invalid[future + 1] == invalid[now],
        wall=both("wall", now).astype(bool),
        future_wall=both("wall", future).astype(bool),
    )
    if not all(np.isfinite(x).all() for x in labels.values()):
        raise ValueError("Nonfinite example")
    return labels


def check_actions(session, obs, raw):
    name = session.get_inputs()[0].name
    errors = []
    for x, y in zip(obs, raw, strict=True):
        result = np.asarray(session.run(None, {name: x[None]})[0])
        if result.shape != (1, 29):
            raise ValueError("Unexpected policy output")
        errors.append(np.abs(result[0] - y).max())
    worst = float(np.max(errors))
    if not np.isfinite(worst) or worst > TOLERANCE:
        raise ValueError(f"Reconstructed observation does not reproduce recorded actions: {worst}")
    return worst


def capture_episode(root, build, out, row, model, session):
    from tools.check_stride import capture
    from tools.foothold_phase import read_csv
    from tools.verify_actor_traces import _history

    src = root / "eval"
    path = src / row["csv"]
    check(path, row["csv_sha256"])
    check(src / row["servo_file"], row["servo_sha256"])
    frames, default, _, trace_sha = capture(root, build, model, row)
    d = read_csv(path)
    if len(d) != len(frames) or not all(np.isfinite(d[k]).all() for k in d.dtype.names):
        raise ValueError("Missing or nonfinite raw ticks")
    hist = _history(frames, frames["raw_action"], default)
    decisions = frames[::STRIDE]
    obs = pack(hist, decisions["cmd"], decisions["scan"])
    worst = check_actions(session, obs, decisions["raw_action"])
    values = examples(d, obs, decisions["raw_action"])
    file = Path(row["actor"]) / (row["case"] + ".npz")
    target = out / file
    if target.exists():
        with np.load(target, allow_pickle=False) as data:
            if set(data.files) != set(values) or any(
                not np.array_equal(data[k], v) for k, v in values.items()
            ):
                raise ValueError(f"Existing file differs from replay: {target}")
    else:
        with target.open("xb") as f:
            np.savez_compressed(f, **values)
    return dict(
        file=file.as_posix(),
        sha256=sha(target),
        **{
            k: row[k]
            for k in (
                "actor",
                "case",
                "course",
                "scene",
                "split",
                "profile",
                "ticks",
                "csv_sha256",
                "servo_sha256",
            )
        },
        onnx_sha256=model["sha256"],
        trace_sha256=trace_sha,
        frames=len(values["tick"]),
        valid=int(values["valid"].sum()),
        policy_checked=len(obs),
        max_action_error=worst,
    )


def save_index(out, meta, episodes, complete):
    report = dict(
        **meta,
        complete=complete,
        frames=sum(r["frames"] for r in episodes),
        valid=sum(r["valid"] for r in episodes),
        max_action_error=max(r["max_action_error"] for r in episodes),
        episodes=episodes,
    )
    target = out / ("index.json" if complete else "partial.json")
    tmp = out / "progress.tmp"
    tmp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(target)


def run(root, build, out, jobs, resume=False):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    import onnxruntime as ort
    import torch
    from tools.eval_stride import old

    torch.set_num_threads(1)
    start = time.monotonic()
    src = root / "eval"
    check(src / "summary.json", SUMMARY)
    check(src / "matrix.json", MATRIX)
    for name, digest in old.PINNED.items():
        check(build / name, digest)
    audit = json.loads((root / "audit.json").read_bytes())
    report = json.loads((src / "summary.json").read_bytes())
    frozen = json.loads((src / "matrix.json").read_bytes())
    if not (
        audit["summary_sha256"] == SUMMARY
        and audit["matrix_sha256"] == MATRIX
        and audit["native_regenerated"]
        and report["complete"]
        and report["matrix_sha256"] == MATRIX
        and set(report["models"]) == set(ACTORS) == set(audit["actors"])
    ):
        raise ValueError("Not the audited stride run")
    selection = select(report["episodes"])
    cases = {c["case"]: c for c in frozen["protocol"]["cases"]}
    if len(selection) != 208 or any(
        any(row[k] != v for k, v in cases[row["case"]].items()) for row in selection
    ):
        raise ValueError("Expected exactly 208 audited episodes")
    scenes = {r["course"]: frozen["scenes"][r["course"]] for r in selection}
    meta = dict(
        schema=1,
        root=str(root),
        summary_sha256=SUMMARY,
        matrix_sha256=MATRIX,
        audit_sha256=sha(root / "audit.json"),
        policy_hz=50,
        physics_hz=500,
        future_ms=100,
        source_hashes={
            p.name: sha(p)
            for p in (
                Path(__file__),
                Path("tools/check_stride.py"),
                Path("tools/verify_actor_traces.py"),
                Path("tools/foothold_phase.py"),
            )
        },
        training_split="regression",
        validation_split="holdout",
        sides=SIDES,
        scenes=scenes,
        layout="g30,gyro30,q290,dq290,previous_action290,command4,scan63",
        target="world ankle x minus current world pelvis x; absolute sole z; upward normal N",
        valid_rule="inclusive 0..100 ms: alive, no stop/drop, stance >= -0.35 m, torso and pelvis <= 25 deg",
    )
    if (out / "index.json").exists():
        raise FileExistsError("Complete dataset already exists")
    out.mkdir(parents=True, exist_ok=resume)
    opt = ort.SessionOptions()
    opt.intra_op_num_threads = 1
    opt.inter_op_num_threads = 1
    episodes = []
    verified = set()
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        for actor in ACTORS:
            info = report["models"][actor]
            policy = src / info["relative_path"]
            check(policy, info["sha256"])
            session = ort.InferenceSession(
                str(policy), sess_options=opt, providers=["CPUExecutionProvider"]
            )
            (out / actor).mkdir(exist_ok=resume)
            batch = [r for r in selection if r["actor"] == actor]
            for row in batch:
                key = row["course"]
                if key not in verified:
                    check(src / (key + ".mjb"), scenes[key]["sha256"])
                    verified.add(key)
            jobs_in_order = [
                pool.submit(capture_episode, root, build, out, row, info, session) for row in batch
            ]
            for i, job in enumerate(jobs_in_order):
                episodes.append(job.result())
                if len(episodes) <= 3 or i == len(batch) - 1:
                    save_index(out, meta, episodes, False)
                    print(
                        actor,
                        len(episodes),
                        "episodes",
                        round(time.monotonic() - start, 2),
                        "s",
                        flush=True,
                    )
    check(src / "summary.json", SUMMARY)
    check(src / "matrix.json", MATRIX)
    save_index(out, meta, episodes, True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("runs/g1_stride"))
    p.add_argument("--build", type=Path, default=Path("/tmp/g1_servo_sil"))
    p.add_argument("--output", type=Path, default=Path("runs/g1_step/data"))
    p.add_argument(
        "--resume", action="store_true", help="Recapture and verify any saved episodes before continuing"
    )
    p.add_argument("--jobs", type=int, choices=(1, 2, 3), default=3)
    args = p.parse_args()
    run(args.root, args.build, args.output, args.jobs, args.resume)
