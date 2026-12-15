"""Compare on-demand and unconditional ONNX execution on identical contiguous native Relay observations."""
from __future__ import annotations

import argparse
import csv
from itertools import permutations
import json
from pathlib import Path
import platform
from time import perf_counter_ns

import numpy as np
import onnxruntime as ort

from tools import eval_relay as ev
from tools.check_relay import packets
from tools.export_step import session
from tools.horizon_timing import affinity, competitor, distribution
from tools.relay_realtime import run as replay
from tools.servo_stress import require
from tools.step_data import check, sha
from tools.train_step import write_json

ORDER = tuple(permutations(("relay", "direct", "lead")))
START, COUNT = 40, 64


def prepare(root):
    folder = root/"eval"
    report = ev.read(folder/"summary.json")
    proof = ev.read(root/"audit.json")
    check(folder/"summary.json", proof["summary_sha256"])
    require(proof["native_regenerated"] and proof["episodes"] == 288, "No native proof")
    old, _ = ev.source_docs()
    nets, inputs, hashes = {}, [], {}
    for seed in ev.SEEDS:
        name = "relay_"+seed
        actor = root/"models"/name
        check(actor/"manifest.json", report["models"][name]["manifest_sha256"])
        manifest = ev.read(actor/"manifest.json")
        files = dict(relay=actor/"perceptive.onnx", direct=actor/"direct.onnx",
                     lead=ev.model_path(root, old, "lead_"+seed))
        for arm, path in files.items():
            digest = manifest["direct_sha256"] if arm == "direct" else report["models"][arm+"_"+seed]["sha256"]
            check(path, digest)
            hashes[arm+"_"+seed] = digest
        nets[seed] = {a: session(f) for a, f in files.items()}
        for row in report["episodes"]:
            if row["actor"] != name or row["split"] != "holdout":
                continue
            x, actual, *_ = packets(root, row)
            require(len(x) > START, "Trajectory too short for first crossing")
            for k in range(START, min(START+COUNT, len(x))):
                inputs.append((seed, row["case"], k*10, x[k:k+1], actual[k]))
    require(len({(s, c) for s, c, *_ in inputs}) == 42, "Missing timing trajectory")
    return proof["summary_sha256"], hashes, nets, inputs


def measure(nets, inputs, mode):
    rows = []
    for seed in ev.SEEDS:
        for net in nets[seed].values():
            for _, _, _, x, _ in inputs[:64]:
                net.run(None, {"obs": x})
    for i, (seed, case, tick, x, actual) in enumerate(inputs):
        order = ORDER[i % len(ORDER)]
        feed = {"obs": x}
        row = dict(mode=mode, seed=seed, case=case, repeat=0, tick=tick, order="-".join(order),
                   bypass=bool(x[0, -2] >= x[0, -1]))
        for arm in order:
            net = nets[seed][arm]
            start = perf_counter_ns()
            y, = net.run(None, feed)
            row[arm+"_ns"] = perf_counter_ns()-start
            require(y.shape == (1, 29) and np.isfinite(y).all(), "Invalid output")
            if arm != "lead":
                require(np.array_equal(y[0], actual), "Dispatch changed the native action")
        rows.append(row)
    return rows


def stats(rows):
    require(rows, "No paired timing records")
    out = {k: distribution([r[k+"_ns"] for r in rows]) for k in ("relay", "direct", "lead")}
    out["paired_relay_minus_direct"] = distribution([r["relay_ns"]-r["direct_ns"] for r in rows], signed=True)
    return out


def run(root, review):
    checksum, hashes, nets, samples = prepare(root)
    with affinity(True) as cpu:
        rows = measure(nets, samples, "host")
        with competitor(cpu):
            rows += measure(nets, samples, "shared_cpu")
    raw = root/"timing.csv"
    with raw.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    modes = {}
    for mode in ("host", "shared_cpu"):
        sub = [r for r in rows if r["mode"] == mode]
        modes[mode] = dict(pooled=stats(sub), bypass=stats([r for r in sub if r["bypass"]]),
                           ordered=stats([r for r in sub if not r["bypass"]]))
        print(mode, json.dumps(modes[mode]["pooled"]["relay"]), flush=True)
    report = dict(summary_sha256=checksum, model_sha256=hashes, raw_sha256=sha(raw), source_sha256=sha(Path(__file__)),
                  platform=platform.platform(), ort=ort.__version__, cpu=cpu, modes=modes,
                  trajectories=42, frames_per_mode=len(samples), dispatch_exact=True,
                  protocol="First crossing, contiguous 50 Hz slots 40..103 or end of episode. Each trace starts "
                           "a separate scheduler replay. Six interleaved orders, 64 warmups per model. "
                           "One thread on a pinned logical CPU, host and same-core SHA-256 contention. "
                           "Includes session.run only. Direct forces the same head on all inputs. "
                           "The measurements are neither device guarantees nor asynchronous closed-loop runs.")
    write_json(review/"timing.json", report)
    replay(raw, review/"relay_realtime.json", "relay_ns", "lead_ns", report["raw_sha256"])
    replay(raw, review/"direct_realtime.json", "direct_ns", "lead_ns", report["raw_sha256"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ev.ROOT)
    p.add_argument("--review", type=Path, default=ev.REVIEW)
    args = p.parse_args()
    run(args.root, args.review)
