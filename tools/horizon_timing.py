"""Paired Lead/Horizon host timings, boundary bypass and offline deadline sensitivity."""
from __future__ import annotations

import argparse
from contextlib import contextmanager, nullcontext
import csv
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import platform
from time import monotonic, perf_counter_ns

import numpy as np

from fusion_policy import CONTRACT, SAMPLES, UNAVAILABLE, filter_history
from tools import eval_horizon as study
from tools.fusion_latency import BUDGET_NS, WARMUP, recordings, timed
from tools.lead_servo import INDEX
from tools.servo_stress import require
from tools.step_data import check, sha

ARMS = ("lead", "horizon")
RECOVERY = 50


def _compete(cpu, ready, stop):
    """One bounded, isolated compute worker. No simulation, device access or disk I/O."""
    os.sched_setaffinity(0, {cpu})
    block = bytes(65536)
    limit = monotonic()+600.
    ready.set()
    while not stop.is_set() and monotonic() < limit:
        hashlib.sha256(block).digest()


@contextmanager
def competitor(cpu):
    ctx = multiprocessing.get_context("spawn")
    ready, stop = ctx.Event(), ctx.Event()
    worker = ctx.Process(target=_compete, args=(cpu, ready, stop), daemon=True)
    worker.start()
    try:
        require(ready.wait(30), "Could not start shared CPU worker")
        yield
        require(worker.is_alive(), "Shared CPU worker stopped early")
    finally:
        stop.set()
        worker.join(timeout=3)
        if worker.is_alive():
            worker.terminate()
            worker.join()


@contextmanager
def affinity(contended):
    if not contended:
        yield None
        return
    require(hasattr(os, "sched_setaffinity"), "--contended requires Linux or WSL CPU affinity support")
    original = os.sched_getaffinity(0)
    cpu = max(original)
    try:
        os.sched_setaffinity(0, {cpu})
        yield cpu
    finally:
        os.sched_setaffinity(0, original)


def models(root, source, seed):
    import onnxruntime as ort

    frozen = json.loads((source/"summary.json").read_bytes())["models"]
    folder = root/"models"/("horizon_"+seed)
    manifest = json.loads((folder/"manifest.json").read_bytes())
    base, lead = [frozen[a+"_"+seed] for a in ("base", "lead")]
    require(manifest["arm"] == "horizon" and manifest["factors"] == [1, 1, 1] and manifest["seed"] == seed
            and manifest["reference_sha256"] == lead["sha256"] and manifest["base_sha256"] == base["sha256"],
            "Unpaired model lineage")
    paths = (source/base["relative_path"], source/lead["relative_path"], folder/"perceptive.onnx")
    control_keys = ("joint_names", "default_joint_pos", "action_scale", "joint_stiffness", "joint_damping")
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    sessions, hashes = {}, {}
    for arm, path, meta in zip(("base", *ARMS), paths, (base, lead, manifest), strict=True):
        check(path, meta["sha256"])
        hashes[arm+"_"+seed] = meta["sha256"]
        net = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
        (x,), (y,) = net.get_inputs(), net.get_outputs()
        width = 997 if arm == "base" else 999
        require(x.name == "obs" and x.shape == [1, width] and y.name == "actions" and y.shape == [1, 29]
                and x.type == y.type == "tensor(float)", "Wrong inference contract")
        props = net.get_modelmeta().custom_metadata_map
        config = "".join(f"{k}={props[k]}\n" for k in control_keys).encode()
        require(hashlib.sha256(config).hexdigest() == study.CONTROL_SHA, "Control metadata changed")
        if width == 999:
            require(props.get("fusion_contract") == CONTRACT and props["lead_arm"] == arm
                    and props["lead_seed"] == seed, "Wrong edge or model contract")
        if arm == "horizon":
            require(props["horizon_reference_sha256"] == lead["sha256"], "Wrong reference")
        sessions[arm] = net
    return sessions, hashes


def bypass(nets, frames):
    """Verify that replacing previously available edges with a sentinel restores Base."""
    counts = {a: 0 for a in ARMS}
    n = 0
    for _, _, x in frames[::12]:
        if x[997] == UNAVAILABLE:
            continue
        invalid = x.copy()
        invalid[997:] = UNAVAILABLE
        baseline = nets["base"].run(None, {"obs": x[None, :997]})[0]
        for arm in ARMS:
            active = nets[arm].run(None, {"obs": x[None]})[0]
            muted = nets[arm].run(None, {"obs": invalid[None]})[0]
            require(np.array_equal(muted, baseline), "Invalid-edge fallback differs from Base")
            counts[arm] += int(np.max(np.abs(active-baseline)) > 1.e-6)
        n += 1
    require(min(counts.values()) > 0, "Missing active correction in fallback probe")
    return dict(tested_per_model=n, active_before_bypass=counts, exact_base=True)


def reference_windows(frames):
    """Fresh timestamps only. Rebuild at most five samples without crossing episodes."""
    packets = np.stack([x for _, _, x in frames])
    now = np.asarray([t for _, t, _ in frames], dtype=np.int64)*2000
    start = 0
    for i, (case, _, _) in enumerate(frames):
        if i == 0 or case != frames[i-1][0]:
            start = i
        window = slice(max(start, i-SAMPLES+1), i+1)
        yield (packets[window, 934:997], packets[window, 930], now[window], now[window])


def measure(nets, frames, *, clock=perf_counter_ns):
    """Time the reference frontend in its own pass and both warm ORT calls in balanced order."""
    require(bool(frames), "No timing inputs")
    windows = list(reference_windows(frames))
    for i in range(WARMUP):
        filter_history(*windows[i % len(frames)])
    frontend = []
    for args, (_, _, packet) in zip(windows, frames, strict=True):
        start = clock()
        estimate = filter_history(*args)
        frontend.append(clock()-start)
        require(np.array_equal(estimate[-1], packet[997:]), "Reference window changed the boundary")
    rows = []
    for repeat in (-1, 0, 1):
        for i in range(WARMUP if repeat < 0 else len(frames)):
            case, tick, packet = frames[i % len(frames)]
            feed = {"obs": packet[None]}
            order = ARMS if (i+repeat) % 2 == 0 else ARMS[::-1]
            ns = {a: timed(nets[a], feed, clock) for a in order}
            if repeat >= 0:
                rows.append(dict(case=case, tick=tick, repeat=repeat, first=order[0],
                                 edges=bool(packet[997] != UNAVAILABLE), lead_ns=ns["lead"],
                                 horizon_ns=ns["horizon"], numpy_reference_ns=frontend[i] if repeat == 0 else None))
    return rows


def distribution(values, *, signed=False):
    x = np.asarray(values, dtype=np.int64)
    require(len(x) and (signed or np.all(x >= 0)), "Invalid wall times")
    stats = dict(n=len(x), mean_ms=float(x.mean()/1.e6), max_ms=float(x.max()/1.e6))
    for p in (50, 95, 99):
        stats[f"p{p}_ms"] = float(np.percentile(x, p, method="inverted_cdf")/1.e6)
    if not signed:
        over = int(np.count_nonzero(x > BUDGET_NS))
        stats.update(over_20ms=over, over_20ms_fraction=over/len(x))
    return stats


def replay(rows, recovery=RECOVERY):
    """Counterfactual trace selection only. Never inspect the other arm to rescue a late frame."""
    require(recovery > 0, "Invalid recovery count")
    previous = None
    remaining = switches = recovered = lead_calls = 0
    chosen = []
    for row in rows:
        key = row["seed"], row["repeat"], row["case"]
        if key != previous:
            remaining, previous = 0, key
        use_lead = remaining > 0
        lead_calls += int(use_lead)
        elapsed = row["lead_ns" if use_lead else "horizon_ns"]
        chosen.append(elapsed)
        if elapsed > BUDGET_NS:
            switches += int(not use_lead)
            remaining = recovery
        elif use_lead:
            remaining -= 1
            recovered += int(remaining == 0)
    return dict(lead_calls=lead_calls, horizon_overruns=switches, recovery_completed=recovered,
                **distribution(chosen))


def summarize(rows):
    return dict(lead=distribution([r["lead_ns"] for r in rows]),
                horizon=distribution([r["horizon_ns"] for r in rows]),
                paired_horizon_minus_lead=distribution([r["horizon_ns"]-r["lead_ns"] for r in rows], signed=True),
                numpy_reference=distribution([r["numpy_reference_ns"] for r in rows if r["repeat"] == 0]),
                offline_fallback=replay(rows))


def run(root, step, source, out, raw, contended):
    import onnxruntime as ort

    index = step/"data/index.json"
    check(index, INDEX)
    check(source/"summary.json", study.SOURCE_SUMMARY)
    rows, hashes, checks, stages = [], {}, {}, {}
    with affinity(contended) as cpu:
        inputs = {}
        for seed in ("s1", "s2"):
            nets, ids = models(root, source, seed)
            frames = recordings(index, seed)
            checks[seed] = bypass(nets, frames)
            hashes.update(ids)
            inputs[seed] = nets, frames
        for mode in (("host", "shared_cpu") if contended else ("host",)):
            measured = []
            with competitor(cpu) if mode == "shared_cpu" else nullcontext():
                for seed, (nets, frames) in inputs.items():
                    measured.extend(dict(mode=mode, seed=seed, **r) for r in measure(nets, frames))
            rows.extend(measured)
            stages[mode] = dict(pooled=summarize(measured),
                                by_seed={s: summarize([r for r in measured if r["seed"] == s]) for s in inputs})
    raw.parent.mkdir(parents=True, exist_ok=True)
    with raw.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    report = dict(
        schema=1, protocol=dict(
            source="Archived Step default_s1/s2 combined regression. Fresh scans from 20 ms, per-episode reset.",
            timing="Warm Python CPU ORT session.run only, batch one. AB/BA inverted on pass two. "
                   "Unpaced host replay excludes filters, transport, simulation and control. No device deadlines.",
            numpy_reference="Separate NumPy filter_history call on the latest one to five scans. "
                            "Once per frame. Not the deployed C++ front end. Do not add to model percentiles.",
            contention="Host mode has no injected work. Shared CPU adds one SHA-256 process on the same "
                       "logical CPU. Other host loads and VM scheduling are uncontrolled.",
            bypass="Every twelfth stored frame with valid edges in that subsample is retested with (-9,-9). "
                   "This verifies output fallback to Base without implying skipped computation.",
            fallback="Offline sensitivity only. A late output is discarded. Start each episode/pass on Horizon. "
                     "After an overrun use Lead starting next tick until 50 consecutive on-time calls. "
                     "Paired recorded times omit backlog, switching costs and closed-loop feedback.",
            recovery_calls=RECOVERY, warmup_per_model=WARMUP, passes=2, budget_ms=BUDGET_NS//1_000_000,
            percentiles="nearest rank", cpu_affinity=cpu, provider="CPUExecutionProvider", threads=1,
            platform=platform.platform(), cpu=platform.processor(), python=platform.python_version(),
            ort=ort.__version__, numpy=np.__version__),
        source_sha256=sha(Path(__file__)), index_sha256=INDEX, lead_summary_sha256=study.SOURCE_SUMMARY,
        model_sha256=hashes, raw_sha256=sha(raw), bypass=checks, modes=stages)
    out.parent.mkdir(parents=True, exist_ok=True)
    study.dump(out, report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--step", type=Path, default=Path("runs/g1_step"))
    parser.add_argument("--root", type=Path, default=Path("runs/g1_horizon"))
    parser.add_argument("--source", type=Path, default=study.SOURCE)
    parser.add_argument("--out", type=Path, default=Path("review/g1-horizon/timing.json"))
    parser.add_argument("--csv", type=Path)
    parser.add_argument("--contended", action="store_true", help="Also test a shared logical CPU under Linux/WSL.")
    args = parser.parse_args()
    report = run(args.root, args.step, args.source, args.out, args.csv or args.root/"timing.csv", args.contended)
    for mode, stage in report["modes"].items():
        print(mode, json.dumps(stage["pooled"]))
