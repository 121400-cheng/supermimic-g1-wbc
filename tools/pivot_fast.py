"""Port the frozen Rebound 500 Hz observer into Pivot and verify complete Relay traces."""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RT = ROOT / "tools/pivot_rt"
OLD = ROOT / "review/g1-rebound"
REPORT = ROOT / "review/g1-pivot/fast.json"
WEIGHTS = "60554812b807c1c13e89a8a6bd998f789c5c5276e5d15431a32d68b7806ecba9"
REFERENCE = "847d43fdde898699bb94bb816f019a27d49201215427492a91530bb364cf41b0"
ORIGINAL = "2b3cc4b2d26271b11ed98f1364cad590b8ffc8eb90340a5111ac253fc88ed283"


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def load():
    path = OLD / "fast_weights.npz"
    if sha(path) != WEIGHTS or sha(OLD / "fast.json") != REFERENCE:
        raise ValueError("Expected the original Rebound 500 Hz experiment")
    with np.load(path, allow_pickle=False) as data:
        return dict(data)


def header(weights):
    lines = [
        "#pragma once",
        "// Generated from review/g1-rebound/fast_weights.npz by tools.pivot_fast.",
        "namespace pivot::fast_weights {",
        "inline constexpr int members = 2;",
    ]

    def array(name, x):
        if x.dtype != np.float32 or not np.isfinite(x).all():
            raise ValueError("Invalid weights")
        values = [f"{v:.9e}f" for v in x.ravel()]
        lines.append(f"inline constexpr float {name}[] = {{")
        lines.extend(
            "    " + ", ".join(values[j : j + 6]) + ","
            for j in range(0, len(values), 6)
        )
        lines.append("};")

    array("mean", weights["mean"])
    array("sigma", weights["std"])
    for n, idx in enumerate((0, 2, 4)):
        for name in ("weight", "bias"):
            array(
                name + str(n), np.stack([weights[f"m{i}_{idx}.{name}"] for i in (0, 1)])
            )
    lines.append("} // namespace pivot::fast_weights")
    return ("\n".join(lines) + "\n").encode("ascii")


def export(weights):
    path = RT / "fast_weights.hpp"
    candidate = header(weights)
    if path.exists():
        if path.read_bytes() != candidate:
            raise ValueError("Frozen Pivot header differs from original weights")
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(candidate)
    return sha(path)


PROBE = r"""
#include "fast.hpp"
#include <iostream>

int main() {
    std::ios::sync_with_stdio(false);
    std::cin.tie(nullptr);
    pivot::Fast observer;
    // reset, q[12], dq[12], omega[3], gravity[3], sent_q_des[12]
    std::array<float, 43> packet{};
    std::array<float, 29> previous{};
    while (std::cin.read(reinterpret_cast<char*>(packet.data()), packet.size()*sizeof(float))) {
        if (packet[0] == 1.f) {
            observer.reset();
            previous.fill(0.f);
        }
        supermimic::G1LowState s{};
        std::copy_n(packet.data()+1, 12, s.q.begin());
        std::copy_n(packet.data()+13, 12, s.dq.begin());
        std::copy_n(packet.data()+25, 3, s.imu_ang_vel.begin());
        std::copy_n(packet.data()+28, 3, s.projected_gravity.begin());
        const auto score = observer.step(s, previous);
        std::copy_n(packet.data()+31, 12, previous.begin());
        std::cout.write(reinterpret_cast<const char*>(score.data()), score.size()*sizeof(float));
    }
    return !std::cin.eof() || std::cin.gcount() != 0 || !std::cout;
}
"""


def pack(samples):
    if not len(samples):
        raise ValueError("Empty episode")
    packets = np.zeros((len(samples), 43), dtype="<f4")
    packets[0, 0] = 1
    packets[:, 1:] = np.column_stack(
        (
            samples["q"][:, :12],
            samples["dq"][:, :12],
            samples["imu_ang_vel"],
            samples["projected_gravity"],
            samples["q_des"][:, :12],
        )
    )
    return packets


def cpp_predict(episodes, wsl=False):
    chunks = [pack(samples) for samples in episodes]
    payload = np.concatenate(chunks)
    prefix = ["wsl.exe", "-d", "Ubuntu", "--exec"] if wsl else []
    with tempfile.TemporaryDirectory(dir=RT) as tmp:
        directory = Path(tmp).name
        (Path(tmp) / "probe.cpp").write_bytes(PROBE.encode("ascii"))
        subprocess.run(
            prefix
            + [
                "g++",
                "-std=c++20",
                "-ffp-contract=off",
                "-O3",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-I.",
                "-I../../cpp_deploy/include",
                f"{directory}/probe.cpp",
                "-o",
                f"{directory}/probe",
            ],
            cwd=RT,
            check=True,
            timeout=90,
        )
        raw = subprocess.run(
            prefix + [f"./{directory}/probe"],
            input=payload.tobytes(),
            stdout=subprocess.PIPE,
            cwd=RT,
            check=True,
            timeout=90,
        ).stdout
    scores = np.frombuffer(raw, dtype="<f4").reshape(len(payload), 2)
    if not np.isfinite(scores).all() or (scores < 0).any() or (scores > 1).any():
        raise ValueError("Invalid native wall scores")
    if scores[payload[:, 0] == 1].any():
        raise ValueError("First tick must be neutral")
    return np.split(scores, np.cumsum([len(s) for s in chunks])[:-1])


def reference(weights, features):
    import torch
    from torch import nn

    scores = []
    with torch.inference_mode(), torch.random.fork_rng(devices=[]):
        x = torch.from_numpy(
            ((features - weights["mean"]) / weights["std"]).clip(-6, 6)
        )
        for i in (0, 1):
            net = nn.Sequential(
                nn.Linear(60, 48),
                nn.SiLU(),
                nn.Linear(48, 24),
                nn.SiLU(),
                nn.Linear(24, 1),
            )
            net.load_state_dict(
                {k: torch.from_numpy(weights[f"m{i}_{k}"]) for k in net.state_dict()}
            )
            scores.append(net.eval()(x).sigmoid().squeeze(-1))
        return torch.stack(scores).mean(0).numpy()


def candidate(scores):
    """Instantaneous part of the Pivot gate, before terrain, cooldown and authorization."""
    if scores.ndim != 2 or scores.shape[1] != 2 or not np.isfinite(scores).all():
        raise ValueError("Expected finite two-foot scores")
    return (scores >= np.float32(0.8)) & (scores - scores[:, ::-1] > np.float32(0.2))


def run(out, wsl):
    import torch
    from cpp_deploy.run_sil import TRACE
    from tools import rebound_fast as previous

    torch.set_num_threads(1)
    if sha(Path(previous.__file__)) != ORIGINAL:
        raise ValueError("Reference implementation changed")
    weights = load()
    header_hash = export(weights)
    frozen = json.loads((OLD / "fast.json").read_bytes())
    blocks = previous.load()
    episodes = []
    for b in blocks:
        path = previous.ROOT / b["row"]["trace"]
        previous.check(path, b["row"]["trace_sha256"])
        samples = np.fromfile(path, dtype=TRACE)
        np.testing.assert_array_equal(samples["now_us"], 2000 * np.arange(len(samples)))
        episodes.append(samples)
    # In a single native process, replay all 48 episodes and repeat the first after 47 unrelated histories.
    native = cpp_predict(episodes + [episodes[0]], wsl)
    np.testing.assert_array_equal(native[0], native.pop())
    rows = []
    totals = {g: {} for g in ("fit", "gap", "stairs")}
    gated = {g: {} for g in totals}
    for block, z, baseline in zip(blocks, native, frozen["episodes"], strict=True):
        row = block["row"]
        y = reference(weights, block["x"])
        diff = abs(y - z[1:])
        np.testing.assert_allclose(y, z[1:], atol=2e-5, rtol=0)
        alarm = z[1:] >= previous.TRIGGER
        np.testing.assert_array_equal(y >= previous.TRIGGER, alarm)
        np.testing.assert_array_equal(y >= np.float32(0.8), z[1:] >= np.float32(0.8))
        np.testing.assert_array_equal(
            y.max(1) < np.float32(0.4), z[1:].max(1) < np.float32(0.4)
        )
        selected = candidate(z[1:])
        np.testing.assert_array_equal(candidate(y), selected)
        group = (
            "fit"
            if row["course"] in previous.TRAIN
            else "gap"
            if row["scene"] == "gap"
            else "stairs"
        )
        scores = {
            key: previous.counts(block["wall"], alarm, step)
            for key, step in (("hz50", 10), ("hz500", 1))
        }
        if baseline != dict(
            case=row["case"], actor=row["actor"], group=group, **scores
        ):
            raise ValueError("Unexpected native event metrics")
        screened = {
            key: previous.counts(block["wall"], selected, step)
            for key, step in (("hz50", 10), ("hz500", 1))
        }
        rows.append(
            dict(
                **baseline,
                candidate=screened,
                ticks=len(z),
                max_error=float(diff.max()),
            )
        )
    for group in totals:
        for key in ("hz50", "hz500"):
            totals[group][key] = previous.pool(
                [r[key] for r in rows if r["group"] == group]
            )
            gated[group][key] = previous.pool(
                [r["candidate"][key] for r in rows if r["group"] == group]
            )
    if totals != frozen["totals"]:
        raise ValueError("Aggregate counts do not match the frozen experiment")
    report = dict(
        scope="Historical Relay SIL. Offline native binary wall inference with previous sent command, "
        "2 ms sensor samples, first output suppressed. Includes both training and held-out courses, "
        "never used as a closed-loop success estimate.",
        source_sha256=sha(Path(__file__)),
        observer_sha256=sha(RT / "fast.hpp"),
        header_sha256=header_hash,
        original_code_sha256=ORIGINAL,
        weights_sha256=WEIGHTS,
        original_report_sha256=REFERENCE,
        summary_sha256=previous.SOURCE,
        threshold=previous.TRIGGER,
        max_error=max(r["max_error"] for r in rows),
        scored_ticks=sum(r["ticks"] - 1 for r in rows),
        reset_exact=True,
        trigger_exact=True,
        totals=totals,
        candidate=dict(
            scope="A score >= 0.80 and a lead > 0.20 over the opposite foot. "
            "No authorization, geometry, hysteresis or cooldown in this offline comparison.",
            threshold=0.80,
            margin_exclusive=0.20,
            threshold_exact=True,
            candidate_exact=True,
            release_below_0_40_exact=True,
            totals=gated,
        ),
        episodes=rows,
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes((json.dumps(report, indent=2, allow_nan=False) + "\n").encode())
    print(report["scored_ticks"], report["max_error"], gated)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=REPORT)
    p.add_argument(
        "--wsl",
        action="store_true",
        help="Build and run the native probe inside Ubuntu from Windows",
    )
    p.add_argument(
        "--export-only",
        action="store_true",
        help="Verify the frozen header without the Relay logs",
    )
    args = p.parse_args()
    if args.export_only:
        print(export(load()))
    else:
        run(args.out, args.wsl)
