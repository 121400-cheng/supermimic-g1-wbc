"""Frozen Relay sensor packets to a causal G1 foot contact observer for Rebound SIL."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np
import torch
from torch import nn

from tools.step_data import sha, check

SOURCE = "938bcb872a66b736d13a3cdd5d5d5561e140c59effaa8c72d55c2b2a9fe7ff79"
TRAIN = ("gap207_offset-67", "gap228_offset135", "gap246_offset-131",
         "gap259_offset-155", "gap275_offset29", "flat_relay")
HOLD = ("gap264_offset58", "gap273_offset-19", "h6_x106_w32")
NAMES = ("air", "support", "wall", "pit", "release")
SCALE = np.array([.5475464463, .3506614566, .5475464463, .3506614566, .4385773242, .4385773242], np.float32)
TRIGGER = .65
SEEDS = (951, 1402, 2760)
RT = Path("tools/rebound_rt")
REVIEW = Path("review/g1-rebound")


def features(x):
    """Bilateral weight sharing. Mirror gravity, IMU, lateral leg coordinates and velocity."""
    if x.ndim != 2 or x.shape[1] != 999 or not np.isfinite(x).all():
        raise ValueError("Bad controller packet")
    signs = np.array([[1]*6, [1, -1, -1, 1, 1, -1]], np.float32)

    def legs(k):
        return x[:, k:k+12].reshape(-1, 2, 6)*signs

    terms = []
    for offset in (0, 29):
        q, dq = legs(321-offset), legs(611-offset)
        terms.extend((q, dq, legs(901-offset)*SCALE-q, dq-legs(582-offset)))
    terms.append(np.column_stack((x[:, 27:29], x[:, 57:60]))[:, None, :] *
                 np.array([[1]*5, [1, -1, -1, 1, -1]], np.float32))
    ok = x[:, 997] < x[:, 998]
    edge = np.column_stack((ok, np.where(ok[:, None], x[:, -2:], 0)))
    terms.append(np.repeat(edge[:, None, :], 2, axis=1))
    return np.concatenate(terms, axis=2)


def labels(bits):
    """Post-step flags indexed by [tick, foot, (support, wall, pit)]. Tick zero is unlabeled."""
    if bits.ndim != 3 or bits.shape[1:] != (2, 3) or not np.isin(bits, (0, 1)).all():
        raise ValueError("Invalid solver contacts")
    i = np.arange(10, len(bits), 10)-1
    support, wall, pit = np.moveaxis(bits.astype(bool), -1, 0)
    elapsed = np.arange(len(bits))[:, None]
    last = np.maximum.accumulate(np.where(wall, elapsed, -1000), axis=0)
    recent = elapsed-last <= 20
    return np.select((pit, wall, recent, support), (3, 2, 4, 1), default=0)[i]


def load():
    from tools.check_relay import packets
    root = Path("runs/g1_relay")
    folder = root/"eval"
    check(folder/"summary.json", SOURCE)
    doc = json.loads((folder/"summary.json").read_bytes())
    blocks = []
    for row in doc["episodes"]:
        if not row["actor"].startswith("relay_"):
            continue
        if row["course"] not in TRAIN+HOLD:
            raise ValueError("Unknown course")
        path = folder/row["csv"]
        check(path, row["csv_sha256"])
        with path.open(encoding="ascii") as f:
            fields = f.readline().strip().split(",")
            keys = ["t"]+[s+"_"+k for s in ("left", "right") for k in ("support", "wall", "pit")]
            a = np.loadtxt(f, delimiter=",", usecols=[fields.index(k) for k in keys])
        if len(a) != row["ticks"] or not np.allclose(a[:, 0], (1+np.arange(len(a)))/500., rtol=0, atol=1e-8):
            raise ValueError("Bad CSV clock")
        bits = a[:, 1:].reshape(-1, 2, 3)
        x, _, _, _, scale = packets(root, row)
        y = labels(bits)
        if not np.array_equal(scale[:12], np.tile(SCALE, 2)) or len(y) != len(x)-1:
            raise ValueError("Wrong pitch scale or time alignment")
        blocks.append(dict(actor=row["actor"], case=row["case"], course=row["course"],
                           profile="noise" if row.get("stress") else row["profile"],
                           fit=row["course"] in TRAIN, scene=row["scene"], x=x[1:], y=y, bits=bits))
    if len(blocks) != 48 or sum(len(b["y"]) for b in blocks) != 12772 or any(b["bits"][:, :, 2].any() for b in blocks):
        raise ValueError("Expected frozen 48-episode Relay sample with no pit events")
    return blocks


def train(blocks):
    train = [b for b in blocks if b["fit"]]
    x = features(np.concatenate([b["x"] for b in train])).reshape(-1, 56)
    y = np.concatenate([b["y"] for b in train]).ravel()
    if set(y) != {0, 1, 2, 4} or any(b["course"] in HOLD for b in train):
        raise ValueError("Wrong training split or absent class")
    mean = x.mean(0, dtype=float).astype(np.float32)
    inv = 1/x.std(0, dtype=float).clip(.03).astype(np.float32)
    features_t = torch.from_numpy(((x-mean)*inv).clip(-5., 5.))
    target = torch.from_numpy(np.minimum(y, 3)).long()
    nets = []
    for seed in SEEDS:
        torch.manual_seed(seed)
        model = nn.Sequential(nn.Linear(56, 32), nn.ReLU(), nn.Linear(32, 16), nn.ReLU(), nn.Linear(16, 4))
        optimizer = torch.optim.AdamW(model.parameters(), lr=.004)
        for epoch in range(40):
            if epoch == 32:
                optimizer.param_groups[0]["lr"] = .001
            for idx in torch.randperm(len(target)).split(512):
                logits = model(features_t[idx])
                loss = nn.functional.cross_entropy(logits, target[idx], weight=torch.tensor([1., 1., 2., 2.]))
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
        nets.append(model.eval().requires_grad_(False))
    return mean, inv, nets


@torch.inference_mode()
def predict(params, x):
    mean, inv, nets = params
    z = torch.from_numpy(((features(x)-mean)*inv).clip(-5., 5.))
    probs = torch.stack([model(z).softmax(dim=-1) for model in nets]).mean(0).numpy()
    return np.insert(probs, 3, 0., axis=-1)


def export(params, path):
    mean, inv, nets = params
    lines = ["#pragma once", "// Generated by tools.fit_rebound from the frozen Relay training split.",
             "namespace rebound::weights {", f"inline constexpr int members = {len(nets)};"]

    def array(key, data):
        values = [f"{float(v):.9e}f" for v in data.ravel()]
        lines.append(f"inline constexpr float {key}[] = {{")
        lines.extend("    "+", ".join(values[j:j+6])+"," for j in range(0, len(values), 6))
        lines.append("};")

    array("mean", mean)
    array("inv", inv)
    array("scale", SCALE)
    for layer, idx in enumerate((0, 2, 4)):
        for key in ("weight", "bias"):
            array(key+str(layer), np.stack([getattr(m[idx], key).numpy() for m in nets]))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(("\n".join(lines)+"\n} // namespace rebound::weights\n").encode("ascii"))


def read_export(path):
    """Load the published float32 coefficients without executing a compiler."""
    import re
    s = path.read_text(encoding="ascii")
    arrays = {k: np.fromstring(v.strip().rstrip(","), sep=",", dtype=np.float32)
              for k, v in re.findall(r"float (\w+)\[\] = \{([^}]+)\}", s.replace("f,", ","))}
    if not np.array_equal(arrays["scale"], SCALE):
        raise ValueError("Wrong scale")
    nets = []
    for member in range(len(SEEDS)):
        model = nn.Sequential(nn.Linear(56, 32), nn.ReLU(), nn.Linear(32, 16), nn.ReLU(), nn.Linear(16, 4))
        model.eval().requires_grad_(False)
        for layer, idx in enumerate((0, 2, 4)):
            for key in ("weight", "bias"):
                target = getattr(model[idx], key)
                values = arrays[key+str(layer)].reshape(len(SEEDS), *target.shape)
                target.copy_(torch.from_numpy(values[member]))
        nets.append(model)
    return arrays["mean"], arrays["inv"], nets


def cpp_predict(x, directory, wsl=False):
    source = r"""
#include "contact.hpp"
#include <iostream>
int main() {
    std::array<float, 999> x{};
    while (std::cin.read(reinterpret_cast<char*>(x.data()), 999*sizeof(float))) {
        for (const auto& c : rebound::classify(x)) {
            float values[]{c.air, c.support, c.wall, c.pit, c.release};
            std::cout.write(reinterpret_cast<const char*>(values), sizeof values);
        }
    }
    return !std::cin.eof() || std::cin.gcount() != 0 || !std::cout;
}
"""
    if x.dtype != np.float32 or x.ndim != 2 or x.shape[1] != 999:
        raise ValueError("Need float32 999-input packets")
    prefix = ["wsl.exe", "-d", "Ubuntu", "-u", "zhu", "--exec"] if wsl else []
    with tempfile.TemporaryDirectory(dir=directory) as temp:
        work = Path(temp)
        (work/"probe.cpp").write_bytes(source.encode("ascii"))
        subprocess.run([*prefix, "g++", "-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror",
                        "-I..", "probe.cpp", "-o", "probe"], cwd=work, check=True, timeout=90)
        data = subprocess.run([*prefix, "./probe"], cwd=work, input=x.tobytes(), stdout=subprocess.PIPE,
                              check=True, timeout=90).stdout
    return np.frombuffer(data, dtype=np.float32).reshape(len(x), 2, 5)


def events(wall, trigger):
    """Use the entire 500 Hz wall trace, including impacts between 50 Hz observations."""
    detections = []
    for side in (0, 1):
        steps = np.flatnonzero(wall[:, side])+1
        if not len(steps):
            continue
        for cluster in np.split(steps, np.flatnonzero(np.diff(steps) > 20)+1):
            slots = cluster[(cluster % 10 == 0) & (cluster <= len(trigger)*10)]
            hits = slots[trigger[slots//10-1, side]]
            detections.append(dict(side=("left", "right")[side], start_ms=int(2*cluster[0]),
                                   duration_ms=len(cluster)*2, observed_slots=len(slots),
                                   detection_ms=int(2*(hits[0]-cluster[0])) if len(hits) else None))
    return detections


def fraction(n, d):
    return float(n/d) if d else None


def summarize(blocks):
    y = np.concatenate([b["y"] for b in blocks]).ravel()
    p = np.concatenate([b["p"] for b in blocks]).reshape(-1, 5)
    matrix = np.bincount(5*y+p.argmax(1), minlength=25).reshape(5, 5)
    active = p[:, 2] >= TRIGGER
    counts = np.bincount(y[active], minlength=5).tolist()
    hits = counts[2]
    false = int(active.sum())-hits
    groups = [event for b in blocks for event in b["events"]]
    latencies = [r["detection_ms"] for r in groups if r["detection_ms"] is not None]
    metrics = {}
    for i, name in enumerate(NAMES):
        metrics[name] = dict(labels=int(matrix[i].sum()), precision=fraction(matrix[i,i], matrix[:,i].sum()),
                             recall=fraction(matrix[i,i], matrix[i].sum()))
    return dict(episodes=len(blocks), foot_slots=len(y), confusion=matrix.tolist(), scores=metrics,
                trigger=dict(by_label=counts, true=hits, false=false, precision=fraction(hits, active.sum()),
                             recall=fraction(hits, (y == 2).sum()), fpr=fraction(false, (y != 2).sum()),
                             episodes_with_false=sum(int(np.any((b["p"][:, :, 2] >= TRIGGER) & (b["y"] != 2)))
                                                     for b in blocks)),
                events=dict(total=len(groups), with_decision=sum(g["observed_slots"] > 0 for g in groups),
                            hit=len(latencies), median_delay_ms=float(np.median(latencies)) if latencies else None,
                            p95_delay_ms=int(np.quantile(latencies, .95, method="higher")) if latencies else None))


def run(refit=False, wsl=False):
    torch.set_num_threads(1)
    data = load()
    path = RT/"contact_weights.hpp"
    if refit:
        with tempfile.TemporaryDirectory() as temp:
            candidate = Path(temp)/path.name
            export(train(data), candidate)
            if path.exists():
                check(candidate, sha(path))
            else:
                path.write_bytes(candidate.read_bytes())
    params = read_export(path)
    x = np.concatenate([b["x"] for b in data])
    probs = predict(params, x)
    native = cpp_predict(x, RT, wsl)
    np.testing.assert_allclose(native, probs, rtol=0, atol=2e-5)
    np.testing.assert_array_equal(native[:, :, 2] >= TRIGGER, probs[:, :, 2] >= TRIGGER)
    np.testing.assert_array_equal(native.argmax(-1), probs.argmax(-1))
    i = 0
    for b in data:
        b["p"] = native[i:i+len(b["x"])]
        i += len(b["x"])
        b["events"] = events(b["bits"][:, :, 1], b["p"][:, :, 2] >= TRIGGER)
    fit, held = ([b for b in data if b["fit"] == flag] for flag in (True, False))
    report = dict(source=SOURCE, code_sha256=sha(Path(__file__)), observer_sha256=sha(RT/"contact.hpp"),
                  weights_sha256=sha(path), classes=NAMES, training_courses=TRAIN, holdout_courses=HOLD,
                  seeds=SEEDS, wall_threshold=TRIGGER, pit_supported=False, pit_contacts=0,
                  scope="Frozen Relay SIL. No hardware or new Rebound trials. Joint-history, IMU and estimated "
                        "edges only. Shared mirrored 56-32-16-4 MLPs. Three seeds. Class weights 1,1,2,2. "
                        "Scores are ensemble votes, not calibrated physical probabilities. Pit output always zero.",
                  labels="At each 20 ms decision except the initial frame, align to the immediately preceding "
                         "post-step CSV row. Use the packet as delivered including delays. Priority pit, wall, "
                         "released from wall in past 40 ms (even under vertical load), support (>=1 N), air.",
                  scoring="Confusion rows are labels and columns argmax, in classes order. Trigger metrics use "
                          "wall score >= threshold, a separate test. Events join contacts on one foot if their "
                          "2 ms samples are at most 40 ms apart. Hit requires a threshold crossing on a decision "
                          "with actual contact. Delays start at first 500 Hz contact. Misses include events "
                          "between decisions and are excluded from delay quantiles. No actuation delay included.",
                  cpp=dict(frames=len(x), max_error=float(abs(native-probs).max()), trigger_exact=True, argmax_exact=True),
                  train=summarize(fit), holdout=summarize(held),
                  holdout_gap=summarize([b for b in held if b["scene"] == "gap"]),
                  courses={k: summarize([b for b in data if b["course"] == k]) for k in TRAIN+HOLD},
                  episodes=[dict(actor=b["actor"], case=b["case"], fit=b["fit"], events=b["events"],
                                 trigger=summarize([b])["trigger"]) for b in data])
    REVIEW.mkdir(parents=True, exist_ok=True)
    (REVIEW/"contact.json").write_bytes((json.dumps(report, indent=2, allow_nan=False)+"\n").encode())
    for k in ("cpp", "holdout", "holdout_gap"):
        print(k, report[k])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refit", action="store_true", help="Train and verify frozen weights before scoring")
    parser.add_argument("--wsl", action="store_true", help="Use Ubuntu g++ via WSL from Windows")
    opts = parser.parse_args()
    run(opts.refit, opts.wsl)
