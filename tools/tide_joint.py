"""Post hoc alternative to the linear joint extrapolator. No Tide labels in fitting."""

from pathlib import Path
import subprocess
import tempfile

import numpy as np

from tools import tide_fit as v, eval_tide as ev
from tools.servo_stress import require
from tools.step_data import sha, check
from tools.train_step import write_json

WEIGHTS = Path("tools/tide_pose/weights.hpp")
HEADER = WEIGHTS.with_name("predict.hpp")
OUT = ev.REVIEW / "joint.json"


def target(q, x, t):
    # qpos[t] is the pose at send. Targets include the measured observation age.
    j = t[:, None] + v.MS.astype(int) // 2
    y = q[np.minimum(j, len(q) - 1)] - x[t, None, :12]
    return np.where((j < len(q))[:, :, None], y, np.nan)


def gather():
    baseline, samples = v.load()
    src = ev.read(v.prior.CAPTURE / "index.json")
    lists = {key: [] for key in baseline["splits"]}
    for row, s in zip(src["episodes"], samples, strict=True):
        path = v.prior.HISTORY / row["pose"]
        check(path, row["pose_sha256"])
        q = np.fromfile(path, dtype="<f8").reshape(-1, 37)[:, 8:20]
        x = s["x"]
        t = s["near"]
        t = t[t + 12 < len(q)]
        if len(t):
            lists[s["split"]].append((v.features(x)[t], target(q, x, t)))
    return {
        k: tuple(np.concatenate(a) for a in zip(*rows, strict=True))
        for k, rows in lists.items()
    }


def train(x, y):
    import torch
    from torch import nn

    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(81217)
    # Match Vertical's normalization so the compiled model shares its inputs.
    mean = x.mean(0)
    scale = np.maximum(x.std(0), 0.001)
    a = torch.tensor(np.clip((x - mean) / scale, -5, 5), dtype=torch.float32)
    out = y * 100 / v.MS[None, :, None]
    mask = torch.tensor(np.isfinite(out).reshape(-1, 84), dtype=torch.float32)
    b = torch.tensor(np.nan_to_num(out).reshape(-1, 84), dtype=torch.float32)
    net = nn.Sequential(
        nn.Linear(124, 96), nn.SiLU(), nn.Linear(96, 64), nn.SiLU(), nn.Linear(64, 84)
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.0025)
    steps = 2600
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.0001)
    for _ in range(steps):
        ix = torch.randint(len(a), (384,))
        loss = (((net(a[ix]) - b[ix]) * mask[ix]) ** 2).sum() / mask[ix].sum()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
    m = dict(mean=mean, scale=scale)
    for i, layer in enumerate(net[::2]):
        m[f"w{i}"] = layer.weight.detach().numpy().astype(float)
        m[f"b{i}"] = layer.bias.detach().numpy().astype(float)
    return m


def predict(x, m):
    a = np.clip((x - m["mean"]) / m["scale"], -5, 5)
    for i in range(3):
        a = a @ m[f"w{i}"].T + m[f"b{i}"]
        if i < 2:
            a /= 1 + np.exp(-np.clip(a, -60, 60))
    return np.clip(a.reshape(-1, 7, 12) * v.MS[None, :, None] * 0.01, -0.60, 0.60)


def native(x, m):
    with tempfile.TemporaryDirectory(prefix="joint-labels-") as folder:
        dest = Path(folder) / "probe"
        code = r"""
#include "tools/tide_pose/predict.hpp"
#include <cstdio>
int main(){
    std::array<double,124> x{};
    while(std::fread(x.data(),sizeof(double),124,stdin)==124){
        for(double ms:tide::pose::knots){
            auto d=tide::pose::predict(x,ms*.001);
            if(std::fwrite(d.data(),sizeof(double),12,stdout)!=12)return 1;
        }
    }
}
"""
        subprocess.run(
            [
                "g++",
                "-I.",
                "-x",
                "c++",
                "-std=c++20",
                "-O3",
                "-ffp-contract=off",
                "-o",
                dest,
                "-",
            ],
            input=code.encode(),
            check=True,
        )
        features = np.clip((x - m["mean"]) / m["scale"], -5.0, 5.0)
        raw = subprocess.run(
            [dest],
            input=features.astype("<f8").tobytes(),
            capture_output=True,
            check=True,
        ).stdout
        return np.frombuffer(raw, dtype="<f8").reshape(len(x), 7, 12)


def run():
    data = gather()
    model = train(*data["train"])
    # Compare serialized mean and scale to the full Vertical training matrix.
    lines = (
        v.header(model)
        .split(b"inline constexpr double w0[]")[0]
        .split(b"inline constexpr double mean[]")[1]
    )
    require(lines in v.WEIGHTS.read_bytes(), "Different history scaling")
    raw = (
        v.header(model)
        .replace(b"tide::weights", b"tide::pose")
        .replace(b"tools.tide_fit", b"tools.tide_joint")
    )
    if WEIGHTS.exists():
        require(WEIGHTS.read_bytes() == raw, "Changed joint fit")
    else:
        WEIGHTS.write_bytes(raw)
    scores = {}
    for key, (x, y) in data.items():
        a = predict(x, model)
        scores[key] = {
            str(int(ms)): dict(
                n=int(np.isfinite(y[:, i, 0]).sum()),
                rmse_mrad=float(1000 * np.sqrt(np.nanmean((a[:, i] - y[:, i]) ** 2))),
            )
            for i, ms in enumerate(v.MS)
        }
    # Cross-check all seven outputs on a fixed grid of disjoint holdout rows.
    sample = data["holdout"][0][::13]
    err = float(np.max(np.abs(native(sample, model) - predict(sample, model))))
    require(err < 1e-12, "C++ mismatch")
    write_json(
        OUT,
        dict(
            scores=scores,
            max_cpp_error=err,
            native_examples=len(sample),
            weights_sha256=sha(WEIGHTS),
            header_sha256=sha(HEADER),
            source_sha256=sha(Path(__file__)),
            vertical_sha256=sha(v.WEIGHTS),
            scope="Post hoc. Causal 124 features, 7 x 12 joint displacement targets, unchanged historical split and near-edge masks. No exposure to Tide labels.",
        ),
    )
    print(scores["holdout"], err)


if __name__ == "__main__":
    run()
