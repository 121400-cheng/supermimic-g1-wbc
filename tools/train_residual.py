"""Train bounded, mirrored 40 ms forecast residuals on the frozen 208-episode Step corpus."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
import torch

import residual_dynamics as dynamics
from tools import lead_servo
from tools.step_data import check, sha
from tools.train_step import BATCH, SCENES, SEEDS, write_json

SERVO = "20c7837bf5bfc8c8c1a561d82c1d63d586d9dc6bb6dccecda327bb047d7d62af"
METADATA = "0a54dd6b8ff6d3bdb2c5fa7ffad21873ee34f92c4972096df62f8f2a86f211ef"
EPOCHS = 48
PROFILES = ("clean", "combined")


def calibration(path, metadata):
    check(path, SERVO)
    check(metadata, METADATA)
    doc = json.loads(path.read_bytes())
    profile = doc["profiles"]["combined"]
    beta = np.array([profile["beta_20ms"], profile["beta_40ms"]], dtype=np.float64).T
    fields = dict(line.split("=", 1) for line in metadata.read_text().splitlines())
    scale, kp, kd = [np.array(fields[key].split(","), dtype=np.float64)
                     for key in ("action_scale", "joint_stiffness", "joint_damping")]
    if (doc["source"]["index_sha256"] != lead_servo.INDEX or doc["features"] != lead_servo.FEATURES
            or doc["tau_s"] != dynamics.TAU_S or not np.array_equal(scale[:12], dynamics.SCALE)
            or not np.allclose(kd[:12]/kp[:12], dynamics.TAU_S, atol=1.e-10, rtol=0)
            or beta.shape != (7, 2) or not np.isfinite(beta).all()):
        raise ValueError("Inconsistent Lead calibration or pitch control metadata")
    return doc["control"], beta, scale.astype(np.float32)


def episode(model, obs, action, tick, valid, control, beta, scale):
    # Use the exact same label coordinates, history alignment and validity rule as Lead.
    rows = lead_servo.samples(obs, action, tick, valid, control)[:, :, 0]
    residual = rows[:, :, 7:9] - rows[:, :, :7] @ beta
    mask = valid[:-2]
    x = model.features(torch.from_numpy(obs[:-2][mask]), torch.from_numpy(action[:-2][mask]*scale))
    return x.flatten(0, 1), torch.from_numpy(residual.astype(np.float32)).flatten(0, 1)


def load_data(data, servo, metadata):
    control, beta, scale = calibration(servo, metadata)
    index = data/"index.json"
    check(index, lead_servo.INDEX)
    doc = json.loads(index.read_bytes())
    if not (doc["complete"] and doc["policy_hz"] == 50 and len(doc["episodes"]) == 208):
        raise ValueError("Incomplete Step corpus")
    model = dynamics.ResidualDynamics()
    groups = {"regression": [], "holdout": []}
    counts = {split: Counter() for split in groups}
    courses = {}
    for i, row in enumerate(doc["episodes"]):
        split = row["split"]
        if courses.setdefault(row["course"], split) != split:
            raise ValueError("Course leakage")
        path = data/row["file"]
        check(path, row["sha256"])
        with np.load(path, allow_pickle=False) as d:
            valid = d["valid"]
            x, y = episode(model, d["obs"], d["raw_action"], d["tick"], valid, control, beta, scale)
            # Post-step force is evaluation metadata only, never a feature or a selection criterion.
            loaded = torch.from_numpy((d["load"][:-2][valid[:-2]] >= 20).ravel())
        if len(x) != len(loaded) or not torch.isfinite(x).all() or not torch.isfinite(y).all():
            raise ValueError(f"Invalid samples for {path}")
        labels = [torch.full((len(x),), key) for key in (SCENES.index(row["scene"]),
                                                        PROFILES.index(row["profile"]), i)]
        groups[split].append((x, y, loaded, *labels))
        counts[split].update(episodes=1, frames=row["frames"], leg_samples=len(x))
    samples = {split: tuple(map(torch.cat, zip(*trials, strict=True))) for split, trials in groups.items()}
    for split in groups:
        counts[split]["courses"] = sum(s == split for s in courses.values())
    return samples, dict(index_sha256=lead_servo.INDEX, servo_sha256=SERVO, metadata_sha256=METADATA,
                         counts=counts, beta_40ms=beta[:, 1].tolist(), tau_s=dynamics.TAU_S,
                         beta_20ms=beta[:, 0].tolist(), arx_profile="combined")


def errors(rad):
    absolute = np.abs(rad.astype(np.float64))*1000
    return dict(rmse_mrad=float(np.sqrt(np.mean(absolute**2))), mae_mrad=float(absolute.mean()),
                p95_mrad=float(np.percentile(absolute, 95)), p99_mrad=float(np.percentile(absolute, 99)),
                max_mrad=float(absolute.max()))


def compare(before, correction, ids):
    if not len(ids) or before.shape != correction.shape or before.shape != (len(ids),):
        raise ValueError("Expected paired nonempty leg samples")
    after = before-correction
    unique, index = np.unique(ids, return_inverse=True)
    count = np.bincount(index)
    old = np.sqrt(np.bincount(index, weights=before**2)/count)
    new = np.sqrt(np.bincount(index, weights=after**2)/count)
    return dict(n=len(ids), arx=errors(before), hybrid=errors(after),
                near_limit=int((abs(correction) >= .99*dynamics.MAX_RAD).sum()),
                episodes=len(unique), episodes_lower_rmse=int((new < old).sum()),
                mean_episode_gain_mrad=float(np.mean(old-new)*1000))


@torch.no_grad()
def measure(model, group):
    x, y, loaded, scene, profile, episode_id = group
    pred = torch.cat([model.corrections(batch) for batch in x.split(2048)])
    if not torch.isfinite(pred).all() or pred.abs().max() > dynamics.MAX_RAD:
        raise ValueError("Invalid learned residual")
    before, delta, ids = y[:, 1].numpy(), pred[:, 1].numpy(), episode_id.numpy()

    def part(mask):
        return compare(before[mask], delta[mask], ids[mask])

    return dict(all=compare(before, delta, ids),
                by_profile={k: part(profile == i) for i, k in enumerate(PROFILES)},
                by_scene={k: part(scene == i) for i, k in enumerate(SCENES)},
                by_load={"loaded": part(loaded), "unloaded": part(~loaded)},
                gap_by_profile={k: part((scene == SCENES.index("gap")) & (profile == i))
                                for i, k in enumerate(PROFILES)},
                auxiliary_20ms=dict(arx=errors(y[:, 0].numpy()), hybrid=errors((y-pred)[:, 0].numpy())))


def fit(group, seed, epochs=EPOCHS):
    torch.manual_seed(seed)
    rng = torch.Generator().manual_seed(seed+1)
    x, y = group[:2]
    model = dynamics.ResidualDynamics()
    model.center.copy_(x.mean(0))
    model.spread.copy_(x.std(0, correction=0).clamp_min(.008))
    optimizer = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=.001)
    history = []
    for epoch in range(1, epochs+1):
        rate = .002 if epoch <= 26 else .0007 if epoch <= 39 else .0002
        optimizer.param_groups[0]["lr"] = rate
        total = 0.
        for batch in torch.randperm(len(x), generator=rng).split(BATCH):
            optimizer.zero_grad(set_to_none=True)
            error = model.corrections(x[batch])-y[batch]
            # Direct 40 ms residual plus a smaller short-horizon loss for the shared representation.
            loss = (error[:, 1]/.030).square().mean() + .2*(error[:, 0]/.012).square().mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2., error_if_nonfinite=True)
            optimizer.step()
            total += float(loss.detach())*len(batch)
        history.append(dict(epoch=epoch, loss=total/len(x), lr=rate))
        if epoch % 12 == 0:
            print(seed, history[-1], flush=True)
    return model.eval(), history


def run(root, data, servo, metadata, out):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    samples, source = load_data(data, servo, metadata)
    print(source, flush=True)
    models = {}
    for name, seed in SEEDS.items():
        path = root/"train"/name/"residual.pt"
        path.parent.mkdir(exist_ok=True, parents=True)
        model, history = fit(samples["regression"], seed)
        recipe = dict(version=1, seed=seed, epochs=EPOCHS, batch=BATCH, index_sha256=lead_servo.INDEX,
                      servo_sha256=SERVO, network_sha256=sha(Path(dynamics.__file__)),
                      trainer_sha256=sha(Path(__file__)), horizon_ms=40, limit_rad=dynamics.MAX_RAD)
        tmp = path.with_suffix(".tmp")
        torch.save(dict(model=model.state_dict(), recipe=recipe, epoch=EPOCHS, history=history), tmp)
        tmp.replace(path)
        restored = dynamics.ResidualDynamics()
        restored.load_state_dict(torch.load(path, map_location="cpu", weights_only=True)["model"])
        restored.eval()
        result = models[name] = dict(sha256=sha(path), recipe=recipe, epoch=EPOCHS, last=history[-1],
                                   training=measure(restored, samples["regression"]),
                                   validation=measure(restored, samples["holdout"]))
        print(name, result["validation"]["all"], flush=True)
    report = dict(schema=1, data=source, models=models, torch=str(torch.__version__),
                  scope="Old closed-loop Step SIL observations only. Both conditions use the frozen "
                        "combined Lead ARX. Training targets are observed future pitch minus its forecast. "
                        "The current command is the archived scaled action. No future command is a feature.",
                  validation="Fixed epochs and training-only normalization. Original holdout courses. "
                             "Errors pool individual leg samples. Percentiles are absolute errors. "
                             "Near-limit counts use 99% of 60 mrad. Load labels are diagnostic only. "
                             "This checks forecast accuracy, not new-policy performance or hardware dynamics.")
    write_json(out, report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("runs/g1_horizon"))
    parser.add_argument("--data", type=Path, default=Path("runs/g1_step/data"))
    parser.add_argument("--servo", type=Path, default=Path("review/g1-lead/servo.json"))
    parser.add_argument("--metadata", type=Path, default=Path("runs/g1_stride/eval/default_s1/meta.txt"))
    parser.add_argument("--out", type=Path, default=Path("review/g1-horizon/residual.json"))
    args = parser.parse_args()
    run(args.root, args.data, args.servo, args.metadata, args.out)
