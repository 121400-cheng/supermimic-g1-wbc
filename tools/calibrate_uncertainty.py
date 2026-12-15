"""Fit, calibrate and test first-load X intervals on disjoint routes of the old Step holdout."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from fusion_policy import filter_history
from touchdown_policy import TouchdownModel
from tools.foothold_phase import read_csv
from tools.step_data import STRIDE, check, sha
from tools.train_step import write_json
from tools.train_touchdown import INDEX, labels
from uncertainty_policy import FEATURES, UncertaintyModel, geometry_discount, risk_features

FIT_SHA = "c7a66cef9f9c41bbf5b73df4ee22e832ece0164298dff33693fd2f2142660119"
ROUTES = {
    "fit": ("gap198_offset42", "gap261_offset93", "h5_x103_w31"),
    "calibration": ("gap224_offset-128", "flat_vary"),
    "validation": ("gap279_offset-12", "h8_x103_w31"),
}
LEVEL = .90
STEPS = 500


def split_rows(rows):
    """Guard the partition before reading any trajectory or label."""
    route = {course: key for key, courses in ROUTES.items() for course in courses}
    selected = {key: [] for key in ROUTES}
    keys = set()
    for row in rows:
        if row["split"] != "holdout":
            if row["course"] in route:
                raise ValueError("Source course overlaps original training")
            continue
        key = row["actor"], row["case"]
        if key in keys or row["course"] not in route:
            raise ValueError("Unexpected or repeated old holdout episode")
        keys.add(key)
        selected[route[row["course"]]].append(row)
    if (len(route) != sum(map(len, ROUTES.values())) or [len(v) for v in selected.values()] != [34, 18, 18]
            or any({r["course"] for r in selected[key]} != set(courses) for key, courses in ROUTES.items())):
        raise ValueError("Incomplete route partition")
    return selected


def predictors(root, fit_path):
    check(fit_path, FIT_SHA)
    fit = json.loads(fit_path.read_bytes())
    models, hashes = [], {}
    for tag in ("s1", "s2"):
        file = root / tag / "touchdown.pt"
        info = fit["models"][tag]
        check(file, info["sha256"])
        state = torch.load(file, weights_only=True, map_location="cpu")
        if state["recipe"] != info["recipe"] or state["recipe"]["index_sha256"] != INDEX:
            raise ValueError("Unexpected touchdown predictor")
        model = TouchdownModel().eval()
        model.load_state_dict(state["model"], strict=True)
        models.append(model)
        hashes[tag] = info["sha256"]
    return models, hashes


@torch.no_grad()
def collect(rows, data, source, models):
    pieces, counts = [], {"episodes": len(rows), "frames": 0, "free_feet": 0, "no_load": 0}
    for trial, row in enumerate(rows):
        file = data / row["file"]
        csv = source / row["actor"] / (row["case"] + ".csv")
        check(file, row["sha256"])
        check(csv, row["csv_sha256"])
        with np.load(file, allow_pickle=False) as d:
            obs, tick = d["obs"], d["tick"]
        log = read_csv(csv)
        if (len(log) != row["ticks"] or obs.shape != (row["frames"], 997) or obs.dtype != np.float32
                or not np.isfinite(obs).all() or not np.array_equal(tick, STRIDE * np.arange(1, len(obs) + 1))):
            raise ValueError(f"Invalid trace {file}")
        idx, side, delta, x, stats = labels(log, tick)
        for key in ("frames", "free_feet", "no_load"):
            counts[key] += stats[key]
        # Reconstruct the history at every policy decision, before event filtering.
        now = tick * 2000
        edges = filter_history(obs[:, 934:], obs[:, 930], now, now)
        packet = torch.from_numpy(np.column_stack((obs, edges)))
        a, b = [m(packet[:, :997]) for m in models]
        hit = delta > 0
        which = idx[hit], side[hit]
        features = risk_features(packet, a, b)[which]
        estimate = torch.stack((a[..., 9][which], b[..., 9][which]), dim=1)
        errors = (estimate - torch.from_numpy(x[hit, None])).abs()
        discount = geometry_discount(packet).flatten()[idx[hit]]
        trial_id = torch.full((len(errors),), trial, dtype=torch.long)
        pieces.append((features, errors, discount, trial_id))
    f, e, g, ids = (torch.cat(column) for column in zip(*pieces, strict=True))
    if not len(f) or not all(torch.isfinite(v).all() for v in (f, e, g)):
        raise ValueError("No valid first-load data")
    counts.update(events=len(e), contributing_episodes=int(ids.unique().numel()))
    return dict(x=f, errors=e, y=e.amax(1), discount=g, ids=ids, counts=counts, rows=rows)


def weights(ids):
    """Equal total mass per contributing trajectory, then uniform over its decisions."""
    w = 1. / torch.bincount(ids)[ids].double()
    return w / w.sum()


def quantile(values, ids, level=LEVEL):
    if not 0 < level < 1 or not len(values) or not torch.isfinite(values).all():
        raise ValueError("Invalid weighted quantile")
    order = values.argsort()
    index = torch.searchsorted(weights(ids)[order].cumsum(0), level)
    return values[order[index]]


def fit(data):
    """Projected quantile regression keeps every feature contribution nonnegative."""
    model = UncertaintyModel()
    w = weights(data["ids"]).float()
    optimizer = torch.optim.Adam(model.parameters(), lr=.0003)
    for _ in range(STEPS):
        optimizer.zero_grad(set_to_none=True)
        residual = (data["y"] - model.radius(data["x"])) / .02
        loss = (w * torch.maximum(LEVEL * residual, (LEVEL - 1) * residual)).sum()
        loss = loss + .002 * (model.weights / .02).square().sum()
        loss.backward()
        optimizer.step()
        with torch.no_grad():
            model.weights.clamp_min_(0.)
            model.intercept.clamp_min_(.002)
    return model.eval()


@torch.no_grad()
def calibrate(model, data):
    model.offset.zero_()
    residual = data["y"] - model.radius(data["x"])
    model.offset.copy_(quantile(residual, data["ids"]).clamp_min(0.))
    return float(quantile(data["y"], data["ids"]))


def metrics(y, radius, ids):
    w = weights(ids)
    inside = y <= radius
    residual = y - radius
    return dict(events=len(y), trajectories=int(ids.unique().numel()),
                covered=int(inside.sum()), coverage=float(inside.float().mean()),
                equal_trajectory_coverage=float((inside * w).sum()),
                error_mae_mm=float(y.mean() * 1000),
                radius_mean_mm=float(radius.mean() * 1000),
                radius_mm={f"p{p}": float(radius.quantile(p / 100) * 1000) for p in (10, 25, 50, 75, 90, 95)},
                pinball_mm=float(torch.maximum(LEVEL * residual, (LEVEL - 1) * residual).mean() * 1000))


@torch.no_grad()
def evaluate(model, data, constant):
    y, ids = data["y"], data["ids"]
    radius = model.radius(data["x"])
    if not torch.isfinite(radius).all() or (radius <= 0).any():
        raise ValueError("Invalid fitted radius")
    groups = {"visible": data["discount"] > 0, "no_geometry": data["discount"] == 0,
              "radius_under_20mm": radius < .020, "radius_over_40mm": radius > .040}
    courses = np.array([row["course"] for row in data["rows"]])[ids.numpy()]
    for course in sorted(set(courses)):
        groups[str(course)] = torch.from_numpy(courses == course)
    return dict(counts=data["counts"], overall=metrics(y, radius, ids),
                constant=metrics(y, torch.full_like(y, constant), ids),
                by_seed_coverage={tag: float((data["errors"][:, j] <= radius).float().mean())
                                  for j, tag in enumerate(("s1", "s2"))},
                groups={name: metrics(y[mask], radius[mask], ids[mask])
                        for name, mask in groups.items() if mask.any()})


def run(root, review, data, source, train, fit_path):
    check(data / "index.json", INDEX)
    rows = split_rows(json.loads((data / "index.json").read_bytes())["episodes"])
    models, hashes = predictors(train, fit_path)
    training = collect(rows["fit"], data, source, models)
    model = fit(training)
    calibration = collect(rows["calibration"], data, source, models)
    constant = calibrate(model, calibration)
    recipe = dict(version=1, level=LEVEL, index_sha256=INDEX, touchdown_sha256=hashes,
                  source_fit_sha256=FIT_SHA, routes=ROUTES, steps=STEPS, features=FEATURES,
                  policy_sha256=sha(Path("uncertainty_policy.py")))
    path = root / "train/uncertainty.pt"
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save(dict(recipe=recipe, model=model.state_dict()), tmp)
    tmp.replace(path)
    # Open the final two routes only once the predictor and calibration offset are frozen.
    validation = collect(rows["validation"], data, source, models)
    results = {key: evaluate(model, group, constant) for key, group in
               (("fit", training), ("calibration", calibration), ("validation", validation))}
    report = dict(sha256=sha(path), recipe=recipe, torch=str(torch.__version__),
                  target="Larger absolute first-load X error across both seeds, one row per unloaded foot "
                         "with a first load within a healthy 160 ms window.",
                  limits="Empirical coverage only. Windows overlap and the seven historical courses were "
                         "previously inspected. The separate geometry multiplier has no coverage claim.",
                  method="Equal mass per trajectory. Nonnegative quantile regression with an additive "
                         "nonnegative weighted residual quantile on separate calibration courses.",
                  intercept_mm=float(model.intercept.detach()) * 1000, offset_mm=float(model.offset) * 1000,
                  weights_mm=dict(zip(FEATURES, (model.weights.detach() * 1000).tolist(), strict=True)),
                  constant_mm=constant * 1000, **results)
    write_json(review / "uncertainty.json", report)
    print(json.dumps(results["validation"], allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("runs/g1_horizon"))
    parser.add_argument("--review", type=Path, default=Path("review/g1-horizon"))
    parser.add_argument("--data", type=Path, default=Path("runs/g1_step/data"))
    parser.add_argument("--source", type=Path, default=Path("runs/g1_stride/eval"))
    parser.add_argument("--train", type=Path, default=Path("runs/g1_lead/train"))
    parser.add_argument("--fit", type=Path, default=Path("review/g1-lead/fit.json"))
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    run(args.root, args.review, args.data, args.source, args.train, args.fit)
