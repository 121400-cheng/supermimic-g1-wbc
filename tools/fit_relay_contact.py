"""Fit bounded contact gains on old Horizon pulses only. Validate by leaving out entire courses."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch

from relay_contact import ContactSwitch, STATES

PULSE = "33ad10b6851a058da5f1114f46acd4c092e49a4bde711bb6a990cb14e4393cd0"
SURVIVAL = "a17671b12e36650825988dabc2cb7961a3215c6dc34b40512125d29bc8912b01"
TIME = np.arange(20, 161, 20)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def read_inputs(folder):
    pulse, forecast = [folder/name for name in ("pulse.json", "survival.json")]
    require(digest(pulse) == PULSE and digest(forecast) == SURVIVAL, "Changed historical panel")
    source, result = [json.loads(path.read_bytes()) for path in (pulse, forecast)]
    require(result["pulse_sha256"] == PULSE and source["summary_sha256"] == result["summary_sha256"]
            and source["times_ms"] == result["times_ms"] == TIME.tolist(), "Mismatched experiments")
    events = {(r["actor"], r["case"]): r for r in source["episodes"]}
    rows = result["episodes"]
    require(len(rows) == len(events) == len({(r["actor"], r["case"]) for r in rows}) == 40,
            "Incomplete historical data")
    for r in rows:
        a = events[r["actor"], r["case"]]
        require(a["eligible"] and all(a[k] == r[k] for k in ("tick", "foot", "trace_sha256", "first_contact_ms"))
                and np.array_equal(np.asarray(a["predicted_mm"])[:, 1], r["kernel_z_mm"])
                and np.array_equal(np.asarray(a["observed_mm"])[:, 1], r["observed_z_mm"]),
                "Unmatched forecast and withdrawal")
    return rows, source["summary_sha256"]


def folds(rows):
    """A physical course stays intact across actors, speeds, seeds and link profiles."""
    courses = np.array([r["case"].rsplit("_v", 1)[0] for r in rows])
    groups = np.unique(courses)
    panel = {(f"{arm}_s{seed}", p) for arm in ("mpc", "horizon") for seed in (1, 2)
             for p in ("clean", "combined")}
    require(len(groups) == 5 and len(rows) == 40, "Expected five complete courses")
    for group in groups:
        test = courses == group
        require({(r["actor"], r["case"].rsplit("_", 1)[1]) for r, keep in zip(rows, test) if keep} == panel,
                "Incomplete course or duplicates")
        yield str(group), ~test, test


def membership(prob):
    require(prob.ndim == 2 and prob.shape[1] == 9 and np.isfinite(prob).all() and (prob >= 0).all()
            and np.allclose(prob.sum(1), 1., atol=1.e-6, rtol=0.), "Invalid contact probabilities")
    p = prob[:, :8]
    total = p.cumsum(axis=1)
    free = np.clip(1.-total, 0., 1.)
    return np.stack([free*(TIME <= 80), free*(TIME > 80), p, np.clip(total-p, 0., 1.)], axis=-1)


def fit(x, y, weights):
    """Ordered weighted LAD by pooling adjacent violations. No division by zero-dose samples."""
    require(x.shape == y.shape == weights.shape[:2] and weights.shape[-1] == 4 and
            np.isfinite(x).all() and np.isfinite(y).all() and np.isfinite(weights).all()
            and (weights >= 0).all(), "Invalid response samples")
    mask = x != 0
    ratio = y[mask]/x[mask]
    order = np.argsort(ratio, kind="stable")
    mass = (weights[mask]*np.abs(x[mask, None]))[order]
    require((mass.sum(0) > 0).all(), "Unidentified response state")

    def median(lo, hi):
        c = mass[:, lo:hi].sum(axis=1).cumsum()
        return float(np.clip(ratio[order[np.searchsorted(c, c[-1]/2)]], 0., 1.))

    blocks = []
    for i in range(4):
        blocks.append((i, i+1))
        while len(blocks) > 1 and median(*blocks[-1]) > median(*blocks[-2]):
            blocks[-2:] = [(blocks[-2][0], i+1)]
    return np.array([median(i, j) for i, j in blocks for _ in range(i, j)])


def compare(x, y, fixed, pred, first):
    errors = {k: abs(y-v) for k, v in (("kernel", x), ("survival", fixed), ("switch", pred))}

    def scores(mask):
        mask = np.broadcast_to(mask, y.shape)
        count = mask.sum(1)
        use = count > 0
        out = dict(windows=int(use.sum()), points=int(mask.sum()),
                   mae_mm={k: float(v[mask].mean()) if mask.any() else None for k, v in errors.items()})
        for base in ("kernel", "survival"):
            change = ((errors["switch"]-errors[base])*mask).sum(1)[use]
            out["vs_"+base] = dict(wins=int((change < 0).sum()), losses=int((change > 0).sum()),
                                   ties=int((change == 0).sum()))
        return out

    return dict(full=scores(TIME <= 160), early=scores(TIME <= 80), late=scores(TIME > 80),
                before_contact=scores(TIME < first[:, None]), after_contact=scores(TIME >= first[:, None]))


def run(folder, out):
    rows, source = read_inputs(folder)
    p, x, y, fixed = [np.asarray([r[k] for r in rows])
                      for k in ("probabilities", "kernel_z_mm", "observed_z_mm", "weighted_z_mm")]
    w = membership(p)
    require(np.allclose(x*w[:, :, :2].sum(2), fixed, atol=1.e-10, rtol=0.), "Different survival reference")
    # Measured contacts are used only for retrospective error breakdowns.
    first = np.array([r["first_contact_ms"] or np.inf for r in rows])
    pred = np.full_like(y, np.nan)
    splits = {}
    for name, train, test in folds(rows):
        gains = fit(x[train], y[train], w[train])
        pred[test] = x[test]*np.clip(w[test]@gains, 0., 1.)
        splits[name] = dict(gains=gains.tolist(), training_windows=int(train.sum()),
                            **compare(x[test], y[test], fixed[test], pred[test], first[test]))
    require(np.isfinite(pred).all(), "Missing out-of-course prediction")
    report = dict(schema=1, states=list(STATES), gains=fit(x, y, w).tolist(), times_ms=TIME.tolist(),
                  summary_sha256=source, pulse_sha256=PULSE, survival_sha256=SURVIVAL,
                  source_sha256=digest(Path(__file__)), controller_sha256=digest(Path("relay_contact.py")),
                  method="Ordered L1 regression. Minimize sum of predicted state probabilities times "
                         "absolute error of each state response, with unit-bounded nonincreasing gains. "
                         "Switch by marginalizing gains over the frozen first-load probability bins. "
                         "The onset bin spans the first load, with a separate persistence gain thereafter.",
                  scope="Exploratory SIL only. Five old physical courses, 40 correlated decisions. "
                        "One course held out per fold across both seeds, profiles and actors. Reported errors "
                        "use out-of-course predictions only. Final gains refit on all old data. Measured "
                        "contacts stratify errors only. No Relay trials, hardware or closed-loop inference.",
                  folds=splits, validation=compare(x, y, fixed, pred, first))
    report["by_arm"] = {}
    for arm in ("mpc", "horizon"):
        use = np.array([r["actor"].startswith(arm+"_") for r in rows])
        report["by_arm"][arm] = compare(x[use], y[use], fixed[use], pred[use], first[use])
    report["out_of_fold"] = [dict(actor=r["actor"], case=r["case"], predicted_z_mm=v.tolist())
                             for r, v in zip(rows, pred)]
    contact = torch.zeros(len(rows), 2, 10)
    contact[:, :, :9] = torch.tensor(p[:, None], dtype=torch.float32)
    deployed = ContactSwitch(report)(None, None, contact).numpy()
    require(np.allclose(deployed, (w@report["gains"])[:, None], atol=1.e-6, rtol=0.), "Wrong online gains")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("review/g1-horizon"))
    parser.add_argument("--out", type=Path, default=Path("review/g1-relay/contact.json"))
    args = parser.parse_args()
    result = run(args.source, args.out)
    print(result["gains"], result["validation"]["full"])
