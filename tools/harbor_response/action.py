"""Offline paired dynamics model. Keep each geometry, its controls and its labels together."""

from pathlib import Path

import numpy as np

from tools.bridge_review import ROOT, digest, require
from tools.harbor_handoff.protocol import raw, save_once
from tools.harbor_timing.plan import save_table

BASE = ROOT / "review/g1-harbor-next"
SOURCE = BASE / "01-intervention"
KIN = BASE / "02-dynamics"
OUT = ROOT / "review/g1-harbor-response/01-action"
LOCKS = {
    "audit": "899f0fbcb4f2a40f3326ab8bbe25873942d2ca63f69a82644398b199ab668b38",
    "262": "14154c78443d2c727e48ae89207863575e8a2a3f7bc64e587d25a57fc0bdba00",
    "267": "99b35509850058665edf4aece4f7aee6d73197bee0d9e3d322ccd72e5102978e",
    "271": "d33858e1eaa15730fd4b20f6d8bb7601edfcbc007bf5c8d8cce7cccfadbe6b18",
}
GROUPS = ("262", "267", "271")
HORIZONS = (200, 500, 1000, 2000)
FIELDS = (
    "pelvis_z_mm",
    "angular_momentum_norm",
    "L_sole_mm",
    "R_sole_mm",
    "L_rear_mm",
    "R_rear_mm",
)
TARGETS = [(ms, k) for ms in HORIZONS for k in FIELDS] + [(3200, "wall_ticks")]
ACTIONS = {"noop": (0.0, 0.0), "half": (1.0, 0.0), "fast": (0.0, 1.0)}
LABELS = ("half", "fast")
RIDGE = 1.0


def plan():
    return dict(
        sources=LOCKS,
        groups=list(GROUPS),
        targets=[list(t) for t in TARGETS],
        action_codes={k: list(v) for k, v in ACTIONS.items()},
        design="Paired delta from original expiry at each horizon after the first grant. No labels for tuning.",
        inputs=[
            "1",
            "(vx-0.8)/0.4",
            "vy/0.4",
            "vz/0.4",
            "hy/4",
            "(L_rear_mm-R_rear_mm)/500",
        ],
        delay_ms=8,
        split="One entire geometry held out. Both nonreference actions predicted independently.",
        ridge=RIDGE,
        baselines=["zero paired change", "same ridge with action indicators only"],
        sensitivity="Remove one training geometry at a time. No population coverage guarantee.",
        scope="Post-hoc offline model. Historical scenarios already seen. Never send a policy action.",
    )


def features(trajectory, decision):
    # Restrict indexing to one delayed row, without peeking at the decision state.
    require(4 <= decision < len(trajectory) + 4, "Missing delayed sample")
    v = trajectory[decision - 4]
    x = np.array(
        [
            1.0,
            (v[3] - 0.8) / 0.4,
            v[4] / 0.4,
            v[5] / 0.4,
            v[7] / 4.0,
            (v[10] - v[14]) / 500.0,
        ]
    )
    require(np.isfinite(x).all(), "Bad state")
    return x


def targets(z, offset, entry, record):
    score = record["score"]
    stop = entry + 1600
    require(len(z) > offset + 1000 and score["ticks"] >= stop, "Truncated future")
    require(
        not record["walls"] or min(record["walls"]) >= entry + 1000,
        "Post-contact kinematics",
    )
    labels = []
    for ms in HORIZONS:
        r = z[offset + ms // 2]
        labels.extend([r[9] * 1000, np.linalg.norm(r[6:9]), r[12], r[16], r[10], r[14]])
    labels.append(sum(entry <= k < stop for k in record["walls"]))
    require(np.isfinite(labels).all(), "Bad targets")
    return np.array(labels)


def load():
    path = SOURCE / "audit.json"
    require(digest(path) == LOCKS["audit"], "Input identity")
    audit = raw(path)
    require(digest(SOURCE / "protocol.json") == audit["protocol"], "Protocol changed")
    spec = raw(SOURCE / "protocol.json")
    result = {}
    for key in GROUPS:
        meta = KIN / f"{key}.json"
        path = KIN / f"{key}.npz"
        require(
            digest(meta) == LOCKS[key] and digest(path) == raw(meta)["sha256"],
            "Changed features",
        )
        entry = spec["cases"][key]["entry"]
        idx = entry - spec["split"]
        require(idx >= 4 and raw(meta)["start_ms"] == 2 * spec["split"], "Clock drift")
        with np.load(path, allow_pickle=False) as f:
            z = {a: f[a] for a in ACTIONS}
        x = features(z["noop"][: idx - 4 + 1], idx)
        values = {}
        flags = {}
        for arm in ACTIONS:
            path = SOURCE / f"{key}-{arm}.json"
            require(
                digest(path)
                == audit["receipts"][path.name]
                == raw(meta)["inputs"][arm],
                "Pair changed",
            )
            rec = raw(path)
            r = rec["child"]
            require(
                rec["arm"] == arm
                and r["envelope"][0][0] == entry
                and np.array_equal(
                    z["noop"][: idx + 1], z[arm][: idx + 1], equal_nan=True
                ),
                "Different prefix",
            )
            values[arm] = targets(z[arm], idx, entry, r)
            s = r["score"]
            flags[arm] = dict(
                fall=s["fall"],
                passed=s["passed"],
                clean=s["clean_pass"],
                motion_changed=rec["first_change"]["post"] is not None,
            )
        result[key] = dict(
            x=x,
            entry=entry,
            labels=np.array([values[a] - values["noop"] for a in LABELS]),
            outcomes=flags,
        )
    return result


def fit(data, train, held, conditional=True):
    require(
        train
        and held in GROUPS
        and set(train) <= set(GROUPS)
        and len(set(train)) == len(train)
        and held not in train,
        "Geometry leakage",
    )
    x = np.array([data[k]["x"] for k in train])
    if not conditional:
        x = x[:, :1]
    y = np.stack([data[k]["labels"] for k in train])
    require(np.isfinite(y).all() and np.isfinite(x).all(), "Invalid fold")
    # Two separate action blocks with a common ridge penalty; dual system has at most two rows.
    w = x.T @ np.linalg.solve(x @ x.T + RIDGE * np.eye(len(x)), y.reshape(len(x), -1))
    return w.reshape(x.shape[1], len(LABELS), len(TARGETS))


def predict(weights, x, arm):
    weights = np.asarray(weights, dtype=float)
    x = np.asarray(x, dtype=float)
    require(
        arm in ACTIONS
        and x.shape == (6,)
        and np.isfinite(x).all()
        and weights.shape
        in ((6, len(LABELS), len(TARGETS)), (1, len(LABELS), len(TARGETS)))
        and np.isfinite(weights).all(),
        "Unobserved action or invalid state",
    )
    return np.asarray(ACTIONS[arm]) @ np.tensordot(x[: len(weights)], weights, axes=1)


def number(v):
    return round(float(v), 9)


def evaluate(data):
    require(set(data) == set(GROUPS), "Missing group")
    rows = []
    models = {}
    for held in GROUPS:
        train = [k for k in GROUPS if k != held]
        w = fit(data, train, held)
        blind = fit(data, train, held, conditional=False)
        sub = [fit(data, [k], held) for k in train]
        x = data[held]["x"]
        models[held] = dict(
            train=train,
            weight=np.round(w, 10).tolist(),
            action_only=np.round(blind, 10).tolist(),
            delayed_x=np.round(x, 10).tolist(),
            sample_ms=2 * data[held]["entry"] - 8,
            grant_ms=2 * data[held]["entry"],
        )
        for j, arm in enumerate(LABELS):
            pred = predict(w, x, arm)
            unit = predict(blind, x, arm)
            sensitivity = np.stack([predict(v, x, arm) for v in sub])
            truth = data[held]["labels"][j]
            for i, (ms, k) in enumerate(TARGETS):
                lo, hi = sensitivity[:, i].min(), sensitivity[:, i].max()
                rows.append(
                    dict(
                        holdout=held,
                        arm=arm,
                        ms=ms,
                        target=k,
                        observed=number(truth[i]),
                        model=number(pred[i]),
                        action_only=number(unit[i]),
                        drop_one_min=number(lo),
                        drop_one_max=number(hi),
                    )
                )
    return models, rows


def summarize(rows, data):
    errors = []
    for ms, k in TARGETS:
        group = [r for r in rows if r["target"] == k and r["ms"] == ms]
        require(
            len(group) == 6
            and {(r["holdout"], r["arm"]) for r in group}
            == {(g, a) for g in GROUPS for a in LABELS},
            "Fold coverage",
        )
        y = np.array([r["observed"] for r in group])
        yhat = np.array([r["model"] for r in group])
        blind = np.array([r["action_only"] for r in group])
        errors.append(
            dict(
                ms=ms,
                target=k,
                no_action_mae=number(np.mean(abs(y))),
                action_only_mae=number(np.mean(abs(y - blind))),
                model_mae=number(np.mean(abs(y - yhat))),
                max_abs_error=number(np.max(abs(y - yhat))),
                outside_drop_one=sum(
                    not r["drop_one_min"] <= r["observed"] <= r["drop_one_max"]
                    for r in group
                ),
            )
        )
    risk = []
    for r in rows:
        if r["target"] == "wall_ticks":
            outcome = data[r["holdout"]]["outcomes"][r["arm"]]
            risk.append(
                dict(
                    **r,
                    **outcome,
                    consistent_wall_reduction=max(r["model"], r["drop_one_max"]) < 0,
                )
            )
    return errors, risk


def report():
    data = load()
    models, rows = evaluate(data)
    errors, risk = summarize(rows, data)
    return (
        dict(
            plan=plan(), folds=models, source=digest(Path(__file__)), deployment=False
        ),
        rows,
        errors,
        risk,
    )


if __name__ == "__main__":
    model, rows, errors, risk = report()
    save_once(OUT / "model.json", model)
    for name, records in (
        ("predictions", rows),
        ("errors", errors),
        ("counterexamples", risk),
    ):
        save_table(OUT / f"{name}.csv", records)
    print(len(rows), "held-out scalar targets across three geometries; offline only")
