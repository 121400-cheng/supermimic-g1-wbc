"""Cross-fit Accord's link-dependent risk over frozen Pact factorial interventions."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
import json

import numpy as np

from tools import accord_risk_data as data
from tools.accord_risk_data import ARMS, TARGETS, features as features
from tools.servo_stress import require
from tools.step_data import check, sha
from tools.train_step import write_json

PATH = Path("review/g1-accord/risk.json")
PRIOR = 0.25
COST = np.array([0.60, 0.25, 0.10, 0.05])
BANDS = (0.50, 0.80, 1.25)
RIDGE = (0.5, 1.5, 4.0)
# contact, csend, clisten, fusion: TX and RX levels are orthogonal by design.
FACTOR = np.array([[1, -1, -1, 1], [1, 1, -1, -1], [1, -1, 1, -1], [1, 1, 1, 1]], float)
BASELINES = ("constant", "pooled", "link_only", "no_receipt", "model")


def fit(rows):
    """Keep route clusters only for training weights and deletion stability."""
    rows = [r for r in rows if r["plan"]]
    order = sorted({r["course"] for r in rows})
    require(len(order) >= 2, "Need at least two observed routes")
    return dict(
        x=[r["plan"]["x"] for r in rows],
        y=[r["y"] for r in rows],
        cluster=[order.index(r["course"]) for r in rows],
    )


def batch(model, query, *, h=None, ridge=None, receipt=True, omit=None):
    """Only observed states and packet history determine similarity to training pairs."""
    routes = np.array(model["cluster"])
    select = routes != omit if omit is not None else np.ones(len(routes), bool)
    routes = routes[select]
    counts = np.bincount(routes)
    mass = 1.0 / counts[routes]
    x = np.array(model["x"], float)[select]
    y = np.array(model["y"], float)[select]
    h = model["h"] if h is None else h
    ridge = model["ridge"] if ridge is None else ridge
    q = np.array(query, float)
    require(
        q.ndim == 2 and q.shape[1] == len(data.FEATURES) + 3 and np.isfinite(q).all(),
        "Invalid query",
    )
    diff = q[:, None, :] - x[None, :, :]
    body = np.mean(np.minimum(np.abs(diff[:, :, :-3] / data.SCALE), 3.0) ** 2, axis=2)
    age = np.mean((diff[:, :, -3:] / data.AGE_SCALE) ** 2, axis=2)
    distance = body + (0.35 * age if receipt else 0.0)
    weights = np.exp(-0.5 * distance / (h * h)) * mass
    denom = weights.sum(axis=1) + PRIOR
    raw = (np.einsum("bi,ijk->bjk", weights, y) + 0.5 * PRIOR) / denom[:, None, None]
    basis = np.einsum("ij,bjk->bik", FACTOR.T * 0.25, raw)
    # Independent shrinkage of each factor toward its unseen peer. The TX:RX
    # interaction is attenuated twice. This is a convex mixture, not clipping.
    rho = denom / (denom + ridge)
    basis[:, 1:3, :] *= rho[:, None, None]
    basis[:, 3, :] *= rho[:, None] ** 2
    pred = np.einsum("ij,bjk->bik", FACTOR, basis)
    require(np.all((pred >= -1.0e-12) & (pred <= 1.0 + 1.0e-12)), "Invalid probability")
    return pred, PRIOR / denom


def train(rows):
    """Tune only within the active training partition."""
    loss = []
    for key in sorted({r["course"] for r in rows}):
        train = [r for r in rows if r["course"] != key and r["plan"]]
        valid = [r for r in rows if r["course"] == key and r["plan"]]
        if not valid:
            continue
        model = fit(train)
        x = [r["plan"]["x"] for r in valid]
        y = np.array([r["y"] for r in valid])
        loss.append(
            [
                [
                    float(np.mean((batch(model, x, h=h, ridge=r)[0] - y) ** 2))
                    for r in RIDGE
                ]
                for h in BANDS
            ]
        )
    curve = np.mean(loss, axis=0)
    i, j = np.unravel_index(np.argmin(curve), curve.shape)
    return dict(fit(rows), h=BANDS[i], ridge=RIDGE[j], curve=curve.tolist())


def load_model(path=PATH):
    artifact = json.loads(path.read_bytes())
    check(Path(__file__), artifact["source_sha256"])
    check(Path(data.__file__), artifact["features_sha256"])
    return artifact["model"]


def predict(model, x, arms=ARMS):
    """Prospective probabilities for one accepted Contact plan and its eligible links."""
    require(
        len(arms) == len(set(arms)) and "contact" in arms and set(arms) <= set(ARMS),
        "Invalid link options",
    )
    ids = [i for i, k in enumerate(ARMS) if k in arms]
    labels = [ARMS[i] for i in ids]
    estimate, prior = batch(model, [x])
    global_rates = batch(model, [x], h=1.0e30, ridge=0.0)[0][0]
    # A shared risk and a link-specific risk without past receipt history are
    # distinct controls. All three use the same underlying training rows.
    pool = estimate[0].mean(0)
    baseline = dict(
        constant=np.tile(global_rates.mean(0), (4, 1)),
        pooled=np.tile(pool, (4, 1)),
        link_only=global_rates,
        no_receipt=batch(model, [x], receipt=False)[0][0],
        model=estimate[0],
    )
    prediction = {k: v[ids].tolist() for k, v in baseline.items()}
    chosen = {
        k: labels[int(np.argmin(np.array(v) @ COST))] for k, v in prediction.items()
    }
    votes = []
    for route in sorted(set(model["cluster"])):
        rates = batch(model, [x], omit=route)[0][0, ids]
        votes.append(labels[int(np.argmin(rates @ COST))])
    best = chosen["model"]
    stable = best if all(k == best for k in votes) else "contact"
    return dict(
        arms=labels,
        probabilities={
            a: dict(zip(TARGETS, p, strict=True))
            for a, p in zip(labels, prediction["model"], strict=True)
        },
        choice=best,
        stable=stable,
        votes=votes,
        prior_fraction=float(prior[0]),
        prediction=prediction,
        selected=chosen,
    )


def with_predictions(rows, arms, model):
    records = []
    for row in rows:
        p = predict(model, row["plan"]["x"], arms) if row["plan"] else None
        records.append(dict(row, pred=p))
    return records


def crossfit(rows):
    result = []
    folds = {}
    for course in sorted({r["course"] for r in rows}):
        train_rows = [r for r in rows if r["course"] != course]
        model = train(train_rows)
        holdout = [r for r in rows if r["course"] == course]
        result.extend(with_predictions(holdout, ARMS, model))
        folds[course] = dict(
            n=len(holdout),
            train_pairs=len(model["x"]),
            h=model["h"],
            ridge=model["ridge"],
            curve=model["curve"],
        )
    return result, folds


def probabilities(rows, arms):
    active = [r for r in rows if r["pred"]]
    y = np.array([r["y"] for r in active])
    courses = np.array([r["course"] for r in active])
    output = {}
    for key in BASELINES:
        p = np.array([r["pred"]["prediction"][key] for r in active])
        require(p.shape == y.shape, "Wrong action-target mapping")
        brier = (p - y) ** 2
        by_course = {
            k: brier[courses == k].mean(axis=(0, 1)) for k in sorted(set(courses))
        }
        output[key] = dict(
            course_brier=dict(
                zip(
                    TARGETS,
                    np.mean(list(by_course.values()), axis=0).tolist(),
                    strict=True,
                )
            ),
            course_detail={k: v.tolist() for k, v in by_course.items()},
            arm={
                a: dict(
                    predicted=p[:, i].mean(axis=0).tolist(),
                    observed=y[:, i].mean(axis=0).tolist(),
                    brier=brier[:, i].mean(axis=0).tolist(),
                )
                for i, a in enumerate(arms)
            },
        )
    return output


def contrasts(rows, arms):
    active = [r for r in rows if r["pred"]]
    y = np.array([r["y"] for r in active])
    p = np.array([r["pred"]["prediction"]["model"] for r in active])
    out = {}
    for j, arm in enumerate(arms[1:], 1):
        observed = y[:, j] - y[:, 0]
        delta = p[:, j] - p[:, 0]
        summary = {}
        for i, target in enumerate(TARGETS):
            a = observed[:, i]
            b = delta[:, i]
            summary[target] = dict(
                discordant=int(np.count_nonzero(a)),
                worse=int(np.sum(a > 0)),
                better=int(np.sum(a < 0)),
                correct=int(np.sum(b * a > 1.0e-12)),
                wrong=int(np.sum(b * a < -1.0e-12)),
                tied=int(np.sum((a != 0) & (np.abs(b) <= 1.0e-12))),
                mean_delta=float(a.mean()),
                predicted_delta=float(b.mean()),
                delta_rmse=float(np.mean((a - b) ** 2) ** 0.5),
            )
        out[arm + "_minus_contact"] = summary
    return dict(
        n=len(active),
        any_disagreement=dict(
            zip(TARGETS, np.ptp(y, axis=1).sum(0).tolist(), strict=True)
        ),
        comparisons=out,
    )


def policies(rows, arms):
    """Complete observed potential outcomes give direct rollout-policy scores."""
    y = np.array([r["y"] for r in rows])
    status = np.array([r["pred"] is not None for r in rows])
    policies = {arm: [arm] * len(rows) for arm in arms}
    for key in ("link_only", "no_receipt", "model", "stable"):
        policies[key] = [
            "contact"
            if not r["pred"]
            else r["pred"]["stable"]
            if key == "stable"
            else r["pred"]["selected"][key]
            for r in rows
        ]
    policies["hindsight_lower_bound"] = [arms[i] for i in np.argmin(y @ COST, axis=1)]
    result = {}
    for name, selected in policies.items():
        index = [arms.index(a) for a in selected]
        actual = y[np.arange(len(rows)), index, :]
        diff = actual - y[:, 0, :]
        scores = actual @ COST
        courses = np.array([r["course"] for r in rows])
        result[name] = dict(
            n=len(rows),
            counts=dict(Counter(selected)),
            matched=int(status.sum()),
            outcomes=dict(zip(TARGETS, actual.sum(axis=0).tolist(), strict=True)),
            passes=int(np.sum(1 - actual[:, 1])),
            added_vs_contact=(diff > 0).sum(0).tolist(),
            avoided_vs_contact=(diff < 0).sum(0).tolist(),
            cost=float(scores.mean()),
            course_cost={
                c: float(scores[courses == c].mean()) for c in sorted(set(courses))
            },
        )
    return result


def summarize(rows, arms):
    return dict(
        matched=sum(bool(r["plan"]) for r in rows),
        no_plan_falls=sum(r["y"][0][0] for r in rows if not r["plan"]),
        probabilities=probabilities(rows, arms),
        contrasts=contrasts(rows, arms),
        policies=policies(rows, arms),
    )


def report():
    rows, matrix = data.history()
    model = train(rows)
    held, folds = crossfit(rows)
    return dict(
        source_sha256=sha(Path(__file__)),
        features_sha256=sha(Path(data.__file__)),
        summary_sha256=data.HISTORICAL,
        matrix_sha256=matrix,
        interaction_sha256=data.FACTORIAL,
        arms=ARMS,
        features=[*data.FEATURES, *data.HISTORY],
        targets=TARGETS,
        actuator_counts=data.KEYS,
        scale=data.SCALE.tolist(),
        age_scale=data.AGE_SCALE.tolist(),
        cost=COST.tolist(),
        band=BANDS,
        ridge=RIDGE,
        prior_mass=PRIOR,
        model=model,
        folds=folds,
        rows=held,
        **summarize(held, ARMS),
        design="Nested grouped cross-fitting. Five entire held-out routes. First-plan timing, pose, commands and prior 100 ms of completed packet ages only. Dynamic rule compares full-run sender and receiver alternatives. No-action rows remain in policy totals.",
        limits="Contact and Fusion pose, physics prefix and onsite features directly matched. Csend and Clisten use frozen repeated harness pose checks and stored telemetry only. Endpoint jumps span the whole episode. Mean scores do not establish safe individual switches. No physical hardware outcomes.",
    )


if __name__ == "__main__":
    results = report()
    write_json(PATH, results)
    print(results["matched"], results["model"]["h"], results["model"]["ridge"])
    print({k: a["course_brier"] for k, a in results["probabilities"].items()})
    print(
        {
            k: [a["counts"], a["outcomes"], a["cost"]]
            for k, a in results["policies"].items()
        }
    )
