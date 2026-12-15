"""External diagnostic for the frozen Strata authority model, using paired first plans."""

from __future__ import annotations
import csv
from hashlib import sha256
import io
from pathlib import Path

import numpy as np

from tools import eval_strata as ev, strata_adapt as fit
from tools.servo_stress import require
from tools.step_data import check, sha
from tools.train_step import write_json

REPORT = ev.REVIEW / "adapt_external.json"
PEERS = ("landing", "smooth", "adapt")
LABELS = ("landing_fall", "smooth_fall", "landing_not_passed", "smooth_not_passed")


def initial(row, root):
    def read(key):
        raw = (root / row[key]).read_bytes()
        require(sha256(raw).hexdigest() == row[key + "_sha256"], "Changed " + key)
        return raw

    source = csv.DictReader(io.StringIO(read("diag").decode("ascii")))
    first = next((r for r in source if int(r["stage"])), None)
    if not first:
        return None
    tick = int(first["tick"])
    require(
        int(first["trigger"]) == int(first["adaptive"]) == int(first["leg"]) >= 0
        and int(first["skip"]) == 0
        and float(first["elapsed"]) == 0
        and 0 <= tick < row["ticks"],
        "Inconsistent first plan",
    )
    poses = read("pose")
    states = read("csv").splitlines()
    require(
        len(poses) == (row["ticks"] + 1) * 37 * 8 and len(states) == row["ticks"] + 1,
        "Bad state timeline",
    )
    prefix = sha256(poses[: (tick + 1) * 37 * 8])
    prefix.update(b"\n".join(states[: tick + 1]))
    values = [float(first[k]) for k in fit.KEYS]
    require(np.isfinite(values).all(), "Invalid query")
    return dict(
        tick=tick,
        foot=int(first["leg"]),
        eta=float(first["eta"]),
        prefix=prefix.hexdigest(),
        x=values,
        mix=float(first["mix"]),
        uncertain=float(first["uncertain"]),
    )


def paired(starts):
    if not any(starts):
        return None
    require(len(starts) == 3 and all(starts), "Unpaired first action")
    base, smooth, adapt = starts
    for peer in (base, smooth):
        require(
            all(peer[k] == adapt[k] for k in ("tick", "foot", "eta", "prefix"))
            and peer["x"][:4] == adapt["x"][:4],
            "Changed action prefix",
        )
    require(smooth["x"] == adapt["x"], "Changed prediction input")
    return adapt


def outcomes(peers):
    return [int(r["fall"]) for r in peers] + [int(not r["passed"]) for r in peers]


def auc(y, p):
    positive = p[y == 1]
    negative = p[y == 0]
    if not len(positive) or not len(negative):
        return None
    delta = positive[:, None] - negative
    return float(np.mean((delta > 0) + 0.5 * (delta == 0)))


def scores(y, p, baseline):
    result = {}
    for j, label in enumerate(LABELS):
        target, est = y[:, j], p[:, j]
        result[label] = dict(
            n=len(y),
            events=int(target.sum()),
            observed=float(target.mean()),
            predicted=float(est.mean()),
            auc=auc(target, est),
            brier=float(np.mean((target - est) ** 2)),
            constant=float(np.mean((target - baseline[j]) ** 2)),
            train_rate=float(baseline[j]),
        )
    return result


def uncertainty(y, p, u, cut):
    disagree = (y[:, 0] != y[:, 1]) | (y[:, 2] != y[:, 3])

    def group(mask):
        return dict(
            n=int(mask.sum()),
            disagreements=int(disagree[mask].sum()),
            rate=float(disagree[mask].mean()) if mask.any() else None,
            brier=float(np.mean((y[mask] - p[mask]) ** 2)) if mask.any() else None,
        )

    return dict(
        training_median=cut,
        below=group(u < cut),
        at_or_above=group(u >= cut),
        disagreement_auc=auc(disagree, u),
        disagreements=int(disagree.sum()),
    )


def evaluate(rows, training):
    train = training["rows"]
    require(
        not ({r["course"] for r in train} & {r["course"] for r in rows}),
        "Training course overlap",
    )
    _, y_train, mass = fit.kernel(train)
    columns = [1, 2, 4, 5]
    constant = (mass @ y_train + fit.PRIOR * 0.5) / (mass.sum() + fit.PRIOR)
    baseline = constant[columns]
    queries = np.array([r["x"] for r in rows])
    pred = fit.infer(train, queries, training["bandwidth"])
    observed = np.array([[r["mix"], r["uncertain"]] for r in rows])
    err = float(np.max(np.abs(observed - pred[:, [0, 2]])))
    require(err <= 1.0e-6, "Different online authority")
    probs = pred[:, 3:][:, columns]
    labels = np.array([r["y"] for r in rows])
    for r, q, z in zip(rows, pred, probs, strict=True):
        r.update(prior_fraction=float(q[1]), risk=z.tolist())
    stats = scores(labels, probs, baseline)
    courses = {}
    for course in sorted({r["course"] for r in rows}):
        use = np.array([r["course"] == course for r in rows])
        courses[course] = scores(labels[use], probs[use], baseline)
    for key, entry in stats.items():
        peers = [v[key] for v in courses.values()]
        for metric in ("brier", "constant"):
            entry["course_" + metric] = float(np.mean([p[metric] for p in peers]))
        entry["improved_courses"] = sum(p["brier"] < p["constant"] for p in peers)
    cut = float(np.median([r["oof"][2] for r in train]))
    return dict(
        scores=stats,
        courses=courses,
        uncertainty=uncertainty(labels, probs, pred[:, 2], cut),
        peak_authority_or_uncertainty_error=err,
    )


def report():
    root = ev.ROOT
    data = ev.read(root / "summary.json")
    summary = sha(root / "summary.json")
    check(root / "matrix.json", data["matrix_sha256"])
    plan = ev.read(root / "matrix.json")["protocol"]
    require(
        data["complete"]
        and data["actors"] == ev.ACTORS
        and len(data["episodes"]) == 800
        and plan["cases"] == ev.matrix()
        and plan["arms"] == list(ev.ARMS),
        "Incomplete Strata run",
    )
    require(plan["tempo_sha256"] == fit.SUMMARY, "Wrong history")
    training = ev.read(fit.REPORT)
    check(fit.RT, plan["sources"][fit.RT.as_posix()])
    check(Path(fit.__file__), training["source_sha256"])
    require(
        training["summary_sha256"] == fit.SUMMARY
        and fit.header(training["rows"], training["bandwidth"]) == fit.RT.read_bytes()
        and training["features"] == fit.KEYS
        and training["header_sha256"] == sha(fit.RT),
        "Mismatched historical model",
    )
    idx = {(r["actor"], r["case"]): r for r in data["episodes"]}
    require(len(idx) == 800, "Duplicate campaign row")
    main = ev.read(ev.REVIEW / "strata.json")
    require(
        main["summary_sha256"] == summary
        and main["matrix_sha256"] == data["matrix_sha256"],
        "Stale main report",
    )
    arms = {
        (r["case"], r["seed"]): r["arms"]
        for r in main["rows"]
        if r["group"] in ev.GROUPS
    }
    require(len(arms) == 50, "Incomplete reference")
    active = []
    absent = []
    totals = {a: [] for a in PEERS}
    for case in plan["cases"]:
        if case["group"] not in ev.GROUPS:
            continue
        for seed in ev.SEEDS:
            peers = [idx[a + "_" + seed, case["case"]] for a in PEERS]
            for arm, r in zip(PEERS, peers, strict=True):
                require(all(r[k] == v for k, v in case.items()), "Incorrect condition")
                totals[arm].append(r)
            start = paired([initial(r, root) for r in peers])
            for a, r in zip(PEERS, peers, strict=True):
                recorded = arms[case["case"], seed][a]
                require(
                    all(
                        recorded[k] == r[k]
                        for k in (
                            "actor",
                            "fall",
                            "passed",
                            "csv_sha256",
                            "pose_sha256",
                            "diag_sha256",
                        )
                    )
                    and recorded["first_ms"]
                    == (None if start is None else 2 * start["tick"]),
                    "Divergent main report",
                )
            entry = dict(
                course=case["course"],
                case=case["case"],
                seed=seed,
                y=outcomes(peers[:2]),
                adapt_fall=peers[-1]["fall"],
                adapt_passed=peers[-1]["passed"],
            )
            if start is None:
                absent.append(entry)
            else:
                active.append(dict(**entry, **start))
    require(
        len(active) + len(absent) == 50 and len({r["course"] for r in active}) == 5,
        "Missing transfer coverage",
    )
    result = evaluate(active, training)
    check(root / "summary.json", summary)
    check(root / "matrix.json", data["matrix_sha256"])
    return dict(
        source_sha256=sha(Path(__file__)),
        summary_sha256=summary,
        matrix_sha256=data["matrix_sha256"],
        contact_source_sha256=main["source_sha256"],
        training_sha256=sha(fit.REPORT),
        training_summary_sha256=fit.SUMMARY,
        header_sha256=sha(fit.RT),
        labels=LABELS,
        matched=len(active),
        rows=active,
        absent=absent,
        full_counts={
            a: dict(
                n=len(rr),
                fall=sum(int(r["fall"]) for r in rr),
                passed=sum(int(r["passed"]) for r in rr),
            )
            for a, rr in totals.items()
        },
        design="All new routes and links, two seeds, no fitting. Identical pre-action physical histories and first plan. Landing shares four features, Smooth and Adapt share eight. Predictions checked against online Adapt. Risk outcomes under Landing and Smooth only.",
        limitations="Balance unavailable. U includes prior mass and three-arm disagreement. Pairwise disagreement is a partial proxy. Five correlated course clusters. Intervention-conditioned estimates cannot establish gains in closed loop.",
        **result,
    )


if __name__ == "__main__":
    result = report()
    write_json(REPORT, result)
    print(
        result["matched"],
        result["scores"],
        result["uncertainty"],
        result["full_counts"],
    )
