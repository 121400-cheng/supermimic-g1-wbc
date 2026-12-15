"""Evaluate frozen Accord risk on the first two unmodified paired controllers."""

from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path

from tools import accord_risk as fit, accord_risk_data as data, eval_accord as ev
from tools.servo_stress import require
from tools.step_data import check, sha
from tools.train_step import write_json

ARMS = ("contact", "fusion")
ACTORS = [a + "_" + s for a in ARMS for s in ev.SEEDS]
REPORT = ev.REVIEW / "risk_external.json"


def digest(records):
    """A canonical snapshot stays stable when unrelated actors are appended."""
    return sha256(
        json.dumps(
            records, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode("utf8")
    ).hexdigest()


def prefix(summary, cases):
    require(
        summary["actors"][:4] == ACTORS and ev.ACTORS[:4] == ACTORS,
        "Pending Contact/Fusion actor set",
    )
    n = len(cases)
    actors = {}
    for j, a in enumerate(ACTORS):
        selected = summary["episodes"][j * n : (j + 1) * n]
        require(
            [(r["actor"], r["case"]) for r in selected]
            == [(a, c["case"]) for c in cases],
            "Incomplete actor",
        )
        require(
            all(
                all(r[k] == v for k, v in c.items())
                for c, r in zip(cases, selected, strict=True)
            ),
            "Changed conditions",
        )
        actors[a] = selected
    return actors


def report(root=ev.ROOT):
    fitted = fit.load_model()
    hist = ev.read(fit.PATH)
    require(
        hist["summary_sha256"] == ev.PRIOR == data.HISTORICAL
        and hist["interaction_sha256"] == data.FACTORIAL,
        "Different training study",
    )
    doc = ev.read(root / "summary.json")
    check(root / "matrix.json", doc["matrix_sha256"])
    plan = ev.read(root / "matrix.json")["protocol"]
    require(
        plan["pact_sha256"] == data.HISTORICAL
        and plan["arms"] == list(ev.ARMS)
        and plan["seeds"] == list(ev.SEEDS)
        and plan["cases"] == ev.matrix(),
        "Unrecognized Accord matrix",
    )
    snapshot = prefix(doc, plan["cases"])
    rows = []
    previous = {r["course"] for r in hist["rows"]}
    for j, case in enumerate(plan["cases"]):
        if case["group"] not in ev.GROUPS:
            continue
        require(case["course"] not in previous, "Training course reused")
        for seed in ev.SEEDS:
            runs = {}
            evidence = {}
            for arm in ARMS:
                record = snapshot[arm + "_" + seed][j]
                runs[arm] = data.read_run(record, root)
                evidence[arm] = {
                    k: record[k]
                    for k in ("ticks", "pose_sha256", "csv_sha256", "diag_sha256")
                }
            outcomes = [data.outcome(runs[a]["entry"]) for a in ARMS]
            paired = data.match(runs)
            require(
                paired["plan"] or outcomes[0] == outcomes[1],
                "Changed outcomes without an action",
            )
            rows.append(
                dict(
                    case=case["case"],
                    course=case["course"],
                    seed=seed,
                    group=case["group"],
                    **paired,
                    y=outcomes,
                    counts=[[runs[a]["entry"][k] for k in data.KEYS] for a in ARMS],
                    evidence=evidence,
                )
            )
    require(
        len(rows) == 50 and len({r["course"] for r in rows}) == 5,
        "Missing external conditions",
    )
    # Individual predictions use only the shared state. Endpoint labels are
    # retained for the subsequent complete-pair counterfactual evaluation.
    forecast = fit.with_predictions(rows, ARMS, fitted)
    new_doc = ev.read(root / "summary.json")
    check(root / "matrix.json", new_doc["matrix_sha256"])
    require(
        new_doc["matrix_sha256"] == doc["matrix_sha256"]
        and snapshot == prefix(new_doc, plan["cases"]),
        "Changed sealed actors",
    )
    return dict(
        source_sha256=sha(Path(__file__)),
        risk_sha256=sha(fit.PATH),
        training_summary_sha256=data.HISTORICAL,
        matrix_sha256=doc["matrix_sha256"],
        prefix_sha256=digest(snapshot),
        actor_sha256={a: digest(v) for a, v in snapshot.items()},
        actors=ACTORS,
        arms=ARMS,
        targets=data.TARGETS,
        actuator_counts=data.KEYS,
        coefficients=fit.COST.tolist(),
        rows=forecast,
        **fit.summarize(forecast, ARMS),
        design="Frozen Pact model. Only unaltered Contact and Fusion with matching history and current plan. Entire first four actors signed independently of later campaign work. Five external routes under five link conditions and two policies.",
        limits="Csend and Clisten not available here. Choices restricted to the observed pair. Full-run installed jumps can be censored by early termination. A strategy score is not a new closed-loop trial or a safety guarantee.",
    )


if __name__ == "__main__":
    result = report()
    if REPORT.exists():
        require(
            ev.read(REPORT) == json.loads(json.dumps(result)),
            "Changed external evidence",
        )
    else:
        write_json(REPORT, result)
    print("active", result["matched"], "fall before action", result["no_plan_falls"])
    print({k: r["course_brier"] for k, r in result["probabilities"].items()})
    print(
        {
            k: (s["counts"], s["outcomes"], s["cost"])
            for k, s in result["policies"].items()
        }
    )
    print(result["contrasts"])
