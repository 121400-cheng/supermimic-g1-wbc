"""Score the frozen risk model and audit actual first-plan choices on new Pact routes."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from tools import eval_pact as ev, pact_risk as fit
from tools.servo_stress import require
from tools.step_data import check, sha
from tools.train_step import write_json

REPORT = ev.REVIEW / "risk_external.json"
ARMS = ("contact", "cautious", "fusion", "pact")
LINKS = (("contact", "cautious"), ("fusion", "pact"))
SAFE = ("cautious", "pact")
COEFFICIENT = 0.00075


def baseline(row, action):
    """Restore the unmodified candidate recorded before any later choice overwrote tr.fore."""
    rise = action["ref_rise"]
    return [
        float(row["refFore"]),
        *action["x"][1:8],
        action["initialZ"],
        float(row["refExt"]),
        float(row["refRoll"]),
        float(row["refPitch"]),
        rise,
        rise,
    ]


def score(row, action, arm, table, h):
    safe = arm in SAFE
    validate = (
        int(row["riskOn"]) == int(safe)
        and int(row["wrenchOn"]) == 1
        and int(row["ordinal"]) == 1
        and int(row["skip"]) == 0
        and int(row["search"]) == 2
    )
    require(validate, "Unexpected first-plan risk mode")
    count = int(row["penalized"])
    charge = float(row["riskCharge"])
    require(
        0 <= count <= action["feasible"]
        and 0.0 <= charge <= 1.0
        and (not charge or count > 0)
        and (safe or not (count or charge)),
        "Bad charge telemetry",
    )
    ref = baseline(row, action)
    chosen = action["x"]
    require(
        action["feasible"] > 0 and ref[-1] > 0 and np.isfinite(ref).all(),
        "Missing candidate",
    )
    fore_error = None
    rounded_error = None
    # tr.fore is a float32 in millimetres.  Diagnostic text renders ten
    # significant digits. The other coordinates are logged as doubles.
    if not action["variant"]:
        fore_error = abs(chosen[0] - ref[0])
        rounded_error = abs(chosen[0] - float(np.float32(ref[0])))
        require(
            fore_error < 3.0e-6
            and rounded_error < 3.0e-6
            and np.allclose(chosen[8:], ref[8:], rtol=0, atol=1.0e-5),
            "Base query corrupted",
        )
    qb, q = fit.estimate(table, np.array([ref, chosen]), h)
    inferred = float(fit.penalty(q, qb))
    error = abs(charge - (inferred if safe else 0.0))
    require(error <= 1.0e-6, "Different online penalty")
    return dict(
        reference=ref,
        pred_base=qb.tolist(),
        pred=q.tolist(),
        potential_penalty=inferred,
        penalized=count,
        charge=charge,
        cost_m2=COEFFICIENT * charge,
        abs_error=error,
        fore_mm_error=fore_error,
        rounded_fore_mm_error=rounded_error,
    )


def record(row, arm, root, table, h):
    action = fit.initial(row, root)
    no_action = action is None
    first = None if no_action else action["tick"]
    check(root / row["diag"], row["diag_sha256"])
    reports = {}
    later = 0
    with (root / row["diag"]).open("r", encoding="ascii", newline="") as fp:
        values = csv.reader(fp)
        keys = next(values)
        tick, risk, count, charge, stage, elapsed = [
            keys.index(k)
            for k in ("tick", "riskOn", "penalized", "riskCharge", "stage", "elapsed")
        ]
        i = -1
        for i, d in enumerate(values):
            require(int(d[tick]) == i, "Clock skew")
            if arm not in SAFE or (first is not None and i > first):
                require(
                    d[count] == "0" and float(d[charge]) == 0.0 and d[risk] == "0",
                    "Risk applied outside first action",
                )
            if first == i:
                reports = score(dict(zip(keys, d, strict=True)), action, arm, table, h)
            if (
                first is not None
                and i > first
                and int(d[stage])
                and float(d[elapsed]) == 0
            ):
                later += 1
        require(
            i + 1 == row["ticks"] and bool(reports) == (not no_action),
            "Incomplete action record",
        )
    if no_action:
        return None
    return dict(
        **action,
        **reports,
        collision_known=not action["already"] and action["observed_ms"] == 220,
        later=later,
    )


def decision(old, new):
    """Both arms use the same first-plan alternatives. Only the penalty differs."""
    require(
        all(
            old[k] == new[k]
            for k in (
                "tick",
                "foot",
                "eta",
                "prefix",
                "reference",
                "feasible",
                "tested",
            )
        ),
        "Changed decision prefix",
    )
    delta = old["potential_penalty"] - new["potential_penalty"]
    # The native comparison requires an improvement greater than 1e-10.
    # Account for roundoff in the diagnostic float and all accepted comparisons.
    require(
        delta >= -(old["feasible"] * 1.0e-10 / COEFFICIENT + 2.0e-6),
        "Higher penalty selected",
    )
    changed = old["variant"] != new["variant"]
    if not changed:
        require(old["x"] == new["x"], "Same variant with changed inputs")
    return dict(
        changed=changed,
        old_variant=old["variant"],
        new_variant=new["variant"],
        difference_m2=COEFFICIENT * delta,
        delta_clearance_mm=new["x"][8] - old["x"][8],
        delta_fore_mm=new["x"][0] - old["x"][0],
        old_penalty=old["potential_penalty"],
        new_penalty=new["potential_penalty"],
        changes=[b - a for a, b in zip(old["y"], new["y"], strict=True)],
        collision_known=old["collision_known"] and new["collision_known"],
    )


def stats(rows, arm, constant):
    scores = {}
    active = [r for r in rows if r["arms"][arm] is not None]
    actions = [r["arms"][arm] for r in active]
    for j, target in enumerate(fit.TARGETS):
        valid = [r for r in active if j != 2 or r["arms"][arm]["collision_known"]]
        if not valid:
            continue
        routes = np.array([r["course"] for r in valid])

        def get(field):
            return np.array([r["arms"][arm][field][j] for r in valid])

        y, p, b = get("y"), get("pred"), get("pred_base")

        def course_equal(pred):
            error = (pred - y) ** 2
            return float(
                np.mean([error[routes == key].mean() for key in sorted(set(routes))])
            )

        scores[target] = dict(
            n=len(valid),
            courses=len(set(routes)),
            events=int(y.sum()),
            observed=float(y.mean()),
            predicted=float(p.mean()),
            auc=fit.auc(y, p),
            course_brier=course_equal(p),
            course_constant=course_equal(constant[j]),
            course_copy_base=course_equal(b),
        )
    tested = [a for a in actions if a["fore_mm_error"] is not None]
    return dict(
        episodes=len(rows),
        matched=len(actions),
        no_action=len(rows) - len(active),
        no_action_falls=sum(
            int(r["evidence"][arm]["fall"]) for r in rows if r["arms"][arm] is None
        ),
        scores=scores,
        later_actions=sum(a["later"] for a in actions),
        penalized_alternatives=sum(a["penalized"] for a in actions),
        with_penalty=sum(a["penalized"] > 0 for a in actions),
        selected_penalty=sum(a["charge"] > 0 for a in actions),
        first_choice_altered_geometry=sum(a["variant"] != 0 for a in actions),
        outside_training_variants=sum(a["variant"] >= 4 for a in actions),
        peak_charge_error=max((a["abs_error"] for a in actions), default=None),
        n_original=len(tested),
        peak_fore_mm_error=max((a["fore_mm_error"] for a in tested), default=None),
        peak_rounded_error_mm=max(
            (a["rounded_fore_mm_error"] for a in tested), default=None
        ),
    )


def decompose(actions):
    """Break down the penalty the displaced winner would incur, not the nominal objective."""
    if not actions:
        return None
    component = np.array(
        [
            np.maximum(np.array(a["pred"]) - a["pred_base"], 0.0) * fit.PENALTY
            for a in actions
        ]
    )
    require(
        np.allclose(
            component.sum(axis=1),
            [a["potential_penalty"] for a in actions],
            rtol=0,
            atol=1.0e-12,
        ),
        "Penalty mismatch",
    )
    total = component.sum()
    return dict(
        n=len(actions),
        sum=float(total),
        terms={
            label: dict(
                total=float(component[:, j].sum()),
                share=float(component[:, j].sum() / total) if total else None,
                largest=int(
                    np.sum(
                        component[:, j]
                        > np.max(np.delete(component, j, axis=1), axis=1)
                    )
                ),
            )
            for j, label in enumerate((*fit.TARGETS, "coverage"))
        },
    )


def summarize_decisions(rows, key):
    all_records = [r["comparisons"][key] for r in rows if key in r["comparisons"]]
    edited = [a for a in all_records if a["changed"]]
    plain = next(a for a, b in LINKS if b == key)
    displaced = [
        r["arms"][plain] for r in rows if r["comparisons"].get(key, {}).get("changed")
    ]
    changes = {}
    for j, target in enumerate(fit.TARGETS):
        valid = [a for a in edited if j != 2 or a["collision_known"]]
        changes[target] = dict(
            n=len(valid),
            added=sum(a["changes"][j] > 0 for a in valid),
            prevented=sum(a["changes"][j] < 0 for a in valid),
        )
    return dict(
        n=len(all_records),
        changed=len(edited),
        returned_to_base=sum(a["new_variant"] == 0 for a in edited),
        displaced_penalty=decompose(displaced),
        reduced_cost=sum(a["difference_m2"] > 1.0e-10 for a in edited),
        changes=changes,
    )


def validate_main(checkpoint, row, first):
    require(
        all(
            checkpoint[k] == row[k]
            for k in (
                "actor",
                "case",
                "ticks",
                "passed",
                "fall",
                "csv_sha256",
                "pose_sha256",
                "diag_sha256",
            )
        )
        and checkpoint["first_ms"] == (2 * first["tick"] if first else None),
        "Main report mismatch",
    )


def report():
    root = ev.ROOT
    summary = sha(root / "summary.json")
    data = ev.read(root / "summary.json")
    check(root / "matrix.json", data["matrix_sha256"])
    protocol = ev.read(root / "matrix.json")["protocol"]
    require(
        data["complete"]
        and data["actors"] == ev.ACTORS
        and len(data["episodes"]) == 800
        and protocol["cases"] == ev.matrix()
        and protocol["arms"] == list(ev.ARMS)
        and protocol["strata_sha256"] == fit.SUMMARY,
        "Incomplete matrix",
    )
    main = ev.read(ev.REVIEW / "contact.json")
    require(
        main["matrix_sha256"] == data["matrix_sha256"]
        and main["summary_sha256"] == summary,
        "Stale contact report",
    )
    source = ev.read(fit.REPORT)
    check(Path(fit.__file__), source["source_sha256"])
    check(fit.HEADER, source["header_sha256"])
    check(fit.HEADER, protocol["sources"][fit.HEADER.as_posix()])
    check(fit.ROOT / "summary.json", source["summary_sha256"])
    h = source["h"]
    train = source["pairs"]
    require(fit.header(train, h) == fit.HEADER.read_bytes(), "Unmatched frozen kernel")
    check(
        Path("tools/pact_rt/evaluate.inc"),
        protocol["sources"]["tools/pact_rt/evaluate.inc"],
    )
    require(
        "objective+=.00075*charge;" in Path("tools/pact_rt/evaluate.inc").read_text(),
        "Different cost coefficient",
    )
    known = {p["course"] for p in train}
    fitted = fit.table(train)
    index = {(r["actor"], r["case"]): r for r in data["episodes"]}
    control = {
        (r["case"], r["seed"]): r["arms"]
        for r in main["rows"]
        if r["group"] in ev.GROUPS
    }
    require(len(index) == 800 and len(control) == 50, "Missing cases")
    result = []
    for case in protocol["cases"]:
        if case["group"] not in ev.GROUPS:
            continue
        require(case["course"] not in known, "Historical course")
        name = case["case"]
        for seed in ev.SEEDS:
            actions = {}
            evidence = {}
            for arm in ARMS:
                row = index[arm + "_" + seed, name]
                require(all(row[k] == v for k, v in case.items()), "Wrong plan")
                actions[arm] = record(row, arm, root, fitted, h)
                validate_main(control[name, seed][arm], row, actions[arm])
                evidence[arm] = {
                    k: row[k] for k in ("fall", "passed", "csv_sha256", "pose_sha256")
                }
            tests = {}
            for base, safe in LINKS:
                a, b = actions[base], actions[safe]
                require(bool(a) == bool(b), "Asymmetric start")
                if a:
                    tests[safe] = decision(a, b)
                if not a or not tests[safe]["changed"]:
                    require(
                        evidence[base] == evidence[safe],
                        "Drift despite unchanged first choice",
                    )
            result.append(
                dict(
                    case=name,
                    course=case["course"],
                    seed=seed,
                    group=case["group"],
                    arms=actions,
                    evidence=evidence,
                    comparisons=tests,
                )
            )
    require(
        len(result) == 50 and len({r["course"] for r in result}) == 5,
        "Missing new conditions",
    )
    arms = {a: stats(result, a, fit.constant(fitted)) for a in ARMS}
    for arm, info in arms.items():
        events = [r["evidence"][arm] for r in result]
        totals = dict(
            n=len(events),
            fall=sum(int(x["fall"]) for x in events),
            passed=sum(int(x["passed"]) for x in events),
        )
        require(
            all(main["stats"]["gaps"]["arms"][arm][k] == v for k, v in totals.items()),
            "Main score mismatch",
        )
        info["totals"] = totals
    check(root / "summary.json", summary)
    check(root / "matrix.json", data["matrix_sha256"])
    return dict(
        source_sha256=sha(Path(__file__)),
        summary_sha256=summary,
        matrix_sha256=data["matrix_sha256"],
        risk_sha256=sha(fit.REPORT),
        header_sha256=source["header_sha256"],
        training_sha256=source["summary_sha256"],
        contact_source_sha256=main["source_sha256"],
        coefficient=COEFFICIENT,
        arms=arms,
        comparisons={safe: summarize_decisions(result, safe) for _, safe in LINKS},
        rows=result,
        design="Paired Contact to Cautious and Fusion to Pact. All five unseen routes, five links, two policies. Raw diagnostic reference inputs and first accepted candidate. Censored or ongoing wall labels masked separately. Constant baseline fixed on historical data.",
        limits="Selected candidates only. Rejected objective values not logged. Candidate charges are one-sided regularizers. The first-action state scores are independent of outcome labels. Arms share prefixes, and full-run failures also depend on later events.",
    )


if __name__ == "__main__":
    report_data = report()
    write_json(REPORT, report_data)
    for name, row in report_data["arms"].items():
        print(name, {k: v for k, v in row.items() if k != "scores"})
    print(report_data["comparisons"])
