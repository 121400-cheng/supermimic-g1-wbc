"""Audit matched trajectories and the development-only Harbor estimator on CPU."""

import csv
import io
import json
from collections import Counter
from hashlib import sha256

import numpy as np
from tools import harbor_risk as hr, bridge_review as br, confluence_review as cr
from tools.bridge_review import require

COHORTS = ("counter", "routes", "rest", "novel", "repeat")


def verify_fit(model, archive):
    actual = hr.fit(archive)
    require(hr.header(model).encode() == hr.HEADER.read_bytes(), "Native model drift")
    require(len(model["folds"]) == len(actual["folds"]), "Fold count")
    for a, b in zip(model["folds"], actual["folds"]):
        require(
            a["omit"] == b["omit"]
            and a["n"] == b["n"]
            and np.allclose(
                [a["residual"], *a["weights"]],
                [b["residual"], *b["weights"]],
                rtol=1e-8,
                atol=1e-9,
            ),
            "Leave-route-out fit",
        )
    require(dict(model, folds=[]) == dict(actual, folds=[]), "Model configuration")


def receipt(name):
    doc = hr.read(name)
    spec = doc["protocol"]
    raw = (json.dumps(spec, indent=2, allow_nan=False) + "\n").encode()
    require(
        sha256(raw).hexdigest() == doc["protocol_sha256"] and spec["part"] == name,
        "Protocol mismatch",
    )
    br.verify_sources(spec["sources"])
    arms = br.group(doc["rows"])
    keys = {c + "/" + s for c, s in spec["pairs"]}
    require(
        len(keys) == len(spec["pairs"]) == (201 if name == "replay" else 68)
        and set(arms) == set(spec["arms"])
        and next(iter(arms.values())).keys() == keys,
        "Missing episode",
    )
    require(
        {c["course"] for c in spec["cases"].values()} == set(doc["scenes"]),
        "Missing scene",
    )
    return spec, doc["scenes"], arms


def verify_trace(r, mode):
    pending = r["unresolved"]
    require(
        pending in (0, 1) and r["posted"] == len(r["requests"]) + pending,
        "Unexplained post",
    )
    if pending:
        t = r["terminal_post_tick"]
        require(
            0 < r["ticks"] - t <= 3 and r["events"] and t > r["events"][-1]["tick"],
            "Not terminal",
        )
    # Pulse admits only at +6 ms but can cancel synchronously. Account
    # for every such discarded response before checking the normal path.
    requests, events = [], []
    for i, (q, event) in enumerate(zip(r["requests"], r["events"], strict=True)):
        dt = event["tick"] - q["tick"]
        if dt == 3:
            requests.append(q)
            events.append(event)
        else:
            require(
                i > 0
                and 0 <= dt < 3
                and event["age"] == 2 * dt
                and event["reason"] == q["drop"] == 1
                and q["lead"] == 6,
                "Invalid early cancellation",
            )
    cr.verify_decision(
        dict(r, posted=len(requests), requests=requests, events=events), mode
    )


def check_pair(ref, zero, chosen, why):
    verify_trace(zero, "cfzero")
    verify_trace(chosen, "cfzero" if why == "switch" else "cfbase")
    for r in (ref, chosen):
        require(bool(r["requests"]) == bool(zero["requests"]), "First request")
        if zero["requests"]:
            for k in ("tick", "ack"):
                require(
                    r["requests"][0][k] == zero["requests"][0][k], "Pre-action " + k
                )
        if "preview" in r:
            # cfbase uses 3 ms for its unused shadow calculation. Only
            # the 6 ms reference and the input state are common to all.
            fields = {
                k
                for k in zero["preview"]
                if k.startswith("reference")
                or k in ("cfActive", "cfSignature")
                or (r is chosen and k != "cfLead")
            }
            require(
                all(r["preview"][k] == zero["preview"][k] for k in fields),
                "Unequal projections",
            )
    expected = zero if why == "switch" else ref
    require(
        cr.same(chosen, expected)
        and all(
            chosen[k] == expected[k]
            for k in (
                "wall",
                "pit",
                "ticks",
                "window_rmse",
                "first_rx",
                "after_max",
                "end_x_m",
                "rx_ticks",
            )
        ),
        "Treatment does not reproduce physical trajectory: " + br.key(chosen),
    )


def describe(arms):
    base = arms["base"]
    return {
        arm: dict(
            **{
                m: sum(r[m] for r in d.values())
                for m in ("passed", "clean_pass", "fall", "wall", "stop", "above950")
            },
            **br.compare(base, d),
        )
        for arm, d in arms.items()
    }


def panel(records, model):
    arms = {k: {} for k in ["base", "zero", "guard", "robust", "risk"]}
    reasons = Counter()
    seen = {}
    points = []
    for k, (ref, zero, selected) in records.items():
        why, score, bound = hr.assess(zero, model)
        check_pair(ref, zero, selected, why)
        reasons[why] += 1
        diff = hr.response(ref, zero)
        eligible = (
            bound is not None
            and diff is not None
            and not ref["requests"][0]["drop"]
            and not zero["requests"][0]["drop"]
        )
        if eligible:
            seen.setdefault(k.split("_v")[0], []).append(diff <= bound)
        arms["base"][k] = ref
        arms["zero"][k] = zero
        arms["guard"][k] = zero if cr.guard_choice(zero.get("preview")) else ref
        arms["robust"][k] = zero if why in ("tracking", "switch") else ref
        arms["risk"][k] = selected
        point = dict(
            key=k,
            reason=why,
            gain=score,
            upper_mrad=bound,
            observed_mrad=diff,
            eligible=eligible,
            terminal_posts=sum(r.get("unresolved", 0) for r in (ref, zero, selected)),
        )
        for arm, table in arms.items():
            for m in ("passed", "clean_pass", "fall", "wall", "stop", "above950"):
                point[arm + "_" + m] = int(table[k][m])
        points.append(point)
    covered = [v for group in seen.values() for v in group]
    return dict(
        actions=describe(arms),
        reasons=dict(reasons),
        empirical=dict(
            n=len(covered),
            covered=sum(covered),
            routes=len(seen),
            covered_routes=sum(all(group) for group in seen.values()),
        ),
    ), points


def audit():
    dev = hr.development()
    model = hr.read("model")
    verify_fit(model, dev)
    ps, sc, pair = receipt("paired")
    rs, sc2, trial = receipt("risk")
    ds, sc3, rerun = receipt("replay")
    require(
        ps["cases"] == rs["cases"]
        and ps["pairs"] == rs["pairs"]
        and sc == sc2
        and rs["native"] == ds["native"]
        and ps["native"] == hr.read("forced")["native"],
        "Different experiment settings",
    )
    require(
        set(dev) == set(rerun["hbrisk"]) and not set(dev).intersection(pair["cfbase"]),
        "Development overlap",
    )
    historical = {c["course"] for c in ds["cases"].values()}
    for tag in hr.PANELS:
        doc = cr.read(tag)["protocol"]
        require(
            all(
                ds["cases"][k] == c for k, c in doc["cases"].items() if k in ds["cases"]
            )
            and all(sc3[k] == v for k, v in doc["scenes"].items() if k in sc3),
            "Historical mismatch",
        )
    groups = {name: {} for name in COHORTS}
    for k, (ref, zero, tag) in dev.items():
        groups[tag][k] = (ref, zero, rerun["hbrisk"][k])
    for k, ref in pair["cfbase"].items():
        verify_trace(ref, "cfbase")
        c = ps["cases"][ref["case"]]
        known = c["course"] in historical
        require(
            known == (982041 <= c["seed"] <= 982045)
            and (known or 982031 <= c["seed"] <= 982036)
            and c["flags"][c["flags"].index("--seed") + 1] == str(c["seed"])
            and (not known or sc[c["course"]] == sc3[c["course"]]),
            "Holdout mismatch",
        )
        groups["repeat" if known else "novel"][k] = (
            ref,
            pair["cfzero"][k],
            trial["hbrisk"][k],
        )
    require(
        [len(g) for g in groups.values()] == [56, 48, 97, 48, 20], "Unexpected split"
    )
    scores = {}
    table = []
    for name, records in groups.items():
        scores[name], points = panel(records, model)
        table.extend(dict(panel=name, **v) for v in points)
    # Sensitivity uses the same 201 development pairs only. Never select
    # a budget from the two external panels or the follow-up disturbances.
    sweep = {}
    for limit in (2.0, 3.0, 3.25, 3.5, 4.0):
        candidate = dict(model, limit_mrad=limit)
        sweep[str(limit)] = {}
        for name in hr.PANELS:
            baseline = {k: x for k, (x, _, _) in groups[name].items()}
            alt = {
                k: z if hr.assess(z, candidate)[0] == "switch" else x
                for k, (x, z, _) in groups[name].items()
            }
            v = br.compare(baseline, alt)
            sweep[str(limit)][name] = dict(v, eligible=v["screen"] and v["changed"] > 0)
    scores["development_sweep"] = sweep
    scores["deployment"] = False
    scores["inputs"] = {
        f: br.digest(hr.OUT / (f + ".json"))
        for f in ["forced", "model", "paired", "replay", "risk"]
    }
    return scores, table


def exports():
    scores, table = audit()
    s = io.StringIO()
    writer = csv.DictWriter(s, fieldnames=list(table[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(table)
    return {
        "plan-summary.json": (
            json.dumps(scores, indent=2, allow_nan=False) + "\n"
        ).encode(),
        "plan-scores.csv": s.getvalue().encode(),
    }


if __name__ == "__main__":
    for path, data in exports().items():
        (hr.OUT / path).write_bytes(data)
        print(path, len(data))
