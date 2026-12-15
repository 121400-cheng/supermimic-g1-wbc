"""Calibrate the 0-vs-6 ms tracking penalty with entire geometries left out."""

import json
import math

import numpy as np

from tools import confluence_review as cr, bridge_review as br

OUT = br.ROOT / "review/g1-harbor"
HEADER = br.ROOT / "tools/harbor_plan/bank.hpp"
PANELS = ("counter", "routes", "rest")
FEATURES = "support duty tilt height edge spread holds recent last rms capture wrench delta_rms delta_loss delta_rise".split()
# Physical scales, fixed before fitting. Do not use labels or geometry IDs at inference.
SCALES = [
    0.30,
    0.25,
    0.10,
    15.0,
    60.0,
    4.0,
    4.0,
    2.0,
    4.0,
    10.0,
    0.5,
    0.15,
    1.0,
    2.0,
    10.0,
]


def read(name):
    return json.loads((OUT / (name + ".json")).read_bytes())


def development():
    base = cr.baseline()
    forced = read("forced")
    br.verify_sources(forced["sources"])
    arms = br.group(forced["rows"])
    p = cr.read("rest")["protocol"]
    br.require(
        forced["native"] == p["native"] and forced["scenes"] == p["scenes"],
        "Forced replay inputs",
    )
    guard = br.group(cr.read("guard")["rows"])["cfguard"]
    archive = {}
    for tag in PANELS:
        doc = cr.read(tag)
        a = br.group(doc["rows"])
        z = arms["cfzero"] if tag == "rest" else a["cfzero"]
        br.require(a["cfjoint"].keys() == z.keys(), "Missing forced action")
        ref = a.get("cfbase", base)
        for k, r in z.items():
            br.require(
                k not in archive
                and cr.same(
                    guard[k], r if cr.guard_choice(r.get("preview")) else ref[k]
                ),
                "Guard treatment mismatch " + k,
            )
            baseline = ref[k]
            if baseline["requests"] and "drop" not in baseline["requests"][0]:
                # Bridge's original asynchronous archive logged rejection on read.
                events = baseline["events"]
                reqs = baseline["requests"]
                br.require(
                    len(events) == len(reqs)
                    and all(q["tick"] + 3 == e["tick"] for q, e in zip(reqs, events)),
                    "Baseline read clock",
                )
                baseline = dict(
                    baseline,
                    requests=[dict(q, drop=e["reason"]) for q, e in zip(reqs, events)],
                )
            archive[k] = (baseline, r, tag)
    br.require(
        guard.keys() == archive.keys() and len(archive) == 201, "Development coverage"
    )
    return archive


def vector(d, ack):
    lo, hi, h, recent, last = ack
    a, b = "reference", "alternate"
    v = [
        d[a + "support"],
        d[a + "duty"],
        d[a + "tilt"],
        d[a + "height"],
        1000 * d[a + "edge"],
        hi - lo,
        h,
        recent,
        last,
        d[a + "1rms"],
        d[a + "1capture"],
        d[a + "1wrench"],
        d[b + "1rms"] - d[a + "1rms"],
        d[b + "1delta"] - d[a + "1delta"],
        d[b + "rise"] - d[a + "rise"],
    ]
    return [x / s for x, s in zip(v, SCALES)]


def active(d):
    return bool(d and d["cfActive"] and d["referencevalid"] and d["alternatevalid"])


def response(ref, row):
    if None in (ref["window_rmse"], row["window_rmse"]):
        return None
    return row["window_rmse"] - ref["window_rmse"]


def fit(archive):
    samples = []
    for k, (ref, row, _) in sorted(archive.items()):
        d = row.get("preview")
        y = response(ref, row)
        if (
            active(d)
            and y is not None
            and not row["requests"][0]["drop"]
            and not ref["requests"][0]["drop"]
        ):
            samples.append((k.split("_v")[0], vector(d, row["requests"][0]["ack"]), y))
    group, x, y = map(np.asarray, zip(*samples))
    models = []
    for route in np.unique(group):
        idx = group != route
        # Same total training weight per geometry, ridge only on slopes.
        _, ids, n = np.unique(group[idx], return_inverse=True, return_counts=True)
        w = 1.0 / n[ids]
        u, t = x[idx], np.clip(y[idx], -5.0, 5.0)
        center = np.average(u, axis=0, weights=w)
        z = u - center
        beta = np.linalg.solve((z.T * w) @ z + 8.0 * np.eye(z.shape[1]), (z.T * w) @ t)
        intercept = np.average(t, weights=w) - center @ beta
        err = y[~idx] - (intercept + x[~idx] @ beta)
        models.append(
            dict(
                omit=str(route),
                n=int((~idx).sum()),
                weights=[float(intercept), *beta.tolist()],
                residual=float(np.max(err)),
            )
        )
    br.require(len(models) > 15, "Too few route clusters")
    return dict(
        features=FEATURES,
        scales=SCALES,
        folds=models,
        observations=len(y),
        rank=math.ceil(0.80 * (len(models) + 1)),
        limit_mrad=3.0,
        ambiguity=0.10,
        min_gain=0.40,
        target="Paired 160 ms installed tracking RMSE change (mrad). One upper score per omitted geometry. Empirical diagnostic only.",
    )


def upper(model, d, ack):
    x = [1.0, *vector(d, ack)]
    values = [
        sum(a * b for a, b in zip(x, f["weights"])) + f["residual"]
        for f in model["folds"]
    ]
    return sorted(values)[model["rank"] - 1]


def robust(d, ambiguity=0.1):
    def components(p):
        _, h, y, w, e, pk, loss = (d[p + f] for f in cr.SCENARIOS)
        return (
            h * h,
            0.55 * y * y,
            4 * w * w,
            0.08 * e,
            6 * max(0.0, pk - 0.95) ** 2,
            0.40 * loss * loss,
        )

    costs = []
    for j in range(3):
        delta = [
            a - b
            for a, b in zip(
                components("reference" + str(j)), components("alternate" + str(j))
            )
        ]
        costs.append(sum(delta) - ambiguity * sum(map(abs, delta)))
    return min(costs)


def assess(row, model):
    d = row.get("preview")
    if not active(d):
        return "inactive", None, None
    score = robust(d, model["ambiguity"])
    bound = upper(model, d, row["requests"][0]["ack"])
    if not cr.guard_choice(d):
        why = "prior"
    elif d["referenceduty"] < 0.10:
        why = "support"
    elif score <= model["min_gain"]:
        why = "ambiguity"
    elif bound > model["limit_mrad"]:
        why = "tracking"
    else:
        why = "switch"
    return why, score, bound


def header(model):
    def arr(values):
        return "{" + ",".join(format(x, ".17g") for x in values) + "}"

    rows = ",\n".join(
        "    " + arr([*f["weights"], f["residual"]]) for f in model["folds"]
    )
    return f"""// Generated by python -m tools.harbor_risk. No episode or future signals.
#pragma once
namespace harbor {{
inline constexpr double scales[]={arr(model["scales"])};
inline constexpr double limit={model["limit_mrad"]}, ambiguity={model["ambiguity"]}, margin={model["min_gain"]};
inline constexpr unsigned rank={model["rank"]};
inline constexpr double bank[][{len(FEATURES) + 2}]={{
{rows}
}};
}} // namespace harbor
"""


def train():
    model = fit(development())
    (OUT / "model.json").write_bytes(
        (json.dumps(model, indent=2, allow_nan=False) + "\n").encode()
    )
    HEADER.write_bytes(header(model).encode())
    print(
        model["observations"],
        "paired observations across",
        len(model["folds"]),
        "geometries",
    )


if __name__ == "__main__":
    train()
