"""Causal 200/800 ms forecast from the paired whole-body/link hypotheses.

Fit on historical counterexamples only. Changes in control outcomes and
future labels are never inputs. The learned head is evaluated in shadow.
"""

from pathlib import Path
import argparse
import json
import numpy as np
from tools.confluence_review import OUT, read, group, require, digest, key

OUTPUTS = [
    "stance_Ns",
    "swing_Ns",
    "pair_ms",
    "tilt200_deg",
    "advance800_mm",
    "tilt800_deg",
]
MODES = ("link", "body", "joint")
REGULARIZATION = 0.25


def features(request, d, mode):
    if not d["cfActive"] or not d["referencevalid"]:
        return None
    lo, hi, h, recent, last = request["ack"]
    link = dict(lo=lo, hi=hi, holds=h, recent=recent, last=last)
    x = dict(bus=request["bus"], eta=request["eta"], leg=request["side"])
    body = {
        name: d["reference" + name]
        for name in (
            "height",
            "tilt",
            "edge",
            "duty",
            "support",
            "rise",
            "1clearance",
            "1rms",
            "1capture",
            "1wrench",
            "1work",
            "1peak",
            "1delta",
        )
    }
    if mode == "body":
        return dict(x, **body)
    if mode == "link":
        return dict(x, **link)
    require(mode == "joint", "Unknown probe")
    x.update(link)
    x.update(body)
    for stat in ("clearance", "capture", "wrench", "delta"):
        x["spread_" + stat] = d["reference2" + stat] - d["reference0" + stat]
    x["missed_load"] = (1 - body["support"]) * recent
    x["tilt_range"] = body["tilt"] * (hi - lo)
    return x


def label(row):
    short = row["post"]["200"]
    long = row["post"]["800"]
    side = row["requests"][0]["side"]
    return [
        short["impulse"][1 - side],
        short["impulse"][side],
        short["pair_ms"],
        short["tilt"],
        1000.0 * long["dx"],
        long["tilt"],
    ]


def samples(doc):
    records = group(doc["rows"])["cfbase"]
    return [
        r
        for r in records.values()
        if r.get("post", {}).get("800")
        and features(r["requests"][0], r["preview"], "joint") is not None
    ]


def matrix(rows, mode):
    x = [features(r["requests"][0], r["preview"], mode) for r in rows]
    return (
        list(x[0]),
        np.array([list(v.values()) for v in x], float),
        np.array([label(r) for r in rows], float),
    )


def fit(rows, mode):
    names, x, y = matrix(rows, mode)
    # Equal weight per geometry, including courses with many repeat seeds.
    groups = np.array([r["case"].split("_v")[0] for r in rows])
    w = np.array([1.0 / np.sum(groups == g) for g in groups])
    w /= w.sum()
    mu = w @ x
    scale = np.sqrt(w @ ((x - mu) ** 2))
    scale[scale < 1e-8] = 1.0
    z = np.clip((x - mu) / scale, -4.0, 4.0)
    offset = w @ y
    coef = np.linalg.solve(
        (z.T * w) @ z + np.eye(z.shape[1]) * REGULARIZATION, (z.T * w) @ (y - offset)
    )
    return dict(
        names=names,
        mu=mu.tolist(),
        scale=scale.tolist(),
        offset=offset.tolist(),
        coef=coef.tolist(),
    )


def forecast(model, request, preview, mode):
    f = features(request, preview, mode)
    if f is None:
        return None
    x = np.array([f[k] for k in model["names"]], float)
    require(np.all(np.isfinite(x)), "Bad forecast input")
    z = np.clip((x - model["mu"]) / model["scale"], -4.0, 4.0)
    pred = z @ np.asarray(model["coef"]) + model["offset"]
    pred[:4] = np.maximum(pred[:4], 0.0)
    pred[2] = min(pred[2], 200.0)
    pred[-1] = max(pred[-1], 0.0)
    return pred


def train():
    doc = read("counter")
    rows = samples(doc)
    routes = sorted({r["case"].split("_v")[0] for r in rows})
    return dict(
        training=digest(OUT / "counter.json"),
        source=digest(Path(__file__)),
        samples=len(rows),
        routes=routes,
        models={mode: fit(rows, mode) for mode in MODES},
        outputs=OUTPUTS,
        ridge=REGULARIZATION,
    )


def evaluate(weights):
    doc = read("routes")
    rows = samples(doc)
    routes = sorted({r["case"].split("_v")[0] for r in rows})
    require(not set(routes) & set(weights["routes"]), "Route leakage")
    records = []
    for r in rows:
        guess = {
            mode: forecast(m, r["requests"][0], r["preview"], mode).round(5).tolist()
            for mode, m in weights["models"].items()
        }
        records.append(
            dict(key=key(r), route=r["case"].split("_v")[0], truth=label(r), pred=guess)
        )

    def stats(records):
        return {
            m: dict(
                zip(
                    OUTPUTS,
                    np.mean(
                        [np.abs(np.array(r["pred"][m]) - r["truth"]) for r in records],
                        axis=0,
                    )
                    .round(5)
                    .tolist(),
                )
            )
            for m in MODES
        }

    return dict(
        heldout=digest(OUT / "routes.json"),
        weights=digest(OUT / "joint-model.json"),
        shadow_only=True,
        evaluated=len(rows),
        total=len(group(doc["rows"])["cfbase"]),
        mae=stats(records),
        routes={k: stats([r for r in records if r["route"] == k]) for k in routes},
        records=records,
    )


def check_fit(weights):
    retrained = train()
    for k in retrained:
        if k != "models":
            require(weights[k] == retrained[k], "Changed training protocol")
    for mode in MODES:
        saved = weights["models"][mode]
        for k, v in retrained["models"][mode].items():
            require(
                saved[k] == v
                if k == "names"
                else np.allclose(saved[k], v, atol=1e-8, rtol=1e-9),
                "Changed weights",
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fit", action="store_true")
    parser.add_argument("--verify", action="store_true")
    a = parser.parse_args()

    def write(name, d):
        (OUT / (name + ".json")).write_bytes(
            (json.dumps(d, indent=2, allow_nan=False) + "\n").encode()
        )

    if a.fit:
        require(not a.verify, "Verification is read only")
        write("joint-model", train())
        print(digest(OUT / "joint-model.json"))
        return
    weights = read("joint-model")
    check_fit(weights)
    scores = evaluate(weights)
    if a.verify:
        require(scores == read("joint-predictions"), "Changed scores")
    else:
        write("joint-predictions", scores)
    print(scores["evaluated"], scores["mae"])


if __name__ == "__main__":
    main()
