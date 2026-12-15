"""Shadow whole-trajectory mixture for two-foot load, release and touchdown."""

from __future__ import annotations
import argparse
from collections import Counter
from pathlib import Path
import json

import numpy as np

from tools import pulse_contact_data as raw
from tools.pulse_contact_data import check, HISTORY

OUT = Path("review/g1-pulse/contact.json")
BW = 33.341142 * 9.81
DT = 0.002
# Feature order in raw.FEATURES. All scales are fixed before route validation.
SCALE = np.array(
    [
        18.0,
        0.28,
        16.0,
        0.025,
        2.0,
        0.18,
        65.0,
        0.4,
        0.23,
        0.4,
        0.1,
        0.4,
        12.0,
        20.0,
        0.017,
        18.0,
        6.0,
    ]
)
WIDTHS = (0.12, 0.20, 0.35, 0.6, 1.0)
METHODS = ("single", "equal", "handover", "prior", "mixture")


def stable(load):
    """Pact bearing. A hit at this sample and five positive samples of the last seven."""
    high = load > 60.0
    windows = np.lib.stride_tricks.sliding_window_view(high, 7, axis=1)
    return high[:, HISTORY:] & (windows[:, 1:].sum(axis=-1) >= 5)


def first(mask):
    """Return the zero-based start of a five-tick run, or the horizon as sentinel."""
    on = np.lib.stride_tricks.sliding_window_view(mask, 5, axis=1).all(axis=2)
    return np.where(on.any(axis=1), np.argmax(on, axis=1), mask.shape[1])


def events(full):
    """Labels only. Preloaded feet require a genuine new rising edge."""
    n, total, _ = full.shape
    end = total - HISTORY
    on = full >= 40.0
    r = on[:, HISTORY - 1 :, 0]
    starts = (
        np.lib.stride_tricks.sliding_window_view(r[:, 1:], 5, axis=1).all(axis=2)
        & ~r[:, :-5]
    )
    touch = np.where(starts.any(axis=1), np.argmax(starts, axis=1), end)
    # Unloading is a new falling edge. Already-low at the boundary does not count.
    c = on[:, HISTORY - 1 :, 1]
    falls = (
        np.lib.stride_tricks.sliding_window_view(~c[:, 1:], 5, axis=1).all(axis=2)
        & c[:, :-5]
    )
    release = np.where(falls.any(axis=1), np.argmax(falls, axis=1), end)
    # Count all impulses in a fixed, fully observable event-start risk set.
    valid = touch <= end - 10
    impulse = np.lib.stride_tricks.sliding_window_view(
        full[:, HISTORY:, 0], 10, axis=1
    ).sum(axis=-1)
    j = np.where(valid, DT * impulse[np.arange(n), np.minimum(touch, end - 10)], 0.0)
    peak = DT * impulse.max(axis=1)
    # A proper transfer requires the alerted foot alone for at least 10 ms.
    transfer = first(r[:, 1:] & ~c[:, 1:])
    times = np.arange(10, end + 1, 10)
    # Use the confirmation clock for CDFs. Each horizon includes its last post-step sample.
    cdf = np.stack(
        [(t[:, None] + 5 <= times) for t in (touch, release, transfer)], axis=-1
    )
    pair = (~r[:, 0]) & c[:, 0] & (touch < end) & (release < end)
    # Positive slack is overlap of the first load and first release clocks. A later
    # release after a rebound must not be interpreted as continuous double support.
    gap = np.where(pair, 2.0 * (release - touch), 0.0)
    return dict(
        cdf=cdf.astype(float),
        impact=np.c_[valid, j, peak],
        shift=np.c_[pair, gap, pair & (gap > 0)],
        eligible=np.c_[~r[:, 0], c[:, 0], ~r[:, 0] & c[:, 0]],
    )


def labels(full):
    """A joint sample path of post-step upward normal loads, selected side first."""
    a = np.asarray(full, float)
    check(
        a.ndim == 3
        and a.shape[2] == 2
        and (a.shape[1] - HISTORY) % 10 == 0
        and a.shape[1] >= HISTORY + 10
        and np.isfinite(a).all()
        and np.all(a >= 0),
        "Invalid force path",
    )
    y = a[:, HISTORY:]
    q = stable(a)
    mode = 2 * q[:, :, 0].astype(int) + q[:, :, 1].astype(int)
    state = np.eye(4)[mode]
    # Joint contribution E[F_i 1_{mode=m}], including subthreshold loads and ramp-up
    # even where the corresponding foot is not yet classified as bearing.
    by_mode = (
        (state[..., None] * y[:, :, None, :]).reshape(len(y), -1, 10, 4, 2).mean(axis=2)
    )
    share = np.where(mode == 3, y[..., 0] / np.maximum(1.0e-12, y.sum(axis=-1)), 0.0)
    fs = y.reshape(len(y), -1, 10, 2).mean(axis=2)
    e = events(a)
    return dict(mode=state, force=fs, by_mode=by_mode, double_share=share, **e)


def analytic(query, n, method):
    """Transparent quasi-static comparators in physical units."""
    check(method in METHODS[:3], "Not an analytic comparator")
    t = np.arange(-HISTORY + 1, n + 1) * 2.0
    eta = query[:, 0, None]
    share = np.zeros((len(query), len(t)))
    if method == "equal":
        share[:] = 0.5
    if method == "handover":
        # ETA is a predicted obstacle encounter. Treating it as touchdown is a proxy.
        u = np.clip((t[None, :] - eta) / 60.0, 0.0, 1.0)
        share = u * u * (3.0 - 2.0 * u)
    return labels(BW * np.stack((share, 1.0 - share), axis=-1))


def distance(q, x):
    check(
        x.ndim == q.ndim == 2
        and x.shape[1] == q.shape[1] == len(SCALE)
        and np.isfinite(x).all()
        and np.isfinite(q).all(),
        "Input shape or finite check",
    )
    d = np.zeros((len(q), len(x)))
    for i, scale in enumerate(SCALE):
        d += np.clip((q[:, None, i] - x[None, :, i]) / scale, -3.0, 3.0) ** 2
    return d / len(SCALE)


def priors(paths):
    """Equal mass per route, then per (link, policy seed), then per action path."""
    keys = [(r["course"], r["group"], r["seed"]) for r in paths]
    variants = Counter(keys)
    groups = Counter(k[0] for k in variants)
    return np.array([1.0 / (groups[k[0]] * variants[k]) for k in keys])


def posterior(d, mass, h):
    check(
        d.shape[1] == len(mass) > 0 and np.all(mass > 0) and h > 0,
        "Missing history or bandwidth",
    )
    w = mass * np.exp(-0.5 * (d - d.min(axis=1, keepdims=True)) / (h * h))
    return w / w.sum(axis=1, keepdims=True)


def pool(weights, bank):
    """Mix complete paths with one set of weights. Never select a label at query time."""
    p = {
        k: (weights @ a.reshape(len(a), -1)).reshape(len(weights), *a.shape[1:])
        for k, a in bank.items()
        if k != "eligible"
    }
    check(
        np.allclose(p["mode"].sum(axis=-1), 1.0, rtol=0, atol=1.0e-10)
        and np.allclose(p["by_mode"].sum(axis=2), p["force"], rtol=0, atol=1.0e-9),
        "Probability or load conservation",
    )
    return p


def subset(d, ix):
    return {k: v[ix] for k, v in d.items()}


def fit_loss(y, p):
    # Proper losses on four support modes, body-weight normalized force and event CDFs.
    return (
        np.mean(np.sum((p["mode"] - y["mode"]) ** 2, axis=2))
        + np.mean(((p["force"] - y["force"]) / BW) ** 2)
        + np.mean((p["cdf"] - y["cdf"]) ** 2)
    )


class Library:
    """Train only on historical routes. A query is a batch of numeric planning snapshots."""

    def __init__(self, paths, x, bank):
        self.courses = sorted({r["course"] for r in paths})
        check(
            len(self.courses) >= 2 and len(paths) == len(x) == len(bank["force"]),
            "Incomplete library",
        )
        self.x = x
        self.bank = bank
        self.prior = priors(paths)
        courses = np.array([r["course"] for r in paths])
        losses = []
        for route in self.courses:
            v = courses == route
            d = distance(x[v], x[~v])
            train = subset(bank, ~v)
            valid = subset(bank, v)
            losses.append(
                [
                    fit_loss(valid, pool(posterior(d, self.prior[~v], h), train))
                    for h in WIDTHS
                ]
            )
        self.curve = np.mean(losses, axis=0)
        self.h = WIDTHS[np.argmin(self.curve)]

    def predict(self, query, h=None):
        a = np.atleast_2d(np.asarray(query, float))
        return pool(
            posterior(distance(a, self.x), self.prior, self.h if h is None else h),
            self.bank,
        )


def summarize(a):
    return float(np.mean(a)) if np.size(a) else None


def fraction(y):
    return np.sum(y["force"], axis=1) * 0.020


def duty(y):
    # Legacy solver's 50 knots are at 4..200 ms, post-step indices 1,3,...99.
    return y["mode"][:, 1:100:2, 1::2].sum(axis=2).mean(axis=1)


def evaluate(y, p):
    obs = fraction(y)
    pred = fraction(p)
    error = abs(pred - obs)
    hit = y["impact"][:, 0] > 0
    prob = p["impact"][:, 0]
    qualified = hit & (prob > 1e-12)
    total = obs.sum(axis=1)
    valid = total > 0

    def share(a):
        return a[:, 0] / np.maximum(1e-12, a.sum(axis=1))

    cdf = (y["cdf"] - p["cdf"]) ** 2
    conditional = holdout_double(y, p)
    return dict(
        mode_brier=summarize(np.sum((y["mode"] - p["mode"]) ** 2, axis=2)),
        double_brier=summarize((p["mode"][:, :, 3] - y["mode"][:, :, 3]) ** 2),
        double_duty_mae=summarize(
            abs((p["mode"][:, :, 3] - y["mode"][:, :, 3]).mean(axis=1))
        ),
        other_duty_mae_200=summarize(abs(duty(p) - duty(y))),
        force_mae_N=summarize(abs(p["force"] - y["force"])),
        foot_impulse_mae_Ns=summarize(error),
        own_impulse_mae_Ns=summarize(error[:, 0]),
        other_impulse_mae_Ns=summarize(error[:, 1]),
        total_impulse_mae_Ns=summarize(abs(total - pred.sum(axis=1))),
        own_fraction_mae=summarize(abs(share(obs) - share(pred))[valid]),
        touch_brier=summarize(cdf[:, -1, 0]),
        release_brier=summarize(cdf[:, -1, 1]),
        transfer_brier=summarize(cdf[:, -1, 2]),
        # Descriptive only. At-risk membership is a label, never passed into predict().
        eligible_integrated_brier=[
            summarize(cdf[y["eligible"][:, k], :, k]) for k in range(3)
        ],
        impact20_mae_Ns=summarize(abs(p["impact"][:, 1] - y["impact"][:, 1])),
        impact20_rmse_Ns=float(
            np.sqrt(np.mean((p["impact"][:, 1] - y["impact"][:, 1]) ** 2))
        ),
        conditional_predictions=int(qualified.sum()),
        conditional20_mae_Ns=summarize(
            abs(p["impact"][qualified, 1] / prob[qualified] - y["impact"][qualified, 1])
        ),
        max20_mae_Ns=summarize(abs(p["impact"][:, 2] - y["impact"][:, 2])),
        **conditional,
    )


def holdout_double(y, p):
    """Score proposed double-support split only after predictions have been made."""
    observed = y["mode"][:, :, 3] > 0
    pr = p["mode"][:, :, 3]
    conditional = observed & (pr > 1.0e-12)
    predicted = pr >= 0.50
    both = (y["shift"][:, 0] > 0) & (p["shift"][:, 0] > 1.0e-12)
    return dict(
        double_mode_impulse_mae_Ns=summarize(
            0.020 * abs((y["by_mode"][:, :, 3] - p["by_mode"][:, :, 3]).sum(axis=1))
        ),
        double_observed_ticks=int(observed.sum()),
        double_covered_ticks=int(conditional.sum()),
        double_true_positive=int((observed & predicted).sum()),
        double_false_positive=int((~observed & predicted).sum()),
        double_false_negative=int((observed & ~predicted).sum()),
        equal_split_same_ticks_mae=summarize(
            abs(0.50 - y["double_share"][conditional])
        ),
        double_split_mae=summarize(
            abs(
                p["double_share"][conditional] / pr[conditional]
                - y["double_share"][conditional]
            )
        ),
        paired_overlap_brier=summarize((y["shift"][:, 2] - p["shift"][:, 2]) ** 2),
        release_minus_touch_n=int(both.sum()),
        release_minus_touch_mae_ms=summarize(
            abs(p["shift"][both, 1] / p["shift"][both, 0] - y["shift"][both, 1])
        ),
    )


def summary(paths, y, pred, ix):
    which = np.flatnonzero(ix)
    if not len(which):
        return dict(n=0)
    obs = subset(y, ix)
    scores = {k: evaluate(obs, subset(v, ix)) for k, v in pred.items()}
    d = np.array([paths[i]["duty"] for i in which])
    labels = duty(obs)
    # Pact shadowForce is in N and is deliberately not used as a duty baseline.
    if all(v is not None for v in d):
        scores["accord_release"] = {"other_duty_mae_200": summarize(abs(labels - d))}
    seq = np.arange(len(which))
    offset = np.array([int(np.floor(paths[i]["eta"] * 0.5 + 0.5)) - 1 for i in which])

    def at_eta(s):
        return s["mode"][seq, offset, 1::2].sum(axis=1)

    expected = at_eta(obs)
    for k, v in pred.items():
        scores[k]["eta_other_brier"] = summarize(
            (at_eta(subset(v, ix)) - expected) ** 2
        )
    scores["anchor_support"] = {
        "eta_other_brier": summarize(
            (np.array([paths[i]["load"] for i in which]) - expected) ** 2
        )
    }
    return dict(
        n=len(which),
        true_duty_200=summarize(labels),
        mode_fractions=obs["mode"].mean(axis=(0, 1)).tolist(),
        new_touch_release_transfer=obs["cdf"][:, -1].sum(axis=0).astype(int).tolist(),
        eligible=obs["eligible"].sum(axis=0).astype(int).tolist(),
        impact20_events=int(obs["impact"][:, 0].sum()),
        class_impulse_Ns=(0.020 * obs["by_mode"].sum(axis=1).mean(axis=0)).tolist(),
        paired=int(obs["shift"][:, 0].sum()),
        overlap=int(obs["shift"][:, 2].sum()),
        paired_zero_gap_mae_ms=summarize(abs(obs["shift"][obs["shift"][:, 0] > 0, 1])),
        impact20_mean_Ns=summarize(obs["impact"][obs["impact"][:, 0] > 0, 1]),
        zero_load=int((fraction(obs).sum(axis=1) == 0).sum()),
        scores=scores,
    )


def take(dataset, n):
    m, x, f = dataset
    ix = np.array([p["valid"] >= n for p in m["plans"]])
    rows = [
        {**m["rows"][p["i"]], **p, "eta": state[0], "load": state[1]}
        for p, keep, state in zip(m["plans"], ix, x, strict=True)
        if keep
    ]
    return rows, x[ix], labels(f[ix, : HISTORY + n])


def ledger(dataset, n):
    m = dataset[0]
    groups = {}
    for key in ("all", "gap", "regression", "nongap"):
        ix = {
            i
            for i, r in enumerate(m["rows"])
            if key == "all"
            or r["group"] == key
            or (key == "gap" and r["group"] in raw.LINKS)
        }
        if not ix:
            continue
        censored = [
            dict(
                actor=m["rows"][r["i"]]["arm"] + "_" + m["rows"][r["i"]]["seed"],
                case=m["rows"][r["i"]]["case"],
                tick=r["t"],
                available_ms=r["valid"] * 2,
                fall=m["rows"][r["i"]]["fall"],
            )
            for r in m["plans"]
            if r["i"] in ix and r["valid"] < n
        ]
        groups[key] = dict(
            trials=len(ix),
            no_plan=sum(not m["rows"][i]["plans"] for i in ix),
            plans=sum(m["rows"][i]["plans"] for i in ix),
            censored=len(censored),
        )
        if key == "all":
            groups[key]["missing"] = censored
    return groups


def nested(paths, x, y):
    routes = np.array([r["course"] for r in paths])
    out = {
        k: {j: np.empty_like(v) for j, v in y.items() if j != "eligible"}
        for k in ("prior", "mixture")
    }
    folds = {}
    for route in sorted(set(routes)):
        ix = routes == route
        model = Library(
            [p for p, train in zip(paths, ~ix, strict=True) if train],
            x[~ix],
            subset(y, ~ix),
        )
        check(route not in model.courses, "Nested leakage")
        for tag, h in (("prior", np.inf), ("mixture", model.h)):
            for j, v in model.predict(x[ix], h).items():
                out[tag][j][ix] = v
        folds[str(route)] = dict(h=model.h, n=int(ix.sum()), train=model.courses)
    return folds, out


def compact_routes(rows, y, pred, scope):
    output = {}
    for route in sorted({r["course"] for i, r in enumerate(rows) if scope[i]}):
        sub = scope & np.array([r["course"] == route for r in rows])
        output[route] = summary(rows, y, pred, sub)
    return output


def stability(routes):
    """Aggregate paired errors at the route level to avoid counting cloned prefixes as evidence."""
    out = {}
    for key, control in (
        ("other_duty_mae_200", "accord_release"),
        ("eta_other_brier", "anchor_support"),
        ("double_mode_impulse_mae_Ns", "prior"),
        ("mode_brier", "prior"),
        ("foot_impulse_mae_Ns", "prior"),
        ("release_brier", "prior"),
        ("transfer_brier", "prior"),
        ("impact20_mae_Ns", "prior"),
        ("paired_overlap_brier", "prior"),
    ):
        d = np.array(
            [
                v["scores"]["mixture"][key] - v["scores"][control][key]
                for v in routes.values()
            ]
        )
        leave = (d.sum() - d) / (len(d) - 1)
        out[key] = dict(
            control=control,
            improved=int((d < 0).sum()),
            routes=len(d),
            mean_delta=float(d.mean()),
            leave_one_out_range=[float(leave.min()), float(leave.max())],
        )
    return out


def study(old, new, n):
    a, x, y = take(old, n)
    b, q, z = take(new, n)
    prior = {r["course"] for r in old[0]["rows"]}
    later = {r["course"] for r in new[0]["rows"]}
    check(
        len(prior) == 5 and len(later) == 16 and prior.isdisjoint(later),
        "Overlapping routes",
    )
    folds, cross = nested(a, x, y)
    library = Library(a, x, y)
    pred = {"mixture": library.predict(q), "prior": library.predict(q, np.inf)}
    for method in METHODS[:3]:
        cross[method] = analytic(x, n, method)
        pred[method] = analytic(q, n, method)
    newroutes = np.array([r["group"] in raw.LINKS for r in b])
    first = np.array([r["ordinal"] == 1 for r in b])
    scopes = dict(
        all=np.ones(len(b), bool),
        new=newroutes,
        first=newroutes & first,
        later=newroutes & ~first,
    )
    # Restrict the main new-route population to alarms on actual gap trials.
    reg = np.array([r["group"] == "regression" for r in b])
    scopes.update(regression=reg, nongap=~(newroutes | reg))
    external = {k: summary(b, z, pred, v) for k, v in scopes.items()}
    arms = {}
    for arm in sorted({r["arm"] for r in b}):
        sel = newroutes & first & np.array([r["arm"] == arm for r in b])
        arms[arm] = summary(b, z, pred, sel)
    routes = compact_routes(b, z, pred, newroutes)
    return dict(
        pact=ledger(old, n),
        accord=ledger(new, n),
        folds=folds,
        training_routes=library.courses,
        h=library.h,
        loss_curve=library.curve.tolist(),
        pact_crossfit=summary(a, y, cross, np.ones(len(a), bool)),
        pact_routes=compact_routes(a, y, cross, np.ones(len(a), bool)),
        external=external,
        new_routes=routes,
        route_sensitivity=stability(routes),
        new_first_by_arm=arms,
        accord_reference=validate_reference(b, z, newroutes & first)
        if n == 100
        else None,
    )


def validate_reference(rows, z, select):
    """Reconcile all four recorded Accord transitions with the original native audit."""
    src = Path("review/g1-accord/transition.json")
    d = json.loads(src.read_bytes())
    check(d["summary_sha256"] == raw.SIGN["accord"], "Reference ledger mismatch")
    actual = {
        (r["case"], r["seed"], r["arm"]): i for i, r in enumerate(rows) if select[i]
    }
    checked = empty = 0
    for row in d["rows"]:
        for arm, t in row["arms"].items():
            i = actual.get((row["case"], row["seed"], arm))
            if t is None:
                check(i is None, "Missing original transition")
                empty += 1
                continue
            check(
                i is not None
                and t["side"] == rows[i]["side"]
                and t["start_ms"] == 2 * rows[i]["t"]
                and abs(rows[i]["duty"] - t["estimated"]) < 1.0e-9
                and np.array_equal(t["trace"]["support"], z["mode"][i].argmax(axis=1)),
                "Native transition disagrees",
            )
            checked += 1
    check(checked + empty == 200, "Accord transition coverage")
    return dict(
        sha256=raw.digest(src),
        nonempty=checked,
        empty=empty,
        matched_ticks=100 * checked,
    )


def load_model(ms=200):
    check(ms in (200, 400), "Allowed horizon 200 or 400")
    return Library(*take(raw.read("pact"), ms // 2))


def run(cached=False):
    old, new = (raw.read(stage, not cached) for stage in ("pact", "accord"))
    report = dict(
        source_sha256=raw.digest(Path(__file__)),
        extract_sha256=raw.digest(Path(raw.__file__)),
        inputs={
            s: dict(summary_sha256=d[0]["summary"], matrix_sha256=d[0]["matrix"])
            for s, d in (("pact", old), ("accord", new))
        },
        features=raw.FEATURES,
        scale=SCALE.tolist(),
        bandwidths=list(WIDTHS),
        protocol="Pact-only nested leave-one-route-out. Frozen transfer to all Accord arms. Planning snapshots only. Force paths, contact events and campaign metadata never enter the query. Incomplete windows censored independently by horizon. Shadow analysis only.",
        modes=["neither", "other", "alerted", "both"],
        events=["touch", "release", "transfer"],
        horizons_ms={str(ms): study(old, new, ms // 2) for ms in (200, 400)},
    )
    OUT.parent.mkdir(exist_ok=True, parents=True)
    OUT.write_bytes((json.dumps(report, indent=2, allow_nan=False) + "\n").encode())
    for ms, r in report["horizons_ms"].items():
        print(ms, r["h"], r["accord"]["gap"])
        for key, s in r["external"]["new"]["scores"].items():
            if "other_duty_mae_200" not in s:
                continue
            print(
                key,
                [
                    round(s[k], 4)
                    for k in (
                        "mode_brier",
                        "foot_impulse_mae_Ns",
                        "impact20_mae_Ns",
                        "transfer_brier",
                        "other_duty_mae_200",
                    )
                    if k in s
                ],
            )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--cached",
        action="store_true",
        help="Use locally verified extraction caches for development only",
    )
    run(ap.parse_args().cached)
