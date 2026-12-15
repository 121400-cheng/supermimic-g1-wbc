"""Validate frozen Bridge contact models in shadow against matched Pulse windows."""

import argparse
import json
from pathlib import Path

import numpy as np

from tools import pulse_contact as pc, pulse_contact_data as raw
from tools import (
    bridge_contact_data as data,
    bridge_contact_model as bm,
    bridge_contact_score as bs,
    bridge_contact_fit as fit,
)
from tools.pulse_contact_data import check

OUT = Path("review/g1-bridge/contact.json")


def load(path=fit.OUT):
    doc = json.loads(path.read_bytes())
    check(
        doc["inputs"] == raw.SIGN["pact"] and doc["source_sha256"] == fit.sources(),
        "Mismatched contact training sources",
    )
    return doc


def predict(doc, x, diagnostics, lead_ms=10, targets=None, delayed_load=None):
    """Pre-step diagnostics ordered alerted leg first. The optional load must already be delayed."""
    check(lead_ms in (0, 2, 10, 20), "Unsupported lead")
    model = "bus" if delayed_load is None else "instrument"
    return bm.predict(
        doc["weights"][model], x, diagnostics, lead_ms // 2, targets, delayed_load
    )


def observe(doc, plan, history, lead_ms=10, instrument=None):
    """One shadow query from a timestamped pre-step prefix. No action output.

    plan and history rows come from controller diagnostics. Optional instrument
    rows are (timestamp_us, left_N, right_N) in the controller clock. Any missing,
    stale or invalid instrument input disables that branch for this query.
    """
    check(lead_ms in (2, 10, 20) and len(history) > 0, "Invalid rolling probe")
    tick = plan["tick"]
    side = plan["leg"]
    x = raw.snapshot(plan)[None]
    k = len(history) - 1
    target = k + lead_ms // 2 - 1
    check(target < data.N, "Outside original forecast window")
    keys = [key + "_" + foot for foot in ("lr", "rl")[int(side)] for key in data.PAIRED]
    z = []
    for j, r in enumerate(history):
        check(
            r["tick"] == tick + j and 0 <= r["sensor_us"] <= 2000 * r["tick"],
            "Stale sequence",
        )
        z.append([r[key] for key in keys + list(data.SHARED)])
    z = np.asarray(z, float)[None]
    check(np.isfinite(z).all(), "Invalid bus")
    sensor = None
    if instrument is not None:
        try:
            a = np.asarray(instrument, float)
        except (ValueError, TypeError):
            a = np.empty(0)
        if (
            a.shape == (k + 1, 3)
            and np.isfinite(a).all()
            and (a[:, 1:] >= 0).all()
            and np.array_equal(a[:, 0], 2000 * (tick + np.arange(k + 1)) - 8000)
        ):
            values = a[:, 1:] if not side else a[:, 2:0:-1]
            sensor = np.minimum(np.rint(values / 5) * 5, 800.0)[None]
    value = predict(doc, x, z, lead_ms, [target], sensor)[0, 0]
    label = "bus" if sensor is None else "instrument"
    thresholds = doc["decisions"][f"{label}_{lead_ms}"]
    return dict(
        branch=label,
        target_us=2000 * (tick + target + 1),
        mode=value[:4].tolist(),
        load_N=value[4:].tolist(),
        warning=bool(value[3] >= thresholds["warning"]["selected"]),
        strict=bool(value[3] >= thresholds["strict"]["selected"]),
    )


def reshape(p):
    return p[..., :4], p[..., 4:].reshape(len(p), -1, 10, 2).mean(2)


def predictions(doc, x, z, reference, pulse):
    preds = {"pulse": (pulse["mode"], pulse["force"])}
    streams = {"bus": None, "instrument": bm.sensor_stream(reference)}
    offsets = {"pulse": 0}
    for tag, stream in streams.items():
        for lead in bm.LEADS:
            name = f"{tag}_{2 * lead}"
            preds[name] = reshape(predict(doc, x, z, 2 * lead, delayed_load=stream))
            offsets[name] = lead
    # Fixed stress tests. Neither channel's thresholds nor its weights are retuned.
    for name, lag, gain in (
        ("slow", 6, (1.0, 1.0)),
        ("fast", 2, (1.0, 1.0)),
        ("low_gain", 4, (0.85, 1.15)),
        ("high_gain", 4, (1.15, 0.85)),
    ):
        stream = bm.sensor_stream(reference, lag, gain)
        preds[name] = reshape(predict(doc, x, z, 10, delayed_load=stream))
        offsets[name] = 5
    return preds, offsets


def gate(base, candidate):
    """Screen on paired windows. No change to online control even for a passing row."""
    a, b = base["ticks"], candidate["ticks"]
    ea, eb = base["events"], candidate["events"]
    return dict(
        fewer_misses=b["misses"] < a["misses"],
        false_alerts_not_higher=b["false_alerts"] <= a["false_alerts"],
        event_recall_not_lower=eb["hits"] >= ea["hits"],
        more_advance_hits=eb["alerted_before_onset"] > ea["alerted_before_onset"],
        force_impulse_not_worse=candidate["foot_impulse_mae_Ns"]
        <= base["foot_impulse_mae_Ns"],
    )


def panel(y, pred, offsets, decisions, ix, names, bands):
    truth = pc.subset(y, ix)
    result = {}
    for name in names:
        policy = decisions.get(name, decisions["instrument_10"])
        src = tuple(a[ix] for a in pred[name])
        for band in bands:
            threshold = 0.5 if band == "fixed" else policy[band]["selected"]
            score = bs.scores(truth, src, threshold, offsets[name])
            result[name + "_" + band] = dict(threshold=threshold, **score)
    return result


def compare(y, pred, ix):
    """Four-way paired changes in hits and false alarms, using identical ticks."""
    truth = y["mode"][ix, :, 3] > 0
    initial = pred["pulse"][0][ix, :, 3] >= 0.5
    out = {}
    for name, (m, _) in pred.items():
        b = m[ix, :, 3] >= 0.5
        out[name] = dict(
            recovered=int((truth & ~initial & b).sum()),
            lost=int((truth & initial & ~b).sum()),
            new_false=int((~truth & ~initial & b).sum()),
            cleared_false=int((~truth & initial & ~b).sum()),
        )
    return out


def study(cached=False):
    frozen = load()
    old = data.read("pact", cached)
    library = pc.Library(*pc.take(old[:3], data.N))
    new = data.read("accord", cached)
    courses = {r["course"] for r in new[0]["rows"]}
    check(
        len(courses) == 16
        and not courses.intersection(library.courses)
        and frozen["training_routes"] == library.courses,
        "External route overlap",
    )
    rows, x, y = pc.take(new[:3], data.N)
    valid = [p["valid"] >= data.N for p in new[0]["plans"]]
    ref = new[2][valid, : raw.HISTORY + data.N]
    pulse = library.predict(x)
    pred, offsets = predictions(frozen, x, new[3], ref, pulse)
    selected = np.array([r["group"] in raw.LINKS for r in rows])
    regression = np.array([r["group"] == "regression" for r in rows])
    check(
        len(x) == len(ref) == len(new[3]) == 766
        and selected.sum() == 517
        and np.all(selected ^ regression),
        "External coverage",
    )
    decisions = frozen["decisions"]

    def score(ix, names, bands=("fixed",)):
        return panel(y, pred, offsets, decisions, ix, names, bands)

    primary = score(selected, pred.keys(), ("fixed", "strict", "warning"))
    back = score(regression, decisions.keys(), ("fixed", "strict", "warning"))
    base = primary["pulse_fixed"]
    previous = json.loads(pc.OUT.read_bytes())["horizons_ms"]["200"]["external"]["new"][
        "scores"
    ]["mixture"]
    for key, col in (
        ("double_true_positive", "hits"),
        ("double_false_negative", "misses"),
        ("double_false_positive", "false_alerts"),
    ):
        check(previous[key] == base["ticks"][col], "Pulse count changed")
    for key in ("mode_brier", "double_brier", "foot_impulse_mae_Ns"):
        check(abs(previous[key] - base[key]) < 1e-10, "Pulse control drift")
    groups = np.array([r["group"] for r in rows])
    routes = np.array([r["course"] for r in rows])
    first = np.array([r["ordinal"] == 1 for r in rows])
    slices = {str(r): routes == r for r in np.unique(routes[selected])}
    slices.update({name: groups == name for name in raw.LINKS})
    slices.update(first=first, later=~first)
    cuts = {
        name: score(
            selected & mask,
            ("pulse", "bus_10", "instrument_10", "bus_2", "instrument_2"),
            ("fixed", "warning"),
        )
        for name, mask in slices.items()
    }
    gates = {}
    for name, value in primary.items():
        if name not in back or name == "pulse_fixed":
            continue
        checks = dict(
            new=gate(base, value), regression=gate(back["pulse_fixed"], back[name])
        )
        gates[name] = dict(
            **checks, passed=all(all(r.values()) for r in checks.values())
        )
    result = dict(
        schema=1,
        shadow_only=True,
        promote=False,
        source_sha256=raw.digest(Path(__file__)),
        model_sha256=raw.digest(fit.OUT),
        pulse_sha256=raw.digest(pc.OUT),
        inputs=raw.SIGN,
        accord_courses=sorted(courses),
        coverage=pc.ledger(new[:3], data.N),
        pact_plans=len(old[1]),
        training_routes=library.courses,
        mode_order=["neither", "opposite", "alerted", "double"],
        timing="2 ms ticks. Lead zero is plan-only. Instrument is delayed quantized simulation only.",
        lead_ms={k: 2 * v for k, v in offsets.items()},
        new=primary,
        regression=back,
        paired_fixed=compare(y, pred, selected),
        gates=gates,
        new_slices=cuts,
    )
    OUT.write_bytes(
        (
            json.dumps(
                result, ensure_ascii=False, separators=(",", ":"), allow_nan=False
            )
            + "\n"
        ).encode()
    )
    print("Saved", OUT, raw.digest(OUT))
    for name, s in primary.items():
        if name.endswith("_strict"):
            continue
        print(
            name,
            s["threshold"],
            s["ticks"]["misses"],
            s["ticks"]["false_alerts"],
            s["events"]["hits"],
            s["events"]["alerted_before_onset"],
            round(s["foot_impulse_mae_Ns"], 3),
        )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cached", action="store_true")
    study(parser.parse_args().cached)
