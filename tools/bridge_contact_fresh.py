"""Apply frozen contact probes to timestamped Bridge admissions during independent replay."""

from pathlib import Path

import numpy as np

from tools import bridge_contact as bc, pulse_contact as pc, pulse_contact_data as raw
from tools.bridge_contact_data import N
from tools.pulse_contact_data import check


def extract(dst, v):
    """Audit one replay then return JSON-compatible windows or censored metadata."""

    def read(key, fields):
        return raw.table(
            Path(dst) / v[key], v[key + "_sha256"], list(dict.fromkeys(fields))
        )

    d = read(
        "diag",
        raw.DIAG + bc.data.COLUMNS + ["planPost", "planAdmit", "planAge", "adaptive"],
    )
    p = read("csv", raw.FORCE)
    ticks = np.arange(v["ticks"])
    check(
        np.array_equal(d["tick"], ticks)
        and np.allclose(p["t"], 0.002 * (ticks + 1), rtol=0, atol=1e-8),
        "Clock",
    )
    output = []
    for k in np.flatnonzero(d["planAdmit"]):
        row = {key: col[k] for key, col in d.items()}
        age = row["planAge"]
        post = k - int(age / 2)
        check(
            age == 2 * (k - post)
            and 0 <= post <= k
            and d["planPost"][post]
            and d["adaptive"][post] == row["leg"],
            "Request/admission mismatch",
        )
        row["eta"] = d["eta"][post] - age
        x = raw.snapshot(row)
        side = int(row["leg"])
        meta = {key: v[key] for key in ("actor", "case", "group", "course")}
        meta.update(t=int(k), side=side, valid=int(min(N, len(ticks) - k)))
        if meta["valid"] == N:
            f = raw.reference(p, k, side)[: raw.HISTORY + N]
            z = bc.data.control(d, k, side)
            meta.update(x=x.tolist(), f=f.tolist(), z=z.tolist())
        output.append(meta)
    return output


def score(windows):
    """Use frozen weights and Pact priors. Report per-window support spans in milliseconds."""
    doc = bc.load()
    rows = [{k: v for k, v in r.items() if k not in ("x", "f", "z")} for r in windows]
    check(
        len({(r["actor"], r["case"], r["t"]) for r in rows}) == len(rows),
        "Duplicate window",
    )
    check(
        not {r["course"] for r in rows}.intersection(doc["training_routes"]),
        "Reused Pact route",
    )
    selected = [r for r in windows if r["valid"] == N]
    out = dict(
        plans=len(rows),
        complete=len(selected),
        windows=rows,
        model_sha256=raw.digest(bc.fit.OUT),
        source_sha256=raw.digest(Path(__file__)),
        scoring_sha256=raw.digest(Path(bc.__file__)),
        shadow_only=True,
    )
    if not selected:
        return out
    x, z, f = [np.asarray([r[k] for r in selected]) for k in ("x", "z", "f")]
    y = pc.labels(f)
    pulse = pc.load_model().predict(x)
    pred = {"pulse": (pulse["mode"], pulse["force"])}
    offsets = {"pulse": 0}
    for name, stream in (("bus", None), ("instrument", bc.bm.sensor_stream(f))):
        for ms in (2, 10, 20):
            key = f"{name}_{ms}"
            pred[key] = bc.reshape(bc.predict(doc, x, z, ms, delayed_load=stream))
            offsets[key] = ms // 2

    def panel(ix):
        return bc.panel(
            y, pred, offsets, doc["decisions"], ix, pred.keys(), ("fixed", "strict", "warning")
        )

    out["all"] = panel(np.ones(len(x), bool))
    for key, name in (
        ("actor", "by_actor"),
        ("course", "by_route"),
        ("group", "by_group"),
    ):
        a = np.array([r[key] for r in selected])
        out[name] = {str(k): panel(a == k) for k in np.unique(a)}

    def spans(mask):
        return [[2 * (s + 1), 2 * (e + 1)] for s, e in bc.bs.spans(mask, 2)]

    for i, r in enumerate(v for v in rows if v["valid"] == N):
        truth = y["mode"][i, :, 3].astype(bool)
        r["truth_ms"] = spans(truth)
        r["alerts"] = {}
        for key in ("pulse", "bus_10", "instrument_10"):
            p = pred[key][0][i, :, 3]
            threshold = (
                0.5 if key == "pulse" else doc["decisions"][key]["warning"]["selected"]
            )
            c = bc.bs.ticks(truth, p, threshold)
            r["alerts"][key] = dict(
                threshold=threshold,
                spans_ms=spans(p >= threshold),
                misses=c["misses"],
                false_alerts=c["false_alerts"],
            )
    return out
