"""Offline audit of SIL evidence. Force and route labels only enter post-run."""

from pathlib import Path
import hashlib
import argparse
import json
import numpy as np

from tools import bridge_contact as bc, pulse_contact as pc, pulse_contact_data as raw
from tools import harbor_contact_run as campaign, harbor_contact_review as review
from tools import confluence_contact_stream as stream
from tools.harbor_contact.overlay import MODES
from tools.eval_bridge import ev, ep, sha, check, require

FIELDS = ("hLong", "hShort", "hBlend")
BRANCH = dict(hwatch=2, hblend=2, hlong=0, hshort=1)


def interval(d, k, stop, mode, windows):
    side = int(d["leg"][k])
    ix = slice(k, stop)
    n = min(96, stop - k)
    ids = np.arange(n) + k
    post = k - 3
    require(
        post >= 0
        and d["planPost"][post]
        and d["planAge"][k] == 6
        and d["adaptive"][post] == side
        and np.array_equal(d["hLocal"][ids], np.arange(n)),
        "Clock or plan mismatch",
    )
    eta = d["eta"][post] - 6
    require(abs(eta - d["chosen_eta"][k]) < 1e-4, "ETA mismatch")
    x = raw.snapshot({name: d[name][k] for name in raw.DIAG} | {"eta": eta})
    pred = np.array([d[key][ids] for key in FIELDS])
    require(
        np.all((pred >= 0) & (pred <= 1))
        and np.allclose(pred[2], 0.25 * pred[0] + 0.75 * pred[1], atol=1e-9, rtol=0),
        "Blend",
    )
    # Independent debounce and tail replay, including the post-horizon fade.
    vote = pred[BRANCH[mode]] >= 0.5
    triples = np.flatnonzero(vote[:-2] & vote[1:-1] & vote[2:]) + 2
    first = int(triples[0]) if len(triples) else None
    local = np.arange(stop - k)
    latch = local >= (first if first is not None else n + len(local))
    u = np.clip(np.cumsum(latch) / 12, 0, 1)
    expected = (
        np.ones_like(u) if mode == "hwatch" else 1.0 - 0.20 * u * u * (3.0 - 2 * u)
    )
    require(
        np.array_equal(latch, d["hLatch"][ix])
        and np.allclose(expected, d["hScale"][ix], rtol=0, atol=1e-9),
        "Taper replay",
    )
    acted = np.flatnonzero(d["hApplied"][ix])
    item = dict(
        t=int(k),
        side=side,
        n=n,
        latch=first,
        acted=len(acted),
        first_act=int(acted[0]) if len(acted) else None,
    )
    if len(d["t"]) - k < 100:
        item["censored"] = True
        return item
    z = bc.data.control(d, k, side)
    windows.append((x, z, pred))
    f = raw.reference(d, k, side)[:107]
    truth = pc.stable(f[None])[0].all(axis=-1)
    # The decision at k sees no load. k+4 indexes the 5th post-step sample.
    target = truth[4:]
    mask = vote
    if mode == "hwatch":
        item["bits"] = [np.packbits(v).tobytes().hex() for v in [truth, *(pred >= 0.5)]]
    item.update(
        tp=int((mask & target).sum()),
        fp=int((mask & ~target).sum()),
        fn=int((~mask & target).sum()),
        ds_ms=2 * int(truth.sum()),
        observed=bool(first is not None and target[first]),
        peak_n=round(float(f[7:, :].max()), 5),
        tilt_deg=round(float(d["pelvis_tilt_deg"][k : k + 100].max()), 5),
        stable_first=int(np.argmax(truth)) if truth.any() else None,
    )
    return item


def proof(d, lib):
    """Audit only the shared pre-action prefix. Outcomes are excluded."""
    hit = np.flatnonzero(d["hLatch"])
    when = int(hit[0]) if len(hit) else None
    end = len(d["t"]) if when is None else when
    sha256 = hashlib.sha256()
    # Up to and including this pre-step observation. Previously applied
    # assistance and post-step labels end one tick earlier.
    for key in raw.DIAG + bc.data.COLUMNS + list(FIELDS) + ["hLatch"]:
        sha256.update(d[key][: end + 1].astype("<f8").tobytes())
    for key in campaign.OBS + ["stance", "waist", "hScale", "hApplied"]:
        sha256.update(d[key][:end].astype("<f8").tobytes())
    prior = []
    if when is not None:
        local = int(d["hLocal"][when])
        t = when - local
        x = raw.snapshot(
            {key: d[key][t] for key in raw.DIAG} | {"eta": d["eta"][t - 3] - 6}
        )
        # The only use of the long horizon is this query of the admission
        # features, never a slice of future logged predictions.
        prior = lib.predict(x[None])["mode"][0, local + 4 : local + 16, 3].tolist()
    return dict(clock=when, prior=prior, prefix=sha256.hexdigest())


def episode(file, key, mode, times, windows, lib, prefixes):
    with np.load(file, allow_pickle=False) as saved:
        d = dict(saved)
    if mode in ("hwatch", "hblend"):
        p = proof(d, lib)
        name = "/".join(key)
        fingerprint = p.pop("prefix")
        saved = prefixes.setdefault(name, p.copy())
        require(all(saved[k] == v for k, v in p.items()), "Branch contamination")
        saved[mode[1:]] = fingerprint
    r = json.loads(str(d["row"]))
    require(
        r["case"] == key[0] and r["actor"] == mode + "_" + key[1], "Episode identity"
    )
    require(
        np.array_equal(d["tick"], np.arange(r["ticks"]))
        and np.allclose(d["t"], 0.002 * (d["tick"] + 1), rtol=0, atol=1e-8)
        and not d["hReject"].any(),
        "Invalid SIL record",
    )
    start = np.flatnonzero(d["planAdmit"])
    require(
        len(start) == r["plans"]
        and np.array_equal(start, np.flatnonzero(d["hLocal"] == 0)),
        "Admissions",
    )
    active = d["stage"] > 0
    require(
        np.all((d["hScale"] >= 0.8) & (d["hScale"] <= 1))
        and np.all(d["hScale"][~active] == 1)
        and np.array_equal(
            d["hApplied"], (d["hScale"] < 1) & ((d["stance"] > 0) | (d["waist"] > 0))
        ),
        "Unauthorized scaling",
    )
    for name, mask in (("launch", d["hLocal"] == 0), ("rolling", d["hLocal"] > 0)):
        times[name].extend(d["hCost"][mask])
    plans = []
    for k in start:
        tail = np.flatnonzero(~active[k:])
        stop = int(k + tail[0]) if len(tail) else len(active)
        plans.append(interval(d, int(k), stop, mode, windows))
    require(
        sum(p["n"] for p in plans) == int((d["hLocal"] >= 0).sum())
        and sum(p["acted"] for p in plans) == int(d["hApplied"].sum()),
        "Unexpected activity",
    )
    fields = "case actor passed clean_pass fall stop ticks above950 window_rmse unresolved".split()
    return dict(
        **{k: r[k] for k in fields},
        physical=[r[k] for k in ep.PHYSICAL],
        trace=r["diag_sha256"],
        plans=plans,
    )


def parity(windows, lib):
    x, z, truth = map(np.stack, zip(*windows, strict=True))
    weights = bc.load()["weights"]["bus"]
    long = lib.predict(x)["mode"][:, 4:, 3]
    short = bc.bm.predict(weights, x, z, lead=5)[:, 4:, 3]
    ref = np.stack((long, short, 0.25 * long + 0.75 * short), axis=1)
    delta = np.max(np.abs(ref - truth), axis=(0, 2))
    errors = ((ref >= 0.5) != (truth >= 0.5)).sum(axis=(0, 2))
    require(
        delta.max() < 1e-5 and not errors.any(), "C++ versus independent Python replay"
    )
    return dict(
        complete=len(windows),
        targets=len(windows) * 96,
        max_abs=delta.tolist(),
        changed=errors.tolist(),
    )


def audit(smoke=False):
    dest = campaign.ROOT / ("smoke" if smoke else "evidence")
    file = dest / "protocol.json"
    protocol = ev.read(file)
    check(campaign.BIN, protocol["native"])
    check(campaign.BIN.with_name("harbor_pack.inc"), protocol["pack"])
    if not smoke:
        campaign.cr.verify_sources(protocol["sources"])
    windows, rows, prefixes = [], [], {}
    lib = pc.Library(*pc.take(bc.data.read("pact", True)[:3], 100))
    times = {"launch": [], "rolling": []}
    for i, key in enumerate(protocol["pairs"]):
        for mode in MODES:
            rows.append(
                episode(
                    dest / f"{i:03}_{mode}.npz",
                    key,
                    mode,
                    times,
                    windows,
                    lib,
                    prefixes,
                )
            )
    timing = {k: stream.timings(np.asarray(v) * 1000) for k, v in times.items()}
    doc = dict(
        protocol=protocol,
        protocol_sha256=sha(file),
        rows=rows,
        timing=timing,
        parity=parity(windows, lib),
        prefix=prefixes,
    )
    print("Parity", doc["parity"], "Timing", timing, flush=True)
    require(
        all(r["watch"] == r["blend"] for r in prefixes.values()), "Prefix divergence"
    )
    if not smoke:
        doc["summary"] = review.summarize(rows)
        doc["common_forecasts"] = review.shadow_events(rows)
        doc["exploratory"] = review.select(rows, prefixes)
        doc["analysis_sources"] = {
            str(p): sha(p)
            for p in map(
                Path,
                (
                    "tools/harbor_contact_score.py",
                    "tools/harbor_contact_review.py",
                    "tools/harbor_contact_pack.py",
                    "review/g1-harbor/contact-prior.json",
                    "tools/confluence_contact_score.py",
                    "tools/bridge_contact_score.py",
                ),
            )
        }
        review.verify(doc)
        review.FILE.parent.mkdir(exist_ok=True)
        review.FILE.write_bytes(
            (json.dumps(doc, separators=(",", ":"), allow_nan=False) + "\n").encode()
        )
        print("Verified", review.FILE)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--smoke", action="store_true")
    audit(**vars(cli.parse_args()))
