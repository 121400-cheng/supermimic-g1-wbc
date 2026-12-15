"""Streaming parity benchmark. Receives diagnostic rows, never trajectory labels."""

import argparse
from pathlib import Path
from time import perf_counter_ns

import numpy as np

from tools import confluence_contact as cf
from tools import confluence_contact_model as cm
from tools import bridge_contact as bc, pulse_contact as pc, pulse_contact_data as raw
from tools.pulse_contact_data import check

OUT = cm.OUT.with_name("contact-stream.json")


class Stream:
    """Construct once per approved plan, then consume contiguous local bus ticks.

    The scheduled positive is irrevocable, even when near evidence subsequently
    disagrees. A separate near-state decision can be used for a downstream
    gate. No scheduling, actuator request or contact authority is granted here.
    """

    def __init__(self, model, prior, weights, x, tick):
        x = np.asarray(x, float)
        check(
            x.shape == (len(pc.SCALE),)
            and np.isfinite(x).all()
            and 0 < x[0] <= 200
            and 0 <= x[1] <= 1
            and isinstance(tick, int)
            and tick >= 0,
            "Invalid launch",
        )
        self.model, self.prior, self.weights = model, prior, weights
        self.x = x[None].copy()
        self.start = tick
        self.next = tick
        self.z = np.empty((1, cm.N, bc.data.D))
        self.v = np.full((cm.N, 4, 6), np.nan)
        self.issue = np.full(cm.N, -1)
        self.warning = np.zeros(cm.N, dtype=bool)
        self.review = np.full(cm.N, -1)
        self.failed = False
        self.simple = model["choice"] == "blend"

    def push(self, tick, diagnostics):
        check(not self.failed, "Discard untrusted window")
        self.failed = True
        k = tick - self.start
        z = np.asarray(diagnostics, float)
        check(
            isinstance(tick, int)
            and tick == self.next
            and 0 <= k <= cm.N - 5
            and z.shape == (bc.data.D,)
            and np.isfinite(z).all(),
            "Diagnostic clock or data",
        )
        self.z[0, k] = z
        if k == 0:
            p = self.prior.predict(self.x)
            self.v[:, 0, :4] = p["mode"][0]
            self.v[:, 0, 4:] = np.repeat(p["force"][0], 10, axis=0)
        cutoff = self.model["blend" if self.simple else "primary"]["cut"]
        prefix = "blend_" if self.simple else ""
        issued = []
        for i, (lead, stage) in enumerate(zip(cm.data.LEADS, cm.STAGES, strict=True)):
            if k == 0:
                indices = np.arange(lead // 2 if lead else cm.N)
            elif lead and k + lead // 2 <= cm.N:
                indices = np.array([k + lead // 2 - 1])
            else:
                continue
            self.v[indices, i + 1] = bc.bm.predict(
                self.weights, self.x, self.z[:, : k + 1], lead // 2, indices
            )[0]
            v = self.v[indices]
            value = (
                cm.blend(v, stage)
                if self.simple
                else cm.probability(self.model, v, stage)
            )
            new = (value >= cutoff[i]) & (self.issue[indices] < 0)
            self.issue[indices[new]] = 2 * k
            if stage == "launch":
                self.warning[indices] = (
                    value >= self.model[prefix + "warning"]["selected"]
                )
            if stage == "near":
                self.review[indices] = value >= self.model[prefix + "near"]["selected"]
            issued.append(
                dict(
                    stage=stage,
                    issue_tick=tick,
                    target_ticks=indices + self.start + 1,
                    p=value,
                    first_positive=new,
                    warning=self.warning[indices].copy(),
                    review=self.review[indices].copy(),
                )
            )
        self.next += 1
        self.failed = False
        return issued


def timings(samples):
    a = np.asarray(samples) * 1e-3
    return dict(
        n=len(a),
        median_us=float(np.median(a)),
        p99_us=float(np.percentile(a, 99)),
        max_us=float(a.max()),
        over_2ms=int((a > 2000).sum()),
    )


def digest():
    return {
        p.as_posix(): raw.digest(p)
        for p in (cm.OUT, cf.MASKS, cf.OUT, Path("tools/confluence_contact_stream.py"))
    }


def bench():
    model = cm.load()
    bridge = bc.load()
    lib = pc.Library(*pc.take(bc.data.read("pact", True)[:3], cm.N))
    payload = cf.get(cf.MASKS)
    cf.verify_coverage(payload, model)
    saved = payload["windows"]["reserve"]
    ds = cf.reserve.CACHE
    check(payload["replay_sha256"][ds.name] == raw.digest(ds), "Stale holdout")
    rows, x, z, _, _ = cf.from_cache(ds, cf.SECOND, cf.reserve)
    targets = cf.cs.decode(saved)
    accepted, when = cf.cs.forecasts(targets, model["choice"])["selected"]
    timings0 = []
    timings1 = []
    plans = []
    for i, r in enumerate(rows):
        check(
            cf.meta(r) == {k: v for k, v in saved[i].items() if k != "bits"},
            "Unmatched window",
        )
        t0 = perf_counter_ns()
        s = Stream(model, lib, bridge["weights"]["bus"], x[i], r["t"])
        for k in range(cm.N - 4):
            t1 = t0 if k == 0 else perf_counter_ns()
            s.push(r["t"] + k, z[i, k])
            (timings0 if k == 0 else timings1).append(perf_counter_ns() - t1)
        check(
            np.array_equal(s.issue, np.where(accepted[i], when[i], -1))
            and np.array_equal(s.warning, targets["warning"][i])
            and np.array_equal(s.review, targets["near"][i]),
            "Online/batch mismatch",
        )
        plans.append(
            dict(
                case=r["case"],
                actor=r["actor"],
                tick=r["t"],
                issued=int((s.issue >= 0).sum()),
                final_positive=int(s.review.sum()),
                warning=int(s.warning.sum()),
            )
        )
    result = dict(
        sources=digest(),
        shadow_only=True,
        platform="WSL CPU, Python/NumPy, one thread",
        launch=timings(timings0),
        rolling=timings(timings1),
        verified=plans,
    )
    OUT.write_bytes(cf.dump(result))
    return result


def verify():
    doc = cf.get(OUT)
    check(doc["sources"] == digest() and doc["shadow_only"], "Stale streaming record")
    rows = cf.get(cf.MASKS)["windows"]["reserve"]
    n = len(rows)
    check(
        len(doc["verified"]) == doc["launch"]["n"] == n
        and doc["rolling"]["n"] == (cm.N - 5) * n,
        "Incomplete timing",
    )
    for k in ("launch", "rolling"):
        t = doc[k]
        check(
            0 < t["median_us"] <= t["p99_us"] <= t["max_us"]
            and 0 <= t["over_2ms"] <= t["n"],
            "Invalid timings",
        )
    forecasts = cf.cs.forecasts(cf.cs.decode(rows), cm.load()["choice"])
    for i, (r, plan) in enumerate(zip(rows, doc["verified"], strict=True)):
        check(
            plan
            == dict(
                case=r["case"],
                actor=r["actor"],
                tick=r["t"],
                issued=int(forecasts["selected"][0][i].sum()),
                warning=int(forecasts["warning"][0][i].sum()),
                final_positive=int(forecasts["near"][0][i].sum()),
            ),
            "Missing streaming result",
        )
    return doc


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    if not parser.parse_args().verify:
        bench()
    doc = verify()
    print(OUT, doc["launch"], doc["rolling"])
