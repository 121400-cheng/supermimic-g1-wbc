"""One-step counterfactual at the Bridge receiver, scored on its own next ticks."""

from pathlib import Path
import json
import argparse
import numpy as np
from tools import confluence_drive as c
from tools.confluence_drive import p, d, e, digest, ROOT, check

REPORT = c.OUT / "drive-shadow.json"


def shadow(rx, permit, actual, preload, end):
    """Conservative projection if we first switch from Bridge now, before future packets."""
    floor_rate, slope_gain, span_gain, reserve, other = c.frozen()
    slope = np.zeros(3)
    out = np.zeros_like(actual, dtype=bool)
    low = None
    for t in range(len(rx)):
        if not (preload <= rx[t] < end and np.any(permit[t])):
            low = None
            slope[:] = 0.0
            continue
        age = 2 * (t - int(rx[t]))
        if low is None:
            low = age
            continue
        low = min(age, low)
        step = int(rx[t] - rx[t - 1])
        if step:
            decline = (abs(permit[t - 1]) - abs(permit[t])) / step
            slope = np.where(
                permit[t - 1] * permit[t] > 0.0, np.clip(decline, 0.0, 0.6), 0.0
            )
        if age <= low:
            continue
        horizon = 1.0 + 0.5 * span_gain * (age - low)
        rate = np.array([other, 1.0, other]) * np.minimum(
            0.6, floor_rate + slope_gain * slope
        )
        projected = np.maximum(0.0, abs(permit[t]) - rate * horizon)
        bound = np.maximum(abs(actual[t - 1]) - 0.60, projected + reserve)
        out[t] = abs(actual[t]) > bound + 1.0e-6
    return out


def audit(tag, x):
    rx = x[:, 11].astype(int)
    permit = x[rx, 1:9:3]
    actual = x[:, 12:15]
    alerts = shadow(
        rx, permit, actual, tag["preload"], tag["preload"] + (tag["rise_ms"] + 172) // 2
    )
    # Score only after all strictly causal decisions have been constructed.
    target = np.zeros_like(alerts)
    for tick, axis in e.classify(rx, permit, actual):
        target[tick, axis] = True
    result = dict(d.tag_of(tag), alarms=int(alerts.sum()), jumps=int(target.sum()))
    for ms in (2, 6, 10):
        # Ordered one-to-one matching, never credit a warning at the same tick.
        leads = []
        for j in range(3):
            events = np.flatnonzero(target[:, j])
            cursor = 0
            for t in np.flatnonzero(alerts[:, j]):
                while cursor < len(events) and events[cursor] <= t:
                    cursor += 1
                if cursor < len(events) and events[cursor] <= t + ms // 2:
                    leads.append(int(2 * (events[cursor] - t)))
                    cursor += 1
        result[str(ms)] = leads
    return result


def aggregate(rows):
    return dict(
        alarms=sum(r["alarms"] for r in rows),
        jumps=sum(r["jumps"] for r in rows),
        matched={str(t): sum(len(r[str(t)]) for r in rows) for t in (2, 6, 10)},
    )


def study():
    doc = json.loads(c.REPORT.read_bytes())
    c.verify(doc)
    traces, links, history = p.history()
    check(history == doc["history"], "Changed history")
    geometry = json.loads(p.REPORT.read_bytes())["geometry"]
    old = list(p.heldout(geometry, links))
    history_jobs = [j for j in old if j[0]["profile"] in d.GROUPS] + list(
        d.new_links(old)
    )
    groups = {}
    with c.engine("bridge") as lib:
        lib.latency(4)
        for key, jobs in [
            ("historical_8ms", history_jobs),
            ("new_8ms", list(c.new_cases(geometry))),
        ]:
            payload = p.old.pack(p.tide.previous()["geometry"], jobs, p.SHAPES, traces)
            x = p.run(lib, "pulse", payload)
            base = p.run(lib, "background", payload)
            offset = 0
            rows = []
            for (tag, _, _, ref, delay), r in zip(
                jobs, doc["panels"][key]["rows"], strict=True
            ):
                sl = slice(offset, offset + len(ref))
                offset += len(ref)
                metrics = d.compare_case(x[sl], base[sl], tag, ref, delay)
                c.check_refs([dict(d.tag_of(tag), bridge=metrics)], [r], ["bridge"])
                rows.append(audit(tag, x[sl]))
            groups[key] = dict(rows=rows, summary=aggregate(rows))
            print(key, groups[key]["summary"])
    return dict(
        groups=groups,
        scope="Causal shadow on original Bridge history at 8 ms observation lag. Not the closed-loop forecast arm or a physical fault detector.",
        sources={
            f.relative_to(ROOT).as_posix(): digest(f)
            for f in (Path(__file__), c.REPORT)
        },
    )


def verify(doc):
    check(
        doc["sources"]
        == {
            f.relative_to(ROOT).as_posix(): digest(f)
            for f in (Path(__file__), c.REPORT)
        },
        "Shadow sources",
    )
    data = json.loads(c.REPORT.read_bytes())["panels"]
    check(set(doc["groups"]) == {"historical_8ms", "new_8ms"}, "Coverage")
    for tag, panel in doc["groups"].items():
        check(panel["summary"] == aggregate(panel["rows"]), "Shadow aggregate")
        for r, prior in zip(panel["rows"], data[tag]["rows"], strict=True):
            check(
                d.tag_of(r) == d.tag_of(prior)
                and r["jumps"] == prior["bridge"][d.KEYS[5]],
                "Reference drift",
            )
            for t in (2, 6, 10):
                check(
                    len(r[str(t)]) <= min(r["alarms"], r["jumps"])
                    and all(0 < k <= t and k % 2 == 0 for k in r[str(t)]),
                    "Event clock",
                )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--verify", action="store_true")
    if ap.parse_args().verify:
        verify(json.loads(REPORT.read_bytes()))
    else:
        data = study()
        verify(data)
        REPORT.write_bytes(
            (json.dumps(data, allow_nan=False, separators=(",", ":")) + "\n").encode()
        )
    print(REPORT, digest(REPORT))
