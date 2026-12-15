"""Per-target issue clocks, strict shared-positive event matching and paired screens."""

import numpy as np
from tools.bridge_contact_score import spans, counts
from tools.pulse_contact_data import check
from tools.confluence_contact_model import N

END = np.arange(1, N + 1) * 2
LAGS = (0, 4, 8, 12, 20)


def clock(lead):
    return np.maximum(END - lead, 0) if lead else np.zeros(N, dtype=int)


def events(y, pred, when, gap=2):
    """Only a correctly predicted positive may contribute advance time.

    'onset_notice' uses the earliest issue *of a genuine common positive* in the matched
    span. Issuing an early but false target in the same span gets no credit.
    """
    check(
        y.ndim == 2
        and y.shape == pred.shape == when.shape
        and y.shape[1] == N
        and np.all((0 <= when) & (when < END))
        and np.all(when % 2 == 0),
        "Invalid clock",
    )
    truth_count = pred_count = 0
    notice = []
    onset = []
    for a, b, t in zip(y, pred, when, strict=True):
        x, z = spans(a, gap), spans(b, gap)
        truth_count += len(x)
        pred_count += len(z)
        i = j = 0
        while i < len(x) and j < len(z):
            s, e = x[i]
            u, v = z[j]
            overlap = slice(max(s, u), min(e, v) + 1)
            hit = (a & b)[overlap]
            if hit.any():
                notice.append(int(END[s] - t[overlap][hit].min()))
                onset.append(2 * abs(u - s))
                i += 1
                j += 1
            elif e < v:
                i += 1
            else:
                j += 1
    size = len(notice)
    return dict(
        **counts(size, pred_count - size, truth_count - size),
        median_notice_ms=float(np.median(notice)) if size else None,
        onset_mae_ms=float(np.mean(onset)) if size else None,
        timely={str(ms): sum(q > ms for q in notice) for ms in LAGS},
        long_40ms=sum(q >= 40 for q in notice),
    )


def score(y, pred, when, full):
    when = np.broadcast_to(when, y.shape)
    tp = y & pred
    out = dict(
        ticks=counts(tp.sum(), (~y & pred).sum(), (y & ~pred).sum()),
        events=events(y, pred, when),
    )
    if full:
        out["fragmented"] = events(y, pred, when, gap=0)
        out["timely_ticks"] = {
            str(ms): int((tp & (END - when > ms)).sum()) for ms in LAGS
        }
    return out


def decode(ledger):
    check(len(ledger) > 0, "Missing windows")
    keys = ledger[0]["bits"].keys()
    check(all(r["bits"].keys() == keys for r in ledger), "Forecast coverage")

    def unpack(s):
        check(len(s) == N // 4 and all(c in "0123456789abcdef" for c in s), "Mask")
        return np.frombuffer(f"{int(s, 16):0100b}".encode(), dtype="S1") == b"1"

    return {k: np.stack([unpack(r["bits"][k]) for r in ledger]) for k in keys}


def forecasts(p, choice):
    arms = {}
    for name, lead in [
        ("pulse", 0),
        ("bus_10", 10),
        ("bus_20", 20),
        ("warning", 0),
        ("near", 10),
    ]:
        arms[name] = (p[name], clock(lead))
    for name in ("blend", "stack"):
        a, b, c = [p[name + "_" + k] for k in "abc"]
        arms[name] = (
            a | b | c,
            np.where(a, clock(0), np.where(b, clock(20), clock(10))),
        )
    # Confirmation counts use the 10 ms decision clock; no backdating to launch.
    arms["confirmed"] = (p["warning"] & p["near"], clock(10))
    arms["selected"] = arms[choice]
    return arms


def panel(ledger, choice):
    p = decode(ledger)
    routes = np.array([r["course"] for r in ledger])
    seeds = np.array([r["actor"][-2:] for r in ledger])
    links = np.array([r["group"] for r in ledger])
    arms = forecasts(p, choice)
    y = p["truth"]

    def group(ix, full):
        return {
            name: score(y[ix], a[ix], np.broadcast_to(t, y.shape)[ix], full)
            for name, (a, t) in arms.items()
            if full or name in ("pulse", "bus_10", "selected")
        }

    all_ = group(np.ones(len(ledger), bool), True)
    by = {}
    for key, ids in (("course", routes), ("seed", seeds), ("link", links)):
        by[key] = {str(v): group(ids == v, False) for v in np.unique(ids)}
    final = arms["selected"][0]
    pairs = {}
    for base in ("pulse", "bus_10"):
        z = p[base]
        pairs[base] = dict(
            recovered=int((~z & y & final).sum()),
            lost=int((z & y & ~final).sum()),
            cleared=int((z & ~y & ~final).sum()),
            new=int((~z & ~y & final).sum()),
        )
    state = {}
    for name, mask in (
        ("warn_then_confirm", p["warning"] & p["near"]),
        ("withdrawn", p["warning"] & ~p["near"]),
        ("near_only", ~p["warning"] & p["near"]),
        ("silent", ~p["warning"] & ~p["near"]),
    ):
        state[name] = dict(
            positive=int((mask & y).sum()), negative=int((mask & ~y).sum())
        )
    gates = {}
    cand = all_["selected"]
    for name in ("pulse", "bus_10"):
        ref = all_[name]
        gates[name] = dict(
            fewer_missed=cand["ticks"]["misses"] < ref["ticks"]["misses"],
            no_more_false=cand["ticks"]["false_alerts"] <= ref["ticks"]["false_alerts"],
            no_fewer_events=cand["events"]["hits"] >= ref["events"]["hits"],
            timely_8ms=cand["events"]["timely"]["8"] >= ref["events"]["timely"]["8"],
            timely_12ms=cand["events"]["timely"]["12"] >= ref["events"]["timely"]["12"],
        )
    return dict(
        n=len(y),
        positive=int(y.sum()),
        all=all_,
        paired=pairs,
        slices=by,
        warning_review=state,
        gates=gates,
        screen=all(all(d.values()) for d in gates.values()),
    )
