"""Observed pre/post differences at matched contact phase. Never executes a policy."""

from pathlib import Path
import numpy as np

from tools.bridge_review import digest, require
from tools.harbor_handoff.protocol import raw, save_once
from tools.harbor_timing import plan, review

OUT = plan.OUT / "phase"
SPEC = "069fecf77523e02380bc137c8d62c53fadd49935c02c05deb6f63faaaaeb9821"


def interval(z, event, stop):
    """Find the same unloaded bout containing the request and its acceptance."""
    ms = z["ms"]
    j = int(np.searchsorted(ms, event["admit2_ms"]))
    require(
        ms[j] == event["admit2_ms"] < stop and z["support"][j] in ("L", "R"),
        "Not single support",
    )
    side = "R" if z["support"][j] == "L" else "L"
    load = z[side + "_loaded"]
    edges = np.flatnonzero(load[:j])
    require(len(edges) > 0, "Missing unload anchor")
    begin = int(edges[-1]) + 1
    require(
        begin >= 3
        and load[begin - 3 : begin].all()
        and ms[begin] < event["post_for_admit2_ms"],
        "Unstable unload anchor",
    )
    candidates = np.flatnonzero(load & (ms > ms[j]) & (ms < stop))
    end = None
    if len(candidates):
        k = int(candidates[0])
        if k + 2 < len(ms) and ms[k + 2] < stop and load[k : k + 3].all():
            end = int(ms[k])
    return side, int(ms[begin]), end


def clocks(t, trial, ref):
    foot, a, b = trial
    side, c, d = ref
    require(foot == side, "Different unloaded feet")
    shift = t + c - a
    if b is None or d is None:
        return shift, None
    require(a < b and c < d, "Invalid phase duration")
    return shift, c + (t - a) * (d - c) / (b - a)


def sample(z, t, stop):
    """Refuse interpolation across changes of support or censoring."""
    ms = z["ms"]
    if t < ms[0] or t > ms[-1] or t >= stop:
        return None
    j = int(np.searchsorted(ms, t))
    i = j if t == ms[j] else j - 1
    if ms[j] >= stop or z["support"][i] != z["support"][j]:
        return None
    u = 0 if i == j else (t - ms[i]) / (ms[j] - ms[i])
    return z["support"][i], np.array(
        [(1 - u) * z[k][i] + u * z[k][j] for k in review.SIGNALS]
    )


def compare(t, trial, ref, a, b, stop):
    fixed, phase = clocks(t, a, b)
    at = [t, fixed] if phase is None else [t, fixed, phase]
    if (
        t < a[1]
        or (a[2] is not None and t >= a[2])
        or min(at) < b[1]
        or (b[2] is not None and max(at) >= b[2])
    ):
        return None
    samples = [sample(trial, t, stop)] + [sample(ref, v, stop) for v in at]
    if any(s is None for s in samples) or len({s[0] for s in samples}) != 1:
        return None
    x, y, u, *rest = [s[1] for s in samples]
    v = rest[0] if rest else None
    return dict(
        trial_ms=t,
        watch_shift_ms=fixed,
        watch_phase_ms=phase,
        support=str(samples[0][0]),
    ), dict(
        raw=x - y,
        translation=u - y,
        after_translation=x - u,
        duration=v - u if rest else None,
        residual=x - v if rest else None,
    )


def signed(meta, pair):
    if pair is None:
        return []
    stamp, components = pair
    return [
        dict(
            **meta,
            **stamp,
            metric=k,
            **{
                col: round(float(v[i]), 10) if v is not None else None
                for col, v in components.items()
            },
        )
        for i, k in enumerate(review.SIGNALS)
    ]


def analyze(width, arm, g, series, windows):
    trial, ref = series[arm], series["hwatch"]
    e, w = g["events"][arm], g["events"]["hwatch"]
    stop = min(k for k in (e["wall_ms"], w["wall_ms"]) if k is not None)
    a, b = interval(trial, e, stop), interval(ref, w, stop)
    meta = dict(width=width, arm=arm, foot=a[0])

    def point(t):
        return compare(t, trial, ref, a, b, stop)

    decision = point(e["admit2_ms"])
    pair = dict(
        **meta,
        off_ms=a[1],
        watch_off_ms=b[1],
        on_ms=a[2],
        watch_on_ms=b[2],
        phase_available=None not in (a[2], b[2]),
        stop_exclusive_ms=stop,
        admit_ms=e["admit2_ms"],
        watch_admit_ms=w["admit2_ms"],
        watch_wall_ms=w["wall_ms"],
        wall_ms=e["wall_ms"],
        passed=e["passed"],
        clean=e["clean"],
        fall=e["fall"],
    )
    points = signed(dict(**meta, window="at_admit", offset_ms=0), decision)
    available = {}
    for dt in range(2, max(windows) + 1, 2):
        before = point(e["post_for_admit2_ms"] - dt)
        after = point(e["admit2_ms"] + dt)
        if before is None or after is None:
            continue

        def stamps(row):
            return [
                t
                for t in (
                    row[0]["trial_ms"],
                    row[0]["watch_shift_ms"],
                    row[0]["watch_phase_ms"],
                )
                if t is not None
            ]

        if (
            max(stamps(before)) >= w["post_for_admit2_ms"]
            or min(stamps(after)) <= w["admit2_ms"]
        ):
            continue
        available[dt] = (before, after)
        for label, v in (("before", before), ("after", after)):
            points.extend(signed(dict(**meta, window=label, offset_ms=dt), v))
    metrics = []
    for size in windows:
        offsets = [d for d in available if d <= size]
        for i, k in enumerate(review.SIGNALS):
            r = dict(
                **meta,
                window_ms=size,
                metric=k,
                n_pairs=len(offsets),
                offsets_ms=" ".join(map(str, offsets)),
            )
            for name in ("raw", "after_translation", "residual"):

                def rms(j):
                    vals = [available[d][j][1][name] for d in offsets]
                    if not vals or any(v is None for v in vals):
                        return None
                    return float(np.sqrt(np.mean([v[i] ** 2 for v in vals])))

                pre, post = rms(0), rms(1)
                r[name + "_before"] = pre
                r[name + "_after"] = post
                r[name + "_change"] = post - pre if pre is not None else None
            metrics.append(r)
    return pair, points, metrics


def report():
    path = OUT / "protocol.json"
    cfg = raw(path)
    parent = raw(plan.OUT / "summary.json")
    require(
        digest(path) == SPEC
        and cfg["parent"] == digest(plan.OUT / "summary.json")
        and cfg["events"] == digest(plan.OUT / "events.csv")
        and parent["analysis"] == digest(Path(review.__file__)),
        "Input changed",
    )
    spec = plan.locked()
    tables = {"pairs.csv": [], "signed.csv": [], "windows.csv": []}
    for width, g in spec["groups"].items():
        require(
            parent["receipts"][width] == digest(plan.OUT / (width + ".json")),
            "Changed trace receipt",
        )
        series, _ = review.load(width, g, spec)
        for arm in plan.ARMS[1:]:
            pair, points, metrics = analyze(width, arm, g, series, cfg["offsets_ms"])
            tables["pairs.csv"].append(pair)
            tables["signed.csv"].extend(points)
            tables["windows.csv"].extend(metrics)
    return tables


if __name__ == "__main__":
    tables = report()
    for name, rows in tables.items():
        plan.save_table(OUT / name, rows)
    save_once(
        OUT / "receipt.json",
        dict(
            analysis=digest(Path(__file__)),
            protocol=SPEC,
            tables={n: digest(OUT / n) for n in tables},
            simulations=0,
            withheld_trials=0,
            checkpoint_found=False,
            causal_effect=None,
            changed_controller=False,
        ),
    )
    print({n: len(rows) for n, rows in tables.items()})
