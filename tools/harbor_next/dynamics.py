"""Paired centroidal response and strictly pre-impact contact diagnostics."""

import numpy as np

from tools.bridge_review import require, digest
from tools.harbor_next import protocol as p
from tools.harbor_handoff.protocol import raw, save_once
from tools.harbor_timing.plan import save_table

OUT = p.DYNAMICS


def mm(x):
    return round(float(np.linalg.norm(x)) * 1000, 6)


def support(fz):
    hit = fz > 60
    count = np.convolve(hit.astype(int), np.ones(7, dtype=int))[: len(hit)]
    return hit & (count >= 5)


def phases(r, length):
    with np.load(p.OUT / r["trace"], allow_pickle=False) as data:
        a, b = [support(data[s + "_support_fz"]) for s in ("left", "right")]
    return (a.astype(int) + 2 * b)[p.EDGE - 1 : p.EDGE - 1 + length]


def transitions(seq):
    # Suppress single-frame label flicker. Both sides must persist for >= 6 ms.
    return [
        (i, int(seq[i - 1]), int(seq[i]))
        for i in range(3, len(seq) - 2)
        if seq[i - 1] != seq[i]
        and (seq[i - 3 : i] == seq[i - 1]).all()
        and (seq[i : i + 3] == seq[i]).all()
    ]


def pair_events(a, b):
    # Only reciprocal, unique matches of the very same transition within 20 ms.
    x, y = transitions(a), transitions(b)
    pairs = [
        (i, j, old, new)
        for i, old, new in x
        for j, u, v in y
        if (u, v) == (old, new) and abs(i - j) <= 10
    ]
    return [
        p
        for p in pairs
        if sum(q[0] == p[0] for q in pairs) == 1
        and sum(q[1] == p[1] for q in pairs) == 1
    ]


def observation(a, b, i, j):
    return dict(
        base_ms=2 * (i + p.EDGE),
        test_ms=2 * (j + p.EDGE),
        com_mm=mm(a[i, :3] - b[j, :3]),
        pelvis_z_mm=round(float(b[j, 9] - a[i, 9]) * 1000, 6),
        h_diff=round(float(np.linalg.norm(b[j, 6:9] - a[i, 6:9])), 7),
        left_rear_mm=round(float(b[j, 10] - a[i, 10]), 6),
        right_rear_mm=round(float(b[j, 14] - a[i, 14]), 6),
    )


def midpoints(z):
    # Only compare continuous plane intersections at both endpoints and midpoint.
    total = 0
    lowest = []
    for col, mid in ((13, 18), (17, 19)):
        valid = (
            np.isfinite(z[:-1, col]) & np.isfinite(z[1:, col]) & np.isfinite(z[1:, mid])
        )
        total += int(valid.sum())
        lowest.extend(
            (np.minimum(z[:-1, col], z[1:, col]) - z[1:, mid])[valid].tolist()
        )
    return dict(
        intersecting_intervals=total,
        mid_deeper=sum(v > 1e-8 for v in lowest),
        extra_depth_mm=round(max([0.0, *lowest]), 7),
    )


def report():
    epochs = []
    alignment = []
    forecasts = []
    scans = []
    for key in p.GROUPS:
        meta = raw(OUT / f"{key}.json")
        require(
            meta["source"] == digest(p.HERE / "kinematics.py")
            and meta["key"] == key
            and meta["sha256"] == digest(OUT / f"{key}.npz"),
            "Reconstruction drift",
        )
        with np.load(OUT / f"{key}.npz", allow_pickle=False) as f:
            kin = {arm: f[arm] for arm in p.ARMS}
        a = kin["noop"]
        base = raw(p.OUT / f"{key}-noop.json")
        phase = phases(base, len(a))
        anchor = base["child"]["receipts"][0][0] - p.EDGE
        for arm, z in kin.items():
            path = p.OUT / f"{key}-{arm}.json"
            r = raw(path)
            require(
                digest(path) == meta["inputs"][arm]
                and digest(p.OUT / r["trace"]) == r["sha256"],
                "Input changed",
            )
            expected = min([2800, r["child"]["score"]["ticks"], *r["child"]["walls"]])
            require(
                len(z) == expected - p.EDGE + 1
                and np.array_equal(a[: anchor + 1], z[: anchor + 1], equal_nan=True),
                "Different common prefix or censored horizon",
            )
            name = "base" if arm == "noop" else arm
            info = dict(gap_mm=key, arm=name)
            bphase = phases(r, len(z))
            scans.append(dict(**info, pre_end_ms=2 * expected, **midpoints(z)))
            # Pre-write state. All subsequent predictions use the common prefix only.
            for ms in (50, 200, 500, 1000):
                index = anchor + ms // 2
                if index >= len(z):
                    continue
                forecasts.append(
                    dict(
                        **info,
                        origin_ms=2 * (p.EDGE + anchor),
                        horizon_ms=ms,
                        hold_error_mm=mm(z[index, :3] - a[anchor, :3]),
                        velocity_error_mm=mm(
                            z[index, :3] - a[anchor, :3] - ms * 0.001 * a[anchor, 3:6]
                        ),
                    )
                )
            if arm == "noop":
                continue
            n = min(len(a), len(z))
            changes = np.flatnonzero(phase[:n] != bphase[:n])
            pairs = pair_events(phase[:n], bphase[:n])
            for i, j, u, v in pairs:
                alignment.append(
                    dict(
                        **info,
                        from_support=u,
                        to_support=v,
                        **observation(a, z, i, j),
                        same_time_com_mm=mm(a[i, :3] - z[i, :3]),
                    )
                )
            first = 2 * (changes[0].item() + p.EDGE) if len(changes) else None
            for ms in (50, 200, 500, 1000, 2000, "last"):
                idx = n - 1 if ms == "last" else anchor + ms // 2
                if idx >= n:
                    continue
                epochs.append(
                    dict(
                        **info,
                        after_first_write_ms=ms,
                        first_support_diff_ms=first,
                        base_support=int(phase[idx]),
                        test_support=int(bphase[idx]),
                        **observation(a, z, idx, idx),
                    )
                )
    return epochs, alignment, forecasts, scans


def summary(epochs, alignment, forecasts, scans):
    return dict(
        velocity_error_median_mm={
            str(ms): round(
                float(
                    np.median(
                        [
                            r["velocity_error_mm"]
                            for r in forecasts
                            if r["horizon_ms"] == ms and r["arm"] == "base"
                        ]
                    )
                ),
                6,
            )
            for ms in (50, 200, 500, 1000)
        },
        events=len(alignment),
        fixed_samples=len(epochs),
        interval_count=sum(r["intersecting_intervals"] for r in scans),
        mid_deeper=sum(r["mid_deeper"] for r in scans),
        max_extra_depth_mm=max(r["extra_depth_mm"] for r in scans),
        scope="Three base trajectories. Post-step pose, backward velocity estimate. No force interpolation.",
    )


if __name__ == "__main__":
    tables = report()
    for name, rows in zip(
        ["epochs", "events", "forecast", "sweep"], tables, strict=True
    ):
        save_table(OUT / (name + ".csv"), rows)
    result = summary(*tables)
    save_once(OUT / "summary.json", result)
    print(result)
