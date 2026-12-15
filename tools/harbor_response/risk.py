"""Out-of-geometry warning study on frozen SIL evidence. Never applies controls."""

from hashlib import sha256

import numpy as np

from tools.bridge_review import ROOT, digest, require
from tools.harbor_handoff.protocol import raw, save_once
from tools.harbor_next import dynamics
from tools.harbor_next import protocol as source
from tools.harbor_timing.plan import save_table

OUT = ROOT / "review/g1-harbor-response/03-risk"
LOCK = "7c564c02377c6c6dc1025de49f596968bb692367ffdfdddeccd264acd0cda695"
KIN = {
    "262": "14154c78443d2c727e48ae89207863575e8a2a3f7bc64e587d25a57fc0bdba00",
    "267": "99b35509850058665edf4aece4f7aee6d73197bee0d9e3d322ccd72e5102978e",
    "271": "d33858e1eaa15730fd4b20f6d8bb7601edfcbc007bf5c8d8cce7cccfadbe6b18",
}
ALLOWANCE_MS = 16


def features(q):
    """Pelvis tilt proxy only. Values at k depend exclusively on samples <= k."""
    require(
        q.ndim == 2 and q.shape[1] == 4 and len(q) >= 100, "Need 100 quaternion samples"
    )
    require(
        np.isfinite(q).all() and np.max(abs(np.linalg.norm(q, axis=1) - 1)) < 1e-6,
        "Invalid orientation",
    )
    # qpos free joint quaternion w,x,y,z. Rzz equals negative projected gravity z.
    cos = 1 - 2 * (q[:, 1] ** 2 + q[:, 2] ** 2)
    tilt = np.degrees(np.arccos(np.clip(cos, -1, 1)))
    rms = np.full(len(q), np.nan)
    rms[99:] = np.sqrt(np.convolve(tilt**2, np.full(100, 0.01), mode="valid"))
    trend = np.full(len(q), np.nan)
    trend[25:] = tilt[25:] + 2 * np.maximum(tilt[25:] - tilt[:-25], 0)
    return dict(tilt=tilt, rms200=rms, trend=trend)


def observable(x, entry, end, delay_ms):
    # Array x[k] was measured at 2*k ms. There is no control tick at end.
    require(
        delay_ms >= 0 and delay_ms % 2 == 0 and 0 <= entry < end <= len(x), "Bad clock"
    )
    start = entry + delay_ms // 2
    v = x[entry : end - delay_ms // 2]
    require(len(v) == end - start > 0 and np.isfinite(v).all(), "Missing history")
    return start, v


def alarm(start, x, threshold, n):
    require(
        len(x) >= n > 0 and np.isfinite(x).all() and np.isfinite(threshold),
        "Bad evidence",
    )
    first = np.flatnonzero(
        np.convolve((x > threshold).astype(int), np.ones(n, dtype=int), "valid") == n
    )
    return None if not len(first) else 2 * (start + int(first[0]) + n - 1)


def measurements():
    require(digest(OUT / "protocol.json") == LOCK, "Protocol changed")
    cfg = raw(OUT / "protocol.json")
    audit = source.OUT / "audit.json"
    require(digest(audit) == cfg["audit"], "Audit drift")
    hashes = raw(audit)["receipts"]
    rows = []
    seen = set()
    for key in cfg["geometry"]:
        for arm in cfg["arms"]:
            f = source.OUT / f"{key}-{arm}.json"
            require(digest(f) == hashes[f.name], "Receipt drift")
            trial = raw(f)
            r = trial["child"]
            rec = r["score"]
            path = source.OUT / trial["trace"]
            require(digest(path) == trial["sha256"], "Input drift")
            with np.load(path, allow_pickle=False) as archive:
                pose = archive["pose"]
            uid = rec["pose_sha256"]
            require(
                sha256(pose.tobytes()).hexdigest() == uid
                and pose.shape == (rec["ticks"] + 1, 37)
                and np.allclose(
                    pose[:, 0], np.arange(len(pose)) * 0.002, rtol=0, atol=1e-8
                ),
                "Pose or time drift",
            )
            require(
                trial["identity"]["key"] == key and trial["arm"] == arm, "Case drift"
            )
            entry = r["envelope"][0][0]
            rows.append(
                dict(
                    key=key,
                    arm=arm,
                    unique=uid not in seen,
                    entry=entry,
                    end=rec["ticks"],
                    wall=2 * (r["walls"][0] + 1) if r["walls"] else None,
                    fall=rec["fall"],
                    complete=rec["passed"],
                    trial=trial,
                    signal=features(pose[:-1, 4:8]),
                )
            )
            seen.add(uid)
    return cfg, rows


def calibration(rows, held, method, delay):
    # Fixed one-class envelope on the other two routes. Score no held inputs.
    train = [
        r
        for r in rows
        if r["key"] != held and r["unique"] and r["complete"] and not r["fall"]
    ]
    require(len({r["key"] for r in train}) == 2, "Insufficient route coverage")
    threshold = max(
        float(observable(r["signal"][method], r["entry"], r["end"], delay)[1].max())
        for r in train
    )
    return threshold, len(train)


def evaluate(rows, cfg):
    ledger = []
    for method in cfg["methods"]:
        for delay in cfg["delays_ms"]:
            for held in cfg["geometry"]:
                cap, size = calibration(rows, held, method, delay)
                for scale in cfg["scales"]:
                    bound = cap * scale
                    for r in rows:
                        if r["key"] != held:
                            continue
                        start, x = observable(
                            r["signal"][method], r["entry"], r["end"], delay
                        )
                        at = alarm(start, x, bound, cfg["debounce_samples"])
                        deadline = at + ALLOWANCE_MS if at is not None else None
                        lead = (
                            2 * r["end"] - deadline
                            if deadline is not None and r["fall"]
                            else None
                        )
                        margin = (
                            r["wall"] - deadline
                            if deadline is not None and r["wall"] is not None
                            else None
                        )
                        ledger.append(
                            dict(
                                geometry=held,
                                arm=r["arm"],
                                unique=r["unique"],
                                method=method,
                                delay_ms=delay,
                                scale=scale,
                                calibration_n=size,
                                threshold_deg=round(bound, 7),
                                peak_deg=round(float(x.max()), 7),
                                grant_ms=2 * r["entry"],
                                alarm_ms=at,
                                assumed_apply_ms=deadline,
                                first_wall_ms=r["wall"],
                                wall_margin_ms=margin,
                                end_ms=2 * r["end"],
                                fall=r["fall"],
                                end_margin_ms=lead,
                            )
                        )
    return ledger


def summary(ledger, cfg):
    out = []
    for method in cfg["methods"]:
        for delay in cfg["delays_ms"]:
            for scale in cfg["scales"]:
                subset = [
                    r
                    for r in ledger
                    if r["unique"]
                    and r["method"] == method
                    and r["delay_ms"] == delay
                    and r["scale"] == scale
                ]
                fails = [r for r in subset if r["fall"]]
                require(
                    len(fails) == 1 and len(subset) == 8, "Changed failure population"
                )
                bad = fails[0]
                false = sum(r["alarm_ms"] is not None and not r["fall"] for r in subset)
                pre = bad["wall_margin_ms"] is not None and bad["wall_margin_ms"] > 0
                hits = {
                    f"lead_ge_{ms}ms": bad["end_margin_ms"] is not None
                    and bad["end_margin_ms"] >= ms
                    for ms in cfg["horizons_ms"]
                }
                out.append(
                    dict(
                        method=method,
                        delay_ms=delay,
                        scale=scale,
                        nonfalls=len(subset) - 1,
                        false_episodes=false,
                        fall_alarm_ms=bad["alarm_ms"],
                        before_wall=pre,
                        end_margin_ms=bad["end_margin_ms"],
                        **hits,
                        screening_pass=not false and pre and hits["lead_ge_500ms"],
                    )
                )
    return out


def diagnosis(rows):
    """Post-hoc only. Never used for alarm selection or fitting."""
    fixed = []
    events = []
    for key in KIN:
        meta = source.DYNAMICS / f"{key}.json"
        path = source.DYNAMICS / f"{key}.npz"
        require(
            digest(meta) == KIN[key] and digest(path) == raw(meta)["sha256"],
            "Kinematics drift",
        )
        with np.load(path, allow_pickle=False) as f:
            kin = {arm: f[arm] for arm in source.ARMS}
        group = {r["arm"]: r for r in rows if r["key"] == key}
        for arm in ("half", "fast"):
            a, b = kin["noop"], kin[arm]
            n = min(len(a), len(b))
            trial = group[arm]["trial"]
            start = trial["first_change"]["applied"] - source.EDGE
            require(
                0 <= start < n
                and np.array_equal(a[: start + 1], b[: start + 1], equal_nan=True),
                "Different prefix",
            )
            before = min(
                x for x in [group["noop"]["wall"], group[arm]["wall"]] if x is not None
            )
            require(2 * (n - 1 + source.EDGE) < before, "Post-wall sample")
            u, v = [dynamics.phases(group[k]["trial"], n) for k in ("noop", arm)]
            changes = np.flatnonzero(u != v)
            first = 2 * (source.EDGE + int(changes[0])) if len(changes) else None
            label = dict(
                geometry=key,
                arm=arm,
                apply_ms=2 * (start + source.EDGE),
                earlier_wall_ms=before,
                first_support_difference_ms=first,
            )
            for horizon in (200, 500, 1000, 2000, "last"):
                idx = n - 1 if horizon == "last" else start + horizon // 2
                if idx >= n:
                    continue
                drift = np.linalg.norm(
                    a[start : idx + 1, 6:9] - b[start : idx + 1, 6:9], axis=1
                )
                fixed.append(
                    dict(
                        **label,
                        horizon_ms=horizon,
                        divergent_support_ticks=int(
                            np.count_nonzero(u[start : idx + 1] != v[start : idx + 1])
                        ),
                        max_h_diff=round(float(drift.max()), 7),
                        **dynamics.observation(a, b, idx, idx),
                    )
                )
            for i, j, prev, nxt in dynamics.pair_events(u, v):
                if min(i, j) <= start:
                    continue
                events.append(
                    dict(
                        **label,
                        previous=prev,
                        current=nxt,
                        **dynamics.observation(a, b, i, j),
                        same_time_h_diff=round(
                            float(np.linalg.norm(a[i, 6:9] - b[i, 6:9])), 7
                        ),
                    )
                )
    return fixed, events


def report():
    cfg, rows = measurements()
    ledger = evaluate(rows, cfg)
    scores = summary(ledger, cfg)
    fixed, events = diagnosis(rows)
    return dict(alarms=ledger, screening=scores, divergence=fixed, events=events)


if __name__ == "__main__":
    tables = report()
    for name, records in tables.items():
        save_table(OUT / f"{name}.csv", records)
    save_once(
        OUT / "checks.json",
        dict(
            protocol=LOCK,
            kinematics=KIN,
            source=digest(ROOT / "tools/harbor_response/risk.py"),
            tables={name: digest(OUT / f"{name}.csv") for name in tables},
            deployment=False,
        ),
    )
    print({k: len(v) for k, v in tables.items()})
