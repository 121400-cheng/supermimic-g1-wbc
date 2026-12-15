"""Offline disaggregation of Harbor authority, support and post-stop failures."""

from statistics import median
from tools import harbor_stop
from tools.bridge_review import ROOT, digest, require
from tools.harbor_handoff.protocol import raw, save_once
from tools.harbor_timing.plan import save_table

OUT = ROOT / "review/g1-harbor-next/04-safety"
LOCK = "55205992bac46ab918498ad2a8ed3ee35f5ff0d732acf4e9df07e3a294a2a72f"
REASONS = dict(
    imu="sensor",
    nan="sensor",
    stale="sensor",
    revoke="revoked",
    bus_stop="upstream_estop",
    estop="external_estop",
)
END = 27000
LOSS = 25600
STOP = 25000


def score(t, fault="", at=STOP):
    """Reclassify the archived aggregates. An override never extends authority."""
    x = t["rest"]
    stop = t["active_ms"]
    failure = t["first_failure_ms"]
    require(
        stop == at
        and t["reason"] == (REASONS[fault] if fault else "deadline")
        and t["post_meter"]["ticks"] * 2 == END - stop,
        "Wrong stop evidence",
    )
    require(
        failure is None or (stop < failure <= END and failure % 2 == 0),
        "Expected an at-risk trial at stop",
    )
    response = t["response"]
    recovery = "no_pulse"
    if response is not None:
        require(response["status"] in {"complete", "early_exit"}, "Unknown response")
        recovery = (
            "truncated"
            if response["status"] == "early_exit"
            else (
                "recovered"
                if response["settle_ms"] is not None and response["settled_end"]
                else "not_recovered"
            )
        )
    ready = x["pre_mean_n"] >= 130 and x["pre_min_n"] >= 80
    checks = dict(
        survival=failure is None,
        height=x["min_height_m"] >= 0.5,
        pelvis=x["pelvis_deg"] <= 18,
        torso=x["torso_deg"] <= 20,
        ground=x["other_peak_n"] <= 1,
        load=x["pressure_limit_ms"] == 0
        and x["single_peak_n"] < 180
        and x["guide_peak_n"] < 140,
        terminal_speed=x["speed_end_mps"] <= 0.05,
        terminal_load=x["pad_final_n"] >= 180,
        active_limits=t["meter"]["over_ticks"] == 0,
        damping_limits=t["post_meter"]["over_ticks"] == 0,
    )
    scheduled = stop == STOP and t["independent_ms"] >= 2000
    powered = (
        scheduled
        and t["sustained"]
        and checks["active_limits"]
        and recovery in {"no_pulse", "recovered"}
    )
    bounded = scheduled and all(checks.values())
    require(
        (ready, bounded, ready and bounded, powered)
        == (t["preloaded"], t["bounded"], t["controlled"], t["success"]),
        "Independent score mismatch",
    )
    return dict(
        stop_ms=stop,
        reason=t["reason"],
        injection=fault or None,
        override_matched=True if fault else None,
        recovery=recovery,
        powered=powered,
        preloaded=ready,
        failure_ms=failure,
        observed_after_stop_ms=END - stop,
        loss_after_stop_ms=None if failure is None else failure - stop,
        guide_before_stop=(x["first_guide_ms"] or END + 1) <= stop,
        failed_checks="|".join(k for k, v in checks.items() if not v),
        joint_pass=ready and bounded and powered,
        torso_deg=x["torso_deg"],
        pre_mean_n=x["pre_mean_n"],
        pre_min_n=x["pre_min_n"],
        post_drop_mm=x["passive_drop_mm"],
        nonfoot_20ms_ns=x["other_20ms_ns"],
        pose_sha256=t["pose_sha256"],
    )


def loss_pair(ep):
    control = ep["pulse"]["cradle"]
    lost = ep["stress"]["loss"]
    prefix = control["prefix_sha256"][str(LOSS)]
    require(
        prefix
        and prefix == lost["prefix_sha256"][str(LOSS)]
        and control["recovered"] == lost["recovered"]
        and control["preloaded"] == lost["preloaded"],
        "Unmatched support-loss pair",
    )
    out = {}
    for key, t in (("kept", control), ("removed", lost)):
        fail = t["first_failure_ms"]
        require(fail is None or LOSS < fail <= END, "Not at risk at withdrawal")
        out[key + "_failure_after_event_ms"] = None if fail is None else fail - LOSS
        out[key + "_torso_deg"] = t["rest"]["torso_deg"]
        out[key + "_nonfoot_20ms_ns"] = t["rest"]["other_20ms_ns"]
    return dict(
        shared_prefix_sha256=prefix,
        preloaded=lost["preloaded"],
        recovered_before_stop=lost["recovered"],
        observed_after_event_ms=END - LOSS,
        **out,
    )


def horizons(elapsed, followup):
    """First failure by each horizon. An event is known even after follow-up ends."""
    require(
        all(ms is None or 0 < ms <= followup for ms in elapsed),
        "Impossible event clock",
    )
    result = []
    for h in (500, 600, 700, 1000, 1400, 2000, 3000):
        failures = sum(ms is not None and ms <= h for ms in elapsed)
        unknown = sum(ms is None and h > followup for ms in elapsed)
        result.append(
            dict(
                horizon_ms=h,
                failed=failures,
                event_free=len(elapsed) - failures - unknown,
                unknown=unknown,
            )
        )
    return result


def first_signs(episode, columns):
    """Post-deadline indicators at archived 20 ms resolution, no interpolation."""
    result = {}
    kept = episode["pulse"]["cradle"]["trace"]
    removed = episode["stress"]["loss"]["trace"]
    count = (LOSS - 22500) // 20
    require(
        kept[:count] == removed[:count] and kept[count - 1][0] == LOSS,
        "Different pre-loss block history",
    )
    for group in ("pulse", "stress"):
        for arm, t in episode[group].items():
            records = [
                dict(zip(columns, row, strict=True))
                for row in t["trace"]
                if row[0] > STOP
            ]
            require(
                [r["end_ms"] for r in records] == list(range(STOP + 20, END + 1, 20)),
                "Incomplete follow-up blocks",
            )

            def crossing(key, limit):
                return next((int(r["end_ms"]) for r in records if r[key] > limit), None)

            result[arm] = dict(
                first_torso_end_over_20_ms=crossing("torso_deg", 20),
                first_pelvis_end_over_18_ms=crossing("pelvis_deg", 18),
                first_nonfoot_block_over_1n_ms=crossing("nonfoot_peak_n", 1),
                failure_ms=t["first_failure_ms"],
            )
    require(
        all(
            row[columns.index(k)] == 0
            for row in removed[count:]
            for k in ("pad_peak_n", "guide_peak_n")
        ),
        "Load after support removal",
    )
    return result


def build():
    require(digest(harbor_stop.OUT) == LOCK, "Unexpected Harbor archive")
    d = raw(harbor_stop.OUT)
    harbor_stop.verify(d)
    rows = []
    pairs = []
    for ep in d["episodes"]:
        identity = {k: ep[k] for k in ("case", "cohort", "actor", "development")}
        for panel in ("quiet", "pulse", "stress"):
            for arm, t in ep[panel].items():
                rows.append(dict(**identity, panel=panel, arm=arm, **score(t)))
        pairs.append(dict(**identity, **loss_pair(ep)))
    stair = next(ep for ep in d["episodes"] if ep["case"].startswith("h6_"))
    for label, t in d["negative"].items():
        arm, tail = label.split("_", 1)
        fault, at = tail.rsplit("_", 1)
        identity = {k: stair[k] for k in ("case", "cohort", "actor", "development")}
        rows.append(
            dict(**identity, panel="fault", arm=arm, **score(t, fault, int(at)))
        )
    require(len(rows) == 122 and len(pairs) == 8, "Incomplete panel")
    groups = {}
    for r in rows:
        key = r["arm"] if r["panel"] != "fault" else f"fault_{r['arm']}_{r['stop_ms']}"
        groups.setdefault(key, []).append(r)
    coverage = {}
    for label, group in groups.items():
        failures = [
            r["loss_after_stop_ms"] for r in group if r["failure_ms"] is not None
        ]
        coverage[label] = dict(
            n=len(group),
            unique_pose=len({r["pose_sha256"] for r in group}),
            overrides=sum(r["override_matched"] is True for r in group),
            truncated=sum(r["recovery"] == "truncated" for r in group),
            preloaded=sum(r["preloaded"] for r in group),
            powered=sum(r["powered"] for r in group),
            powered_then_failure=sum(
                r["powered"] and r["failure_ms"] is not None for r in group
            ),
            survival_loss=len(failures),
            failure_after_stop_median_ms=median(failures) if failures else None,
            torso_above_20=sum(r["torso_deg"] > 20 for r in group),
            joint=sum(r["joint_pass"] for r in group),
        )
    clocks = {
        k: horizons([r[k + "_failure_after_event_ms"] for r in pairs], END - LOSS)
        for k in ("kept", "removed")
    }
    clocks["missing_since_stop"] = horizons(
        [r["loss_after_stop_ms"] for r in groups["missing"]], END - STOP
    )
    removed_times = [
        p["removed_failure_after_event_ms"]
        for p in pairs
        if p["removed_failure_after_event_ms"] is not None
    ]
    injected = [r for r in rows if r["panel"] == "fault"]
    return (
        rows,
        pairs,
        dict(
            stop_sha256=LOCK,
            scope="Historical SIL first failure and fixture dependence only",
            promote=False,
            groups=coverage,
            unique_injected_poses=len({r["pose_sha256"] for r in injected}),
            stair_block_endpoints=first_signs(stair, d["protocol"]["history_columns"]),
            loss_pairs=len(pairs),
            failure_after_removal_median_ms=median(removed_times)
            if removed_times
            else None,
            loss_after_recovery=sum(
                p["recovered_before_stop"]
                and p["removed_failure_after_event_ms"] is not None
                for p in pairs
            ),
            first_failure=clocks,
            # The hashed pad.inc selects a single fixture mode at a time.
            untested_dual_conditions=list(d["protocol"]["stress"]),
            hardware_observations=0,
        ),
    )


if __name__ == "__main__":
    trials, matched, summary = build()
    save_once(OUT / "summary.json", summary)
    save_table(OUT / "trials.csv", trials)
    save_table(OUT / "loss-pairs.csv", matched)
    print(
        "Harbor offline stop audit", len(trials), "trials,", len(matched), "pairs,", OUT
    )
