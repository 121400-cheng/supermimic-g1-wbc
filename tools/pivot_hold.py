"""Audit time spent holding old policy commands between observed writes."""

from hashlib import sha256
import json
from pathlib import Path

from tools import pivot_live as live

LIMIT_NS = 60_000_000


def intervals(rows):
    # Corrections may use newer sensors but never renew the parent policy timestamp.
    # Right censoring: do not extrapolate past the final recorded write or a stop.
    age_samples = []
    hazard = []
    over = 0
    longest = 0
    last = 0
    for i, r in enumerate(rows):
        if r["stop"]:
            break
        if not r["applied_seq"]:
            continue
        elapsed, remainder = divmod(r["applied_age_us"], 2_000)
        live.need(remainder == 0 and 0 <= elapsed <= i, "Invalid tick age")
        origin = i - elapsed
        if not origin:
            continue
        start = rows[origin]["begin"]
        wall_age = r["write"] - start
        live.need(wall_age >= 0 and start >= last, "Nonmonotonic observation")
        last = start
        over += wall_age >= LIMIT_NS
        age_samples.append(wall_age)
        if i + 1 == len(rows):
            continue
        end = rows[i + 1]["write"]
        live.need(end >= r["write"], "Reversed interval")
        longest = max(longest, end - start)
        expiry = start + LIMIT_NS
        if end > expiry:
            hazard.append(
                dict(
                    tick=i,
                    seq=r["applied_seq"],
                    begin_ns=max(expiry, r["write"]),
                    end_ns=end,
                    crossed_between=r["write"] < expiry,
                    age_at_write_ns=wall_age,
                )
            )
    return dict(
        samples=len(age_samples),
        over_age_ticks=over,
        max_at_write_ns=max(age_samples, default=0),
        max_before_next_ns=longest,
        over_age_ns=sum(x["end_ns"] - x["begin_ns"] for x in hazard),
        crossed_between=sum(x["crossed_between"] for x in hazard),
        intervals=hazard,
    )


def study(folder):
    report = json.loads((folder / "live.json").read_bytes())
    raw = (folder / "live.csv.gz").read_bytes()
    digest = sha256(raw).hexdigest()
    live.need(digest == report["evidence"]["live.csv.gz"], "Unknown time series")
    groups = live.decode(raw)
    live.need(
        live.summarize(groups, [r["summary"]["passed"] for r in report["episodes"]])
        == report["by_arm"],
        "Time reconstruction failed",
    )
    trials = [dict(episode=i, **intervals(rows)) for i, rows in enumerate(groups)]
    counts = {
        k: sum(t[k] for t in trials)
        for k in ("samples", "over_age_ticks", "crossed_between", "over_age_ns")
    }
    live.need(
        counts["over_age_ticks"] == report["by_arm"]["all"]["applied_at_least_60ms"]
        and counts["samples"] == report["by_arm"]["all"]["applied_ms"]["n"],
        "Clock discrepancy",
    )
    return dict(
        source_sha256=live.sha(Path(__file__)),
        timing_sha256=digest,
        limit_ns=LIMIT_NS,
        scope="Post-hoc wall-time exposure proxy if the previous policy is held between observed "
        "command writes until the next write or damping. Excludes source tick 0 and never "
        "extrapolates after the last write. The simulator itself steps on a fixed 2 ms grid.",
        episodes=trials,
        **counts,
    )


if __name__ == "__main__":
    data = study(live.OUT)
    (live.OUT / "hold.json").write_bytes((json.dumps(data, indent=2) + "\n").encode())
    for t in data["episodes"]:
        if t["over_age_ns"]:
            print({k: v for k, v in t.items() if k != "intervals"}, t["intervals"][0])
