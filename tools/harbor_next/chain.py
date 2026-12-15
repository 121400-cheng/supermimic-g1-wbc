"""Audit asynchronous deadlines separately from packet clocks in two SIL forks."""

from collections import Counter
import math
from statistics import median

from tools import harbor_time_review as rt
from tools.bridge_review import ROOT, digest, require
from tools.harbor_fork import compare as fork
from tools.harbor_handoff.protocol import raw, save_once
from tools.harbor_timing.plan import csv_bytes, save_table

OUT = ROOT / "review/g1-harbor-next/03-chain"
LIMIT = 10000  # microseconds, request to read
TICK = 2000


def request(event):
    """First cumulative wall-clock crossing. Logical age is a separate gate."""
    rt.verify_event(event)
    if "drop" not in event:
        return dict(
            phase="unread",
            wall_us=None,
            residual_us=None,
            headroom_us=None,
            logical_over=None,
            solve_over=None,
            cpu_over=None,
        )
    wall = round(event["wall_ms"] * 1000, 3)
    parts = [event[k] for k in ("queue_us", "solve_us", "read_us")]
    require(
        all(math.isfinite(v) and v >= 0 for v in [wall, *parts, event["cpu_us"]]),
        "Invalid time",
    )
    rest = round(wall - sum(parts), 3)
    require(rest >= -0.01, "Inconsistent time ledger")
    phase = "within"
    if wall > LIMIT:
        phase = "unassigned"
        for i, name in enumerate(("queue", "solve", "read"), 1):
            if round(sum(parts[:i]), 3) > LIMIT:
                phase = name
                break
    return dict(
        phase=phase,
        wall_us=wall,
        residual_us=rest,
        headroom_us=round(LIMIT - wall, 3),
        logical_over=event["age_ms"] > 10,
        solve_over=event["solve_us"] > LIMIT,
        cpu_over=event["cpu_us"] > LIMIT,
    )


def async_review():
    ref = rt.review()
    require(ref == raw(rt.OUT / "time_summary.json"), "Async baseline drift")
    ledger, episodes = [], []
    for window in ("busy", "live", "spot"):
        for r in raw(rt.OUT / f"time_{window}.json")["rows"]:
            series = [request(e) for e in r["requests"]]
            bad = Counter(a["phase"] for a in series)
            key = dict(window=window, case=r["key"], mode=r["mode"])
            late = r["timing_us"]["deadline"]["over"]
            require(
                r["timing_us"]["deadline"]["n"] == r["ticks"] > 0, "Servo denominator"
            )
            episodes.append(
                dict(
                    **key,
                    ticks=r["ticks"],
                    servo_late=late,
                    **r["late"],
                    posts=len(series),
                    unread=bad["unread"],
                    admitted=sum(e.get("drop") == 0 for e in r["requests"]),
                    wall_over=len(series) - bad["within"] - bad["unread"],
                    repeat_packet=r["repeat_packet"],
                    holding_backup=r["holding_backup"],
                    stop=r["stop"],
                    fall=r["fall"],
                    passed=r["passed"],
                    clean=r["clean_pass"],
                )
            )
            for e, a in zip(r["requests"], series, strict=True):
                ledger.append(
                    dict(
                        **key,
                        tick=e["tick"],
                        signature=e.get("signature"),
                        drop=e.get("drop"),
                        logical_ms=e.get("age_ms"),
                        queue_us=e.get("queue_us"),
                        cpu_us=e.get("cpu_us"),
                        solve_us=e.get("solve_us"),
                        read_us=e.get("read_us"),
                        **a,
                    )
                )
    return episodes, ledger


def crossing_delays(rows):
    """First observed packet at least as recent as each send, on the paired horizon."""
    require(bool(rows), "Empty trace")
    start = int(rows[0]["tick"])
    delays = []
    superseded = 0
    last = 0
    for i, r in enumerate(rows):
        sent = int(r["packet"]) - 1
        require(
            last <= sent <= start + i
            and int(r["tick"]) == start + i
            and int(r["sent"]) == sent * TICK,
            "Packet order",
        )
        last = sent
        while start + len(delays) <= sent:
            superseded += int(start + len(delays) < sent)
            delays.append((i - len(delays)) * TICK)
    return delays, superseded


def score(values, lead):
    require(values and lead >= 0, "No observed crossings")
    return dict(
        lead_us=lead,
        mae_us=round(sum(abs(x - lead) for x in values) / len(values), 3),
        late=sum(x > lead for x in values),
        over_one_tick_late=sum(x > lead + TICK for x in values),
        worst_late_us=max(0, max(values) - lead),
    )


def fork_audit(path):
    data = raw(path / "shadow.json")
    a, b = (
        fork.trace(path, "shadow", label, data[label]) for label in ("normal", "child")
    )
    n = min(len(a), len(b))
    x, y = a[:n], b[:n]
    start = int(x[0]["tick"])
    for rows in (x, y):
        fork.packets(rows, start, start + n)
    require(
        all(
            all(r[key] == t[key] for key in ("packet", "now", "sent", "rx_source"))
            for r, t in zip(x, y, strict=True)
        ),
        "Paired clock drift",
    )

    def first(key):
        return next(i for i, (r, t) in enumerate(zip(x, y)) if r[key] != t[key])

    tx, rx, applied = map(first, ("tx", "rx", "applied"))
    src = int(x[rx]["packet"]) - 1 - start
    require(
        tx <= src <= rx <= applied and x[src]["tx"] != y[src]["tx"], "Unlinked event"
    )
    delays, superseded = crossing_delays(x)
    require(
        delays[tx] == TICK * (rx - tx), "Prior qualifying packet carried no divergence"
    )
    age = [int(r["now"]) - int(r["rx_source"]) for r in x]
    packet_age = [int(r["now"]) - int(r["sent"]) for r in x]
    return dict(
        common_ticks=n,
        unpaired_ticks=[len(a) - n, len(b) - n],
        skipped_sends=superseded,
        censored_sends=n - len(delays),
        observed_sends=len(delays),
        policy_age_us=[min(age), int(median(age)), max(age)],
        packet_age_us=[min(packet_age), int(median(packet_age)), max(packet_age)],
        rx_differs_from_applied_ticks=[
            sum(r["rx"] != r["applied"] for r in z) for z in (x, y)
        ],
        crossing_histogram_us={str(k): v for k, v in sorted(Counter(delays).items())},
        first_difference=dict(
            fork_tick=start,
            first_tx_tick=start + tx,
            selected_tx_tick=start + src,
            first_rx_tick=start + rx,
            first_applied_tick=start + applied,
            planning_read_to_applied_us=TICK * applied,
            tx_change_to_rx_us=TICK * (rx - tx),
            selected_tx_to_rx_us=packet_age[rx],
            policy_age_us=age[rx],
        ),
    ), delays


def audit():
    episodes, ledger = async_review()
    table, verification = fork.compare()
    require(
        verification == raw(fork.OUT / "verification.json")
        and csv_bytes(table) == (fork.OUT / "comparison.csv").read_bytes(),
        "Fork drift",
    )
    arms, values = {}, {}
    for gap, path in (("267", fork.OUT.parent), ("262", fork.OUT)):
        arms[gap], values[gap] = fork_audit(path)
    for gap, other in (("267", "262"), ("262", "267")):
        arms[gap]["nominal"] = score(values[gap], 12000)
        arms[gap]["other_case_median"] = score(values[gap], int(median(values[other])))
    counts = []
    for window in ("busy", "live", "spot"):
        for mode in rt.MODES:
            rows = [r for r in ledger if r["window"] == window and r["mode"] == mode]
            runs = [r for r in episodes if r["window"] == window and r["mode"] == mode]
            counts.append(
                dict(
                    window=window,
                    mode=mode,
                    episodes=len(runs),
                    ticks=sum(r["ticks"] for r in runs),
                    misses=sum(r["servo_late"] for r in runs),
                    stop=sum(r["stop"] for r in runs),
                    posts=len(rows),
                    crossings=dict(Counter(r["phase"] for r in rows)),
                    solver_under_but_wall_over=sum(
                        r["solve_over"] is False and r["wall_us"] > LIMIT for r in rows
                    ),
                )
            )
    sources = [
        rt.OUT / f"time_{k}.json" for k in ("fixed", "live", "busy", "spot", "summary")
    ]
    sources.extend([fork.OUT / "verification.json", fork.OUT.parent / "alignment.json"])
    summary = dict(
        sources={p.relative_to(ROOT).as_posix(): digest(p) for p in sources},
        async_windows=counts,
        fixed_clock_forks=arms,
        scope="Separate experiments. Physical actuator delay and end-to-end wall time unavailable.",
    )
    return summary, episodes, ledger


if __name__ == "__main__":
    result, episodes, requests = audit()
    save_once(OUT / "summary.json", result)
    save_table(OUT / "episodes.csv", episodes)
    save_table(OUT / "requests.csv", requests)
    print(
        len(episodes),
        "episodes,",
        len(requests),
        "requests,",
        len(result["fixed_clock_forks"]),
        "forks",
    )
