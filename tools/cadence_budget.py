"""Cadence post hoc timing budget. No model refit and no change to the frozen screen."""

from pathlib import Path
import numpy as np
from tools import eval_cadence as ev
from tools import report_pivot as pv
from tools.step_data import check, sha
from tools.servo_stress import require
from tools.train_step import write_json

REPORT = ev.REVIEW / "budget.json"
FIELDS = (
    "at_send",
    "at_receive",
    "raw_candidate",
    "filtered_candidate",
    "raw_alarm",
    "filtered_alarm",
    "raw_delivery",
    "filtered_delivery",
    "raw_aligned",
    "filtered_aligned",
)


def windows(touches, sample, first_rx, raw_scores, learned, pulses):
    """Use tick k = time of integration k-1's result. Sentinel n means missing packet."""
    n = len(sample)
    require(
        touches.shape == (n, 2)
        and np.all((sample >= 0) & (sample <= np.arange(n)))
        and np.all((first_rx >= np.arange(n)) & (first_rx <= n)),
        "Invalid timing budget",
    )
    for foot in (0, 1):
        ticks = np.flatnonzero(touches[:, foot]) + 1
        if not len(ticks):
            continue
        for contacts in np.split(ticks, np.flatnonzero(np.diff(ticks) > 20) + 1):
            # Last integration can be seen in the log without another decision.
            active = np.zeros(n + 1, bool)
            active[contacts] = True
            active[n] = False
            send = contacts[contacts < n]
            observed = active[sample[send]]
            delivered = active[first_rx[send]]
            aligned = observed & delivered
            score = raw_scores[send, foot]
            candidate = (score >= np.float32(0.80)) & (
                (score - raw_scores[send, 1 - foot]) > np.float32(0.20)
            )
            out = dict(
                foot=foot,
                start_ms=int(2 * contacts[0]),
                end_ms=int(2 * contacts[-1]),
                span_ms=int(2 * (contacts[-1] - contacts[0] + 1)),
                at_send=bool(observed.any()),
                at_receive=bool(aligned.any()),
                raw_candidate=bool((aligned & candidate).any()),
                filtered_candidate=bool(
                    (aligned & candidate & (learned[send, foot] >= 0.50)).any()
                ),
            )
            for gate, hits in pulses.items():
                hit = hits[send] == foot
                out[gate + "_alarm"] = bool(hit.any())
                out[gate + "_delivery"] = bool((hit & delivered).any())
                out[gate + "_aligned"] = bool((hit & aligned).any())
                require(
                    not out[gate + "_aligned"] or out[gate + "_candidate"],
                    "Inconsistent threshold",
                )
            yield out


def totals(rows):
    return dict(n=len(rows), **{k: sum(r[k] for r in rows) for k in FIELDS})


def build(root=ev.ROOT):
    audit = ev.read(root.parent / "audit.json")
    check(root / "summary.json", audit["summary_sha256"])
    log = ev.read(root / "summary.json")
    result = []
    selected = [
        r
        for r in log["episodes"]
        if r["actor"][:-3] == "relay" and r["group"] in ("primary", "noise")
    ]
    require(
        len(selected) == len({(r["actor"], r["case"]) for r in selected}) == 30,
        "Wrong shadow subset",
    )
    for r in selected:
        for k in ("csv", "diag"):
            check(root / r[k], r[k + "_sha256"])
        p = pv.read(
            root / r["csv"],
            (
                "t",
                "policy_seq",
                "applied_seq",
                "stop",
                "packet_seq",
                "send_age_us",
                "left_wall",
                "right_wall",
            ),
        )
        d = pv.read(
            root / r["diag"],
            (
                "tick",
                "seq",
                "sensor_us",
                "cut",
                "bias",
                "phase",
                "holding_backup",
                "score_l",
                "score_r",
                "prob_l",
                "prob_r",
                "raw",
                "filtered",
            ),
        )
        _, rx, src = pv.packets(p, d)
        n = r["ticks"]
        first_rx = np.full(n, n, dtype=int)
        np.minimum.at(first_rx, src, rx)
        require(np.all(d["sensor_us"] % 2000 == 0), "Sub-tick sample")
        walls = np.column_stack((p["left_wall"], p["right_wall"])) > 0
        raw = np.column_stack((d["score_l"], d["score_r"])).astype(np.float32)
        learned = np.column_stack((d["prob_l"], d["prob_r"])).astype(np.float32)
        gates = {g: d[g] for g in ("raw", "filtered")}
        events = list(
            windows(
                walls,
                (d["sensor_us"] / 2000).astype(int),
                first_rx,
                raw,
                learned,
                gates,
            )
        )
        for g in gates:
            expected = pv.events(walls, d[g], rx, src)
            require(
                len(events) == expected["events"]
                and sum(e[g + "_alarm"] for e in events) == expected["detected"]
                and sum(e[g + "_delivery"] for e in events) == expected["delivered"],
                "Event alignment",
            )
        for e in events:
            result.append(
                dict(
                    actor=r["actor"],
                    case=r["case"],
                    chain="noise" if r["group"] == "noise" else r["profile"],
                    **e,
                )
            )
    stats = {}
    for chain in ("all", "clean", "combined", "noise", "delayed"):
        rows = [
            e
            for e in result
            if chain in ("all", e["chain"])
            or (chain == "delayed" and e["chain"] != "clean")
        ]
        stats[chain] = dict(
            all=totals(rows), short=totals([e for e in rows if e["span_ms"] <= 10])
        )
    return dict(
        summary_sha256=audit["summary_sha256"],
        script_sha256=sha(Path(__file__)),
        scope="Post hoc, 30 Relay trajectories. Same foot, 40 ms grouping, holes excluded. Start/end are observed sample instants. "
        "At send requires simultaneous event membership at sampled state and decision. At receive adds the first packet receipt. "
        "This is an opportunity count for strict reactive same-contact feedback with perfect sensing, no inference cost, "
        "no refractory period or motor rise time. It is not a bound on predictive control. "
        "Candidates apply score thresholds only within this opportunity. Alarms use decision time, delivery also requires a "
        "matching receipt, aligned further requires a matching sensor timestamp. Short spans include both endpoint samples.",
        stats=stats,
        events=result,
    )


if __name__ == "__main__":
    report = build()
    write_json(REPORT, report)
    for chain in ("all", "clean", "delayed"):
        print(chain, report["stats"][chain])
