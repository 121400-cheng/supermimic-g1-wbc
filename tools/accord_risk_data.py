"""Read only the first committed strategy prefix, then audit separate outcome labels."""

from __future__ import annotations

from collections import deque
import csv
from hashlib import sha256
import io
from pathlib import Path

import numpy as np

from tools import eval_pact as pact
from tools.arc_toe import columns
from tools.servo_stress import require
from tools.step_data import check
from tools.strata_slew import channels, count

HISTORICAL = "a5b827cf81bdfdf39f77b8c303497a09d0277ff1cf7b6f45668a1b2491d515d2"
FACTORIAL = "b5b270858de3f26f3047e249f5cf24e1f62b6e8dae8b5cc09b187831cc597422"
ARMS = ("contact", "csend", "clisten", "fusion")
FEATURES = "fore_mm drift_mm tilt_rad hazard slow next_risk vx600 pair_p chosenZ extension rise eta mix supportProb loadRatio policy_age_ms".split()
HISTORY = ("mean_age_ms", "std_age_ms", "held_fraction")
SCALE = np.array(
    [
        7.0,
        38.0,
        0.15,
        0.36,
        0.38,
        0.4,
        0.17,
        0.10,
        14.0,
        0.012,
        18.0,
        29.0,
        0.32,
        0.33,
        0.68,
        10.0,
    ]
)
AGE_SCALE = np.array([4.0, 1.5, 0.25])
KEYS = ("above950", "forced600", "after_high")
TARGETS = ("fall", "fail", "jump950", "forced600")


def features(first_diag_row, previous_50_rows):
    """Controller quantities before transmission and completed earlier receipts only."""
    i = int(first_diag_row["tick"])
    history = list(previous_50_rows)
    require(
        len(history) == 50
        and [int(s["tick"]) for s in history] == list(range(i - 50, i)),
        "Need the preceding 50 ticks",
    )
    age = np.array([float(s["arrival_ms"]) for s in history])
    fresh = np.array([int(s["fresh"]) for s in history])
    require(
        np.all((age >= 0) & (age <= 24)) and np.isin(fresh, [0, 1]).all(),
        "Unavailable or invalid past packet age",
    )
    query = [float(first_diag_row[k]) for k in FEATURES] + [
        float(age.mean()),
        float(age.std()),
        float(1 - fresh.mean()),
    ]
    require(np.isfinite(query).all(), "Nonfinite input")
    return query


def decision(raw):
    previous = deque(maxlen=50)
    for row in csv.DictReader(io.StringIO(raw.decode("ascii"))):
        if int(row["stage"]):
            require(
                int(row["trigger"]) == int(row["leg"]) == int(row["adaptive"]) >= 0
                and not int(row["skip"])
                and not float(row["elapsed"])
                and int(row["wrenchOn"])
                and not int(row["riskOn"]),
                "Not an unpenalized Contact plan",
            )
            return dict(
                tick=int(row["tick"]),
                foot=int(row["leg"]),
                variant=int(row["variant"]),
                x=features(row, previous),
            )
        previous.append(row)
    return None


def telemetry(raw, ticks):
    keys = "tick packet receiving leg in_h in_k in_a out_h out_k out_a".split()
    d = columns(raw, keys)
    require(
        np.array_equal(d["tick"], np.arange(ticks))
        and np.all(d["packet"] <= d["tick"] + 1)
        and np.all((d["receiving"] <= 0) | (d["packet"] > 0)),
        "Bad packet clock",
    )
    return count(channels(d, "in"), channels(d, "out"))


def read_run(r, root):
    def read(key):
        raw = (root / r[key]).read_bytes()
        require(sha256(raw).hexdigest() == r[key + "_sha256"], "Changed " + key)
        return raw

    diag = read("diag")
    q = decision(diag)
    poses = read("pose")
    state = read("csv").splitlines()
    n = r["ticks"]
    require(
        len(poses) == (n + 1) * 37 * 8 and len(state) == n + 1, "Bad physics timeline"
    )
    i = q["tick"] if q else n
    # Pose i precedes the candidate. Physics row i follows its transmission.
    h = sha256(poses[: (i + 1) * 37 * 8])
    h.update(b"\n".join(state[: i + 1]))
    t = telemetry(diag, n)
    entry = dict(
        fall=bool(r["fall"]),
        passed=bool(r["passed"]),
        above950=t["above950"],
        forced600=t["forced600"],
        after_high=t["above600"],
    )
    return dict(plan=q, prefix=h.hexdigest(), entry=entry)


def outcome(info):
    return [
        int(info["fall"]),
        int(not info["passed"]),
        int(info["above950"] > 0),
        int(info["forced600"] > 0),
    ]


def match(runs):
    first = runs["contact"]
    require(
        all(
            item["plan"] == first["plan"] and item["prefix"] == first["prefix"]
            for item in runs.values()
        ),
        "Mismatched pre-transmission trajectory",
    )
    return dict(prefix=first["prefix"], plan=first["plan"])


def history():
    root = pact.ROOT
    check(root / "summary.json", HISTORICAL)
    data = pact.read(root / "summary.json")
    check(root / "matrix.json", data["matrix_sha256"])
    audit = pact.read(root.parent / "audit.json")
    path = pact.REVIEW / "interaction.json"
    check(path, FACTORIAL)
    factors = pact.read(path)
    check(Path("tools/pact_interaction.py"), factors["source_sha256"])
    check(
        pact.REVIEW / "contact.json",
        "42f9bea7939a563eb1cb996729bd7058a0901a9e96cb8cbdf129fe8718e5a728",
    )
    comparison = pact.read(pact.REVIEW / "contact.json")
    require(
        data["complete"]
        and factors["repeated"]
        and audit["native_regenerated"]
        and factors["matrix_sha256"] == data["matrix_sha256"] == audit["matrix_sha256"]
        and audit["summary_sha256"] == comparison["summary_sha256"] == HISTORICAL,
        "Unsigned historical study",
    )
    ref = {(r["actor"], r["case"]): r for r in data["episodes"]}
    scores = {(r["case"], r["seed"]): r["arms"] for r in comparison["rows"]}
    pairs = []
    for row in factors["rows"]:
        case = row["case"]
        seed = row["seed"]
        runs = {}
        streams = []
        outcomes = []
        for arm in ARMS:
            trial = row[arm]
            if arm in ("contact", "fusion"):
                base = ref[arm + "_" + seed, case]
                require(
                    base["group"] == row["group"]
                    and base["group"] in pact.GROUPS
                    and all(
                        base[k] == trial[k]
                        for k in (*pact.HASHES.values(), "ticks", "fall", "passed")
                    ),
                    "Broken parent identity",
                )
                runs[arm] = read_run(base, root)
                entry = runs[arm]["entry"]
                require(
                    all(scores[case, seed][arm][k] == v for k, v in entry.items()),
                    "Broken parent telemetry",
                )
            else:
                # Repeated historical harness checked the physical pose prefix
                # against Contact and measured installed packets on both endpoints.
                entry = trial
            streams.append([entry[k] for k in KEYS])
            outcomes.append(outcome(entry))
        pairs.append(
            dict(
                case=case,
                course=base["course"],
                seed=seed,
                group=row["group"],
                **match(runs),
                y=outcomes,
                counts=streams,
            )
        )
    require(
        len(pairs) == len({(p["case"], p["seed"]) for p in pairs}) == 50
        and len({p["course"] for p in pairs}) == 5,
        "Incomplete factorial",
    )
    return pairs, data["matrix_sha256"]
