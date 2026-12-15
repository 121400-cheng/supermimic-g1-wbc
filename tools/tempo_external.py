"""Score already-logged Tempo forecasts on new simulated courses. No model fitting."""

from __future__ import annotations

from hashlib import sha256
import io
from pathlib import Path

import numpy as np

from tools import eval_tempo as ev
from tools import tempo_pred as model
from tools.servo_stress import require
from tools.step_data import check, sha
from tools.train_step import write_json

REPORT = ev.REVIEW / "external.json"
FIELDS = ("dx900", "vx600", "next_risk", "slow", "pair_p")
OFFSETS = np.array([600.0, 900.0])


def held_command(cmd):
    """Observation packet retains the command sampled on a 20 ms policy slot."""
    return cmd[np.arange(len(cmd)) // 10 * 10].astype("<f4")


def clock_proof():
    _, history = model.previous.load()
    ticks = 0
    for s in history:
        payload = (model.prior.HISTORY / s["csv"]).read_bytes()
        require(
            sha256(payload).hexdigest() == s["csv_sha256"],
            "Corrupt calibration reference",
        )
        cmd = columns(payload, ["cmd_vx"])[:, 0]
        require(
            np.array_equal(s["x"][:, 42], held_command(cmd)), "Command history mismatch"
        )
        ticks += len(cmd)
    return dict(episodes=len(history), ticks=ticks, exact=True)


def columns(payload, names):
    f = io.BytesIO(payload)
    header = f.readline().decode("ascii").strip().split(",")
    result = np.loadtxt(
        f, delimiter=",", usecols=[header.index(k) for k in names], ndmin=2
    )
    require(np.isfinite(result).all(), "Invalid telemetry")
    return result


def read_log(root, r):
    def verified(name):
        p = root / r[name]
        raw = p.read_bytes()
        require(sha256(raw).hexdigest() == r[ev.HASHES[name]], "Modified " + name)
        return raw

    csv, diag, poses = (verified(k) for k in ("csv", "diag", "pose"))
    n = r["ticks"]
    q = columns(
        csv,
        [
            "t",
            "cmd_vx",
            "left_support",
            "left_support_fz",
            "right_support",
            "right_support_fz",
            "left_pit",
            "right_pit",
            "survived",
            "stop",
        ],
    )
    shared = (
        "sensor_us",
        "seq",
        "enabled",
        "near",
        "policy_age_ms",
        "adaptive",
        "eta",
        "long_hit",
        "long_eta",
        "long_l",
        "long_r",
        "early_l",
        "early_r",
    )
    metadata = (
        [
            "tick",
            "stage",
            "elapsed",
            "trigger",
            "held",
            "progress",
        ]
        + list(FIELDS)
        + list(shared)
    )
    dg = dict(zip(metadata, columns(diag, metadata).T, strict=True))
    pose = np.frombuffer(poses, dtype="<f8").reshape(-1, 37)
    require(
        len(q) == n
        and len(pose) == n + 1
        and np.array_equal(dg["tick"], np.arange(n))
        and np.isfinite(pose).all()
        and np.allclose(pose[:, 0], np.arange(n + 1) * 0.002, rtol=0, atol=1e-8)
        and np.allclose(pose[1:, 0], q[:, 0], rtol=0, atol=1e-8)
        and bool((q[:, 8] == 0).any()) == r["fall"]
        and not q[:, 9].any(),
        "Clock, end or fall mismatch",
    )
    require(
        not dg["progress"].any(),
        "Tempo cost must be disabled in both reference policies",
    )
    t = np.flatnonzero(dg["adaptive"] >= 0)
    k = int(t[0]) if len(t) else n
    if not len(t):
        return None
    side = int(dg["adaptive"][k])
    eta = float(dg["eta"][k])
    require(
        side in (0, 1) and 40 <= eta <= 120 and not dg["stage"][:k].any(),
        "Bad first alert",
    )
    if r["actor"].startswith("relay_"):
        require(not dg["stage"].any(), "Relay intervened")
    # This is a *label* adapter. No new inference is done here, and no
    # simulated future velocity or pose enters the archived predictions.
    x = np.zeros((n, 43), dtype="<f4")
    x[:, 42] = held_command(q[:, 1])
    contacts = (q[:, [2, 4]] > 0) & (q[:, [3, 5]] >= 40.0)
    stream = dict(
        **model.previous.geometry(pose),
        x=x,
        fall=r["fall"],
        contacts=contacts,
        pit=q[:, [6, 7]] > 0,
        counts=model.load_counts(contacts),
    )
    h = sha256()
    h.update(poses[: (k + 1) * 37 * 8])
    # The preview scratch state exists in Guard only. Compare the full
    # physical prefix and the shared diagnostic channels, not that scratch state.
    h.update(b"\n".join(csv.splitlines()[: k + 1]))
    for name in shared:
        h.update(dg[name][: k + 1].astype("<f8").tobytes())
    command = float(x[k, 42])
    h.update(x[k, 42].tobytes())
    on, prev, pit = model.observed(stream, k, side)
    starts = (dg["stage"] > 0) & (dg["elapsed"] == 0.0)
    return dict(
        tick=k,
        eta=eta,
        side=side,
        prefix=h.hexdigest(),
        command=command,
        command_delta=float(q[k, 1] - command),
        s=stream,
        forecast=np.array([dg[name][k] for name in FIELDS]),
        load_ms=None if on is None else int(2 * (on - k)),
        previous=prev,
        pit=pit,
        starts=int(starts.sum()),
        held=bool(dg["held"].any()),
    )


def check_prefix(a, b):
    require((a is None) == (b is None), "Different warning eligibility")
    if a is not None:
        require(
            all(a[k] == b[k] for k in ("tick", "side", "eta", "prefix", "command")),
            "Unmatched sender prefix",
        )


def targets(s, tick, delay):
    y = model.labels(s, np.array([tick]), OFFSETS + delay)[0]
    return np.array([y[1, 0], y[0, 1], y[1, 2], y[0, 3], y[0, 4]])


def packed(a):
    return [float(x) if np.isfinite(x) else None for x in a]


def outcome(x):
    info = {k: x[k] for k in ("load_ms", "previous", "pit", "starts", "held")}
    s = x["s"]
    info.update(fall=s["fall"], eta=packed(targets(s, x["tick"], x["eta"])))
    if x["load_ms"] is not None:
        info["load"] = packed(targets(s, x["tick"], x["load_ms"]))
    return info


def evaluate_pair(root, guard, relay):
    g, r = read_log(root, guard), read_log(root, relay)
    check_prefix(g, r)
    row = dict(
        course=guard["course"],
        case=guard["case"],
        group=guard["group"],
        seed=guard["actor"][-2:],
        alarm=g is not None,
    )
    if g is None:
        return row
    row.update(
        {k: g[k] for k in ("tick", "side", "eta", "prefix", "command", "command_delta")}
    )
    row.update(forecast=packed(g["forecast"]), guard=outcome(g), relay=outcome(r))
    return row


def summarize(rows, policy, clock, ref, paired=False):
    records = [
        r
        for r in rows
        if r["alarm"]
        and clock in r[policy]
        and (not paired or all(clock in r[p] for p in ("guard", "relay")))
    ]
    result = dict(samples=len(records))
    for i, (key, ms) in enumerate(
        zip(
            ("dx_mm", "vx_mps", "risk", "slow", "support"),
            ("900", "600", "900", "600", "600"),
            strict=True,
        )
    ):
        group = [
            r
            for r in records
            if r[policy][clock][i] is not None
            and (
                not paired
                or all(r[p][clock][i] is not None for p in ("guard", "relay"))
            )
        ]
        metric = dict(samples=len(group), censored=len(records) - len(group))
        result[key] = metric
        if not group:
            continue
        y = np.array([r[policy][clock][i] for r in group])
        v = np.array([r["forecast"][i] for r in group])
        if i < 2:
            scale = 1000.0 if i == 0 else 1.0
            cmd = np.array(
                [
                    r["command"] * ((r["eta"] + 900.0) * 0.001 if i == 0 else 1.0)
                    for r in group
                ]
            )
            metric.update(
                mae=float(np.mean(np.abs(v - y)) * scale),
                command_mae=float(np.mean(np.abs(cmd - y)) * scale),
                bias=float(np.mean(v - y) * scale),
                p90=float(np.quantile(np.abs(v - y), 0.9) * scale),
            )
        else:
            baseline = ref["load" if clock == "load" else "adaptive_first"][ms][key][
                "train_rate"
            ]
            metric.update(
                positive=int(y.sum()),
                predicted=float(v.mean()),
                brier=float(np.mean((v - y) ** 2)),
                train_rate=baseline,
                train_brier=float(np.mean((baseline - y) ** 2)),
                threshold_50=model.previous.classify(y, v, 0.5),
            )
    return result


def metrics(rows, ref):
    valid = [r for r in rows if r["alarm"]]
    out = dict(
        episodes=len(rows),
        alarms=len(valid),
        guard_action=sum(r["guard"]["starts"] > 0 for r in valid),
        guard_held=sum(r["guard"]["held"] for r in valid),
    )
    for policy in ("guard", "relay"):
        out[policy] = {
            mode: summarize(rows, policy, mode, ref) for mode in ("eta", "load")
        }
        out[policy]["common_eta"] = summarize(rows, policy, "eta", ref, True)
    return out


def run():
    root = ev.ROOT
    digest = sha(root / "summary.json")
    data = ev.read(root / "summary.json")
    require(
        data["complete"]
        and len(data["episodes"]) == 630
        and data["actors"] == ev.ACTORS,
        "Incomplete matrix",
    )
    check(root / "matrix.json", data["matrix_sha256"])
    plan = ev.read(root / "matrix.json")["protocol"]
    pred = ev.read(model.REPORT)
    for path, name in (
        (Path(model.__file__), "source"),
        (model.RT / "forecast.hpp", "header"),
        (model.WEIGHTS, "weights"),
    ):
        check(path, pred[name + "_sha256"])
    for path in (
        "tools/tempo_rt/forecast.hpp",
        "tools/tempo_rt/forecast_weights.hpp",
        "tools/tempo_rt/overlay.py",
        "tools/pivot_rt/pivot.hpp",
        "cpp_deploy/src/main_cpp_sim.cpp",
    ):
        check(Path(path), plan["sources"][path])
    cases = [c for c in plan["cases"] if c["group"] in ev.GROUPS]
    require(
        len(cases) == 25
        and not any(
            c["course"] in old for old in pred["splits"].values() for c in cases
        ),
        "Unexpected split",
    )
    index = {(r["actor"], r["case"]): r for r in data["episodes"]}
    rows = []
    selected = sha256()
    for c in cases:
        for seed in ev.SEEDS:
            pair = [index[arm + "_" + seed, c["case"]] for arm in ("guard", "relay")]
            for r in pair:
                require(all(r[k] == v for k, v in c.items()), "Mismatched profile")
                for k, ext in ev.sim.FILES.items():
                    require(
                        r[k] == r["actor"] + "/" + r["case"] + ext, "Misplaced episode"
                    )
                    if k not in ("csv", "diag", "pose"):
                        check(root / r[k], r[ev.HASHES[k]])
                    selected.update(r[ev.HASHES[k]].encode("ascii"))
            rows.append(evaluate_pair(root, *pair))
    proof = clock_proof()
    ref = pred["scores"]["train"]
    total = metrics(rows, ref)
    report = dict(
        source_sha256=sha(Path(__file__)),
        forecast_report_sha256=sha(model.REPORT),
        matrix_sha256=data["matrix_sha256"],
        selected_output_digest=selected.hexdigest(),
        summary_sha256=digest,
        command_clock=proof,
        fields=list(FIELDS),
        totals=total,
        by_course={
            c: metrics([r for r in rows if r["course"] == c], ref)
            for c in sorted({r["course"] for r in rows})
        },
        by_link={
            g: metrics([r for r in rows if r["group"] == g], ref) for g in ev.GROUPS
        },
        rows=rows,
        protocol="Every new course, link and seed. First Arc alarm only. Guard logs frozen predictions with the Tempo progress cost off. No calibration or model selection. Verify same pre-alert pose, physical rows, shared observation timing and alarm channels, and sampled command under the untreated Relay policy.",
        timing="Inputs are Guard sender diagnostics and the policy-slot held command, verified on the old x[42] stream. Final 100 ms heading-projected displacement estimates vx600 truth. dx900 uses heading-relative displacement from sender. Risk uses ETA+900. Slowdown and both-foot support use ETA+600. Load uses observed same-side load time for labels only. Constant train rates from the corresponding historical subgroup.",
        limits="Predictions are conditional on the sensor history. Future actions can change outcomes. Guard and Relay summaries test sensitivity of the same forecasts to different trajectories, not comparative policy benefit. Common ETA keeps only paired available labels per field. Physical progress and speed are missing after termination. Observed-load subsets may differ between policies. No physical hardware.",
    )
    check(root / "summary.json", digest)
    write_json(REPORT, report)
    for key in ("guard", "relay"):
        for name, r in total[key].items():
            print(
                key,
                name,
                r["samples"],
                [
                    (k, v["samples"], round(v["mae"], 4), round(v["command_mae"], 4))
                    if "mae" in v
                    else (
                        k,
                        v["positive"],
                        round(v["brier"], 4),
                        round(v["train_brier"], 4),
                    )
                    for k, v in r.items()
                    if isinstance(v, dict) and v["samples"]
                ],
            )


if __name__ == "__main__":
    run()
