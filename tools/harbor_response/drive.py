"""Recover nominal servo parameters, then validate applied commands on held traces."""

import math
import numpy as np

from tools.bridge_review import digest, require, verify_sources
from tools.harbor_handoff.protocol import raw, save_once
from tools.harbor_response import records as rec
from tools.harbor_timing.plan import save_table

OUT = rec.DRIVE
LOCK = "18625ebfcfc8083fb109f335e563f745f693f7603045ba9966be6452c683d870"


def load(pair, folder=OUT):
    path = folder / (pair + ".npz")
    info = raw(folder / (pair + ".json"))
    ident = info["identity"]
    require(
        info["pair"] == pair
        and digest(path) == info["sha256"]
        and info["historical"] == digest(rec.old.OUT / (pair + ".json"))
        and ident["protocol"] == digest(OUT / "protocol.json") == LOCK
        and not info["resources"]["other_simulators"]
        and info["resources"]["idle_fraction"] > 0.5,
        "Bad input archive",
    )
    verify_sources(ident["sources"])
    gate = raw(OUT / (pair[:3] + "-noop.json"))
    require(
        gate["verified_noop"]
        and ident == gate["identity"]
        and info["joint_names"] == gate["joint_names"],
        "Wrong no-op",
    )
    with np.load(path, allow_pickle=False) as f:
        a, b = (rec.layout(f[side]) for side in ("normal", "child"))
    start = rec.START[pair[:3]]
    ticks = np.r_[920:1000, start : start + rec.STEPS]
    for i, z in enumerate((a, b)):
        meta = z["meta"]
        require(
            np.array_equal(ticks, meta[:, 0])
            and np.all(meta[:, 6] == i)
            and np.allclose(meta[:, 7], ticks * 0.002, atol=1e-9, rtol=0)
            and np.array_equal(meta[:, 2], 2000 * (meta[:, 1] - 1))
            and np.all(meta[:, 3] <= meta[:, 2])
            and not meta[:, 5].any(),
            "Incorrect time or damping",
        )
    if pair.endswith("noop"):
        require(
            all(np.array_equal(a[k], b[k]) for k in a if k != "meta"), "No-op mismatch"
        )
    require(np.array_equal(a["meta"][:, :6], b["meta"][:, :6]), "Clock mismatch")
    return info, a, b


def fit(z):
    # Fit only the 262 mm unchanged prefix. Exclude the discontinuity between tapes.
    target = z["target"][:80]
    ref = z["reference"][:80]
    moving = abs(np.diff(ref, axis=0)) > 1e-9
    x = (z["clipped"][:80] - z["previous"][:80]).ravel()
    y = (z["write"][:80] - z["previous"][:80]).ravel()
    require(np.any(moving) and float(x @ x) > 1e-12, "Unexcited drive")
    width = float(np.median(abs(ref[1:] - target[1:])[moving]))
    alpha = float((x @ y) / (x @ x))
    require(0 < alpha < 1 and width > 0, "Invalid fit")
    return dict(
        width_rad=round(width, 12),
        alpha=round(alpha, 14),
        tau_s=round(-0.002 / math.log1p(-alpha), 12),
        moving=int(moving.sum()),
        samples=len(x),
    )


def validate(z, params):
    """Independently propagate both states. Initialize once per disjoint window."""
    width = params["width_rad"]
    alpha = params["alpha"]
    motors, dofs = (z[k][0].astype(int) for k in ("motor", "dof"))
    require(
        np.array_equal(np.sort(motors), np.arange(29))
        and np.array_equal(np.sort(dofs), np.arange(6, 35))
        and np.all(z["motor"] == motors)
        and np.all(z["dof"] == dofs),
        "Joint mapping",
    )
    require(
        np.array_equal(z["ctrl"][:, motors], z["write"])
        and np.array_equal(z["filter"], z["write"])
        and np.array_equal(z["force"], z["ctrl"])
        and np.array_equal(z["q"][:, dofs + 1], z["position"])
        and np.array_equal(z["v"][:, dofs], z["velocity"])
        and np.array_equal(z["load"][:, dofs], z["passive"])
        and np.max(
            abs(z["passive"] + 0.0025 * z["limit"] * np.tanh(z["velocity"] / 0.2))
        )
        < 1e-12,
        "Applied values mismatch",
    )
    ref = z["reference"].copy()
    expected = z["write"].copy()
    for start, end in ((0, 80), (80, 120)):
        require(
            np.array_equal(z["previous"][start + 1 : end], z["write"][start : end - 1])
            and np.array_equal(z["after_q"][start : end - 1], z["q"][start + 1 : end])
            and np.array_equal(z["after_v"][start : end - 1], z["v"][start + 1 : end]),
            "Discontinuous tape",
        )
        for i in range(start + 1, end):
            ref[i] = np.clip(ref[i - 1], z["target"][i] - width, z["target"][i] + width)
    demand = (
        z["ff"]
        + z["kp"] * (ref - z["position"])
        + z["kd"] * (z["velocity_target"] - z["velocity"])
    )
    clipped = np.clip(demand, -z["limit"], z["limit"])
    for start, end in ((0, 80), (80, 120)):
        prior = z["previous"][start]
        for i in range(start, end):
            prior = prior + alpha * (clipped[i] - prior)
            expected[i] = prior
    errors = dict(
        reference_rad=float(abs(ref - z["reference"]).max()),
        demand_nm=float(abs(demand - z["demand"]).max()),
        clipped_nm=float(abs(clipped - z["clipped"]).max()),
        write_nm=float(abs(expected - z["write"]).max()),
    )
    require(max(errors.values()) < 1e-10, "Servo recovery mismatch")
    return {k: float(f"{v:.4g}") for k, v in errors.items()}


def track(pair, names, a, b, params):
    # Stop attributing downstream changes to the initial command after state divergence.
    states = (a["after_q"][:80] != b["after_q"][:80]).any(axis=1) | (
        a["after_v"][:80] != b["after_v"][:80]
    ).any(axis=1)
    end = int(np.argmax(states)) + 1 if states.any() else 80
    diff = a["target"][:end] != b["target"][:end]
    events = []
    for t, j in np.argwhere(diff):
        require(
            t > 0 and a["reference"][t - 1, j] == b["reference"][t - 1, j],
            "Different play history",
        )
        prev = a["reference"][t - 1, j]
        width = params["width_rad"]
        h = max(abs(z["target"][t, j] - prev) for z in (a, b))
        changed = [
            int(a[k][t, j] != b[k][t, j])
            for k in ("reference", "demand", "clipped", "filter", "write")
        ]
        require((not changed[0]) == (h <= width), "Unexplained play response")
        events.append(
            dict(
                pair=pair,
                tick=int(t) + 920,
                packet=int(a["meta"][t, 1]),
                joint=names[j],
                delta_mrad=round(
                    float(b["target"][t, j] - a["target"][t, j]) * 1000, 9
                ),
                hold_margin_mrad=round(float(width - h) * 1000, 9),
                ref_changed=changed[0],
                demand_changed=changed[1],
                clipped_changed=changed[2],
                filter_changed=changed[3],
                write_changed=changed[4],
                delta_nm=round(float(b["write"][t, j] - a["write"][t, j]), 12),
            )
        )
    return events


def report():
    rec.frozen()
    params = fit(load("262-noop")[1])
    require(
        abs(params["width_rad"] - 0.002) < 1e-10
        and abs(params["tau_s"] - 0.004) < 1e-10,
        "Wrong system ID",
    )
    checks = []
    events = []
    sources = {}
    for pair in rec.PAIRS:
        info, a, b = load(pair)
        sources[pair] = digest(OUT / (pair + ".json"))
        for side, z in (("normal", a), ("child", b)):
            checks.append(
                dict(
                    pair=pair,
                    side=side,
                    clipped=int(np.count_nonzero(z["clipped"] != z["demand"])),
                    **validate(z, params),
                )
            )
        events.extend(track(pair, info["joint_names"], a, b, params))
    return (
        dict(
            fit=params,
            source="262-noop normal ticks 920-999, nominal profile",
            inputs=sources,
            slip="target difference absorbed by identical play reference; passive load out of actuator path",
            hardware=False,
        ),
        checks,
        events,
    )


if __name__ == "__main__":
    summary, checks, events = report()
    save_once(OUT / "identified.json", summary)
    save_table(OUT / "checks.csv", checks)
    save_table(OUT / "first-effects.csv", events)
    print(summary["fit"], len(events))
