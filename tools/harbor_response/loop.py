"""Audit native playback, identical-input Warp playback and hybrid controller feedback."""

import numpy as np
from tools.bridge_review import digest, require
from tools.harbor_response import drive, records as rec
from tools.harbor_handoff.protocol import save_once
from tools.harbor_timing.plan import save_table

OUT = rec.LOOP
STEPS = rec.STEPS
CLOCK = "tick now sensor packet sent source rx_source seq applied_seq".split()


def check_backend(branch, matrix):
    require(
        branch.shape == (STEPS, 165)
        and np.isfinite(branch).all()
        and np.array_equal(branch[:, 71:135], matrix[:, 114:178].astype("<f4"))
        and np.array_equal(branch[:, 135:164], branch[:, 71:100])
        and np.all((branch[:, -1] >= 0) & (branch[:, -1] < 128)),
        "Warp inputs, forces or contact buffer",
    )
    return float(abs(branch[:, 71:135] - matrix[:, 114:178]).max())


def times(first, second, start):
    require(
        first["prefix"] == second["prefix"]
        and len(first["rows"]) == len(second["rows"]) == STEPS,
        "Prefix drift",
    )
    a, b = first["rows"], second["rows"]
    for i, (x, y) in enumerate(zip(a, b, strict=True)):
        require(
            all(x[k] == y[k] for k in CLOCK)
            and int(x["tick"]) == i + start
            and int(x["now"]) == 2000 * (i + start)
            and int(x["sensor"]) == 2000 * (i + start - 4),
            "Changed clocks",
        )
        for source, row in ((a, x), (b, y)):
            s = int(row["packet"]) - 1 - start
            if s >= 0:
                require(
                    s <= i
                    and row["rx"] == source[s]["tx"]
                    and row["rx_source"] == source[s]["source"]
                    and row["applied_seq"] == source[s]["seq"],
                    "Wrong packet origin",
                )
    # Command and observation timestamps are pre-step. Post-state is +2 ms.
    first_change = {
        k: next(
            (
                2 * (i + int(k == "post"))
                for i, (x, y) in enumerate(zip(a, b, strict=True))
                if x[k] != y[k]
            ),
            None,
        )
        for k in ("pre", "post", "input", "policy", "tx", "rx", "applied")
    }
    require(
        first_change["post"] == first_change["pre"]
        and first_change["post"] < first_change["input"] <= first_change["policy"]
        and first_change["input"] <= first_change["tx"] <= first_change["rx"]
        and first_change["applied"] >= first_change["input"],
        "Incomplete feedback chain",
    )
    i = next(
        (
            i
            for i, (x, y) in enumerate(zip(a, b, strict=True))
            if int(x["packet"]) - 1 - start >= first_change["policy"] // 2
            and x["rx"] != y["rx"]
            and x["applied"] != y["applied"]
        ),
        None,
    )
    require(i is not None, "No feedback packet after policy changed")
    first_change["post_policy_rx"] = 2 * i
    return first_change


def support(load):
    on = load > 60
    require(on.shape == (STEPS + 6, 2), "Need pre-window loads")
    active = on[6:] & (
        np.lib.stride_tricks.sliding_window_view(on, 7, axis=0).sum(axis=-1) >= 5
    )
    return active[:, 0].astype(int) + active[:, 1] * 2


def reference(pair, side, start):
    key = pair[:3]
    arm = "base" if side == "normal" else "half"
    path = rec.old.OUT / f"{key}-{arm}.npz"
    index = slice(start - 6, start + STEPS)
    with np.load(path, allow_pickle=False) as f:
        loads = np.stack(
            [f[k + "_support_fz"][index] for k in ("left", "right")], axis=1
        )
        wall = np.stack([f[k + "_wall"][index][6:] for k in ("left", "right")], axis=1)
        return support(loads), wall.astype(int)


def audit(pair):
    base, a, b = drive.load(pair)
    live, x, y = drive.load(pair, OUT)
    require(
        live["reference"] == digest(rec.DRIVE / (pair + ".npz"))
        and live["device"] == "cpu"
        and live["worker"] == digest(rec.HERE / "worker.py")
        and live["joint_names"] == base["joint_names"],
        "Worker drift",
    )
    scores = []
    traces = []
    start = rec.START[pair[:3]]
    with (
        np.load(rec.DRIVE / (pair + ".npz"), allow_pickle=False) as native,
        np.load(OUT / (pair + ".npz"), allow_pickle=False) as trial,
    ):
        for side, old, current in (("normal", a, x), ("child", b, y)):
            arm = "base" if side == "normal" else "half"
            z = native[side][-STEPS:]
            w = trial[side][-STEPS:]
            require(
                np.array_equal(native[side][:80], trial[side][:80])
                and np.array_equal(z[0, :700], w[0, :700]),
                "Unequal seed state or input",
            )
            drive.validate(current, drive.fit(a))
            original = trial[side + "_native"]
            require(np.array_equal(original, z[:, 700:]), "Native replay drift")
            initial = trial[side + "_init"]
            require(
                np.array_equal(initial, z[0, 8:114].astype("<f4")),
                "Uncontrolled rounding",
            )
            playback = trial[side + "_open"]
            feedback = trial[side + "_closed"]
            casting = max(check_backend(playback, z), check_backend(feedback, w))
            require(
                np.array_equal(feedback[:, :71], w[:, 700:771])
                and np.array_equal(playback[0], feedback[0]),
                "Unmatched Warp transition",
            )
            diff = times(base["audit"][side], live["audit"][side], start)
            tele = trial[side + "_telemetry"]
            require(
                tele.shape == (STEPS + 6, 9)
                and np.isfinite(tele).all()
                and np.allclose(
                    tele[:, 0],
                    np.arange(start - 5, start + STEPS + 1) * 0.002,
                    atol=1e-8,
                    rtol=0,
                ),
                "Telemetry drift",
            )
            phase = support(tele[:, 3:5])
            old_phase, old_wall = reference(pair, side, start)
            wall = tele[6:, 5:7].astype(int)
            old_wall = old_wall > 0
            crossed = np.flatnonzero((z[:, 114:143] != w[:, 114:143]).any(axis=1))
            require(len(crossed) > 0 and crossed[0] > 0, "Drive never followed motion")
            control = np.max(abs(z[:, 114:143] - w[:, 114:143]), axis=1)
            opened = np.max(abs(playback[:, 42:71] - original[:, 42:71]), axis=1)
            closed = np.max(abs(feedback[:, 42:71] - original[:, 42:71]), axis=1)
            scores.append(
                dict(
                    pair=pair,
                    arm=arm,
                    anchor_ms=start * 2,
                    cast_q=float(abs(initial[:36] - z[0, 8:44]).max()),
                    cast_v=float(abs(initial[36:71] - z[0, 44:79]).max()),
                    cast_warm=float(abs(initial[71:] - z[0, 79:114]).max()),
                    cast_input=casting,
                    peak_open_rad_s=float(opened.max()),
                    peak_closed_rad_s=float(closed.max()),
                    above_001_open=int((opened > 0.01).sum()),
                    above_001_closed=int((closed > 0.01).sum()),
                    changed_drive_ms=int(2 * crossed[0]),
                    peak_drive_delta_nm=float(control.max()),
                    support_diff=int((old_phase != phase).sum()),
                    wall_diff=int((wall != old_wall).any(axis=1).sum()),
                    native_wall_ticks=int(old_wall.any(axis=1).sum()),
                    feedback_wall_ticks=int(wall.any(axis=1).sum()),
                    stops=int(tele[6:, 2].sum()),
                    unstable=int((tele[6:, 1] == 0).sum()),
                    peak_torso_deg=float(tele[6:, 8].max()),
                    **diff,
                )
            )
            for i in range(STEPS):
                traces.append(
                    dict(
                        pair=pair,
                        arm=arm,
                        dt_ms=2 * (i + 1),
                        open_rad_s=float(opened[i]),
                        closed_rad_s=float(closed[i]),
                        drive_delta_nm=float(control[i]),
                        native_support=int(old_phase[i]),
                        hybrid_support=int(phase[i]),
                        native_wall=bool(old_wall[i].any()),
                        hybrid_wall=bool(wall[i].any()),
                        torso_deg=float(tele[6 + i, 8]),
                        survived=bool(tele[6 + i, 1]),
                        stop=bool(tele[6 + i, 2]),
                    )
                )
    return scores, traces


def report():
    rec.frozen()
    scores, traces = [], []
    for key in ("262-half", "267-half"):
        table, rows = audit(key)
        scores.extend(table)
        traces.extend(rows)
    return scores, traces


if __name__ == "__main__":
    table, rows = report()
    save_table(OUT / "comparison.csv", table)
    save_table(OUT / "steps.csv", rows)
    save_once(
        OUT / "summary.json",
        dict(
            windows=len(table),
            steps=len(rows),
            native_replay_exact=True,
            full_route_scored=False,
            independent_engine=False,
            scope="Native sensors and contact reconstruction. Warp integration. No deployment or 80 ms real-time guarantee.",
        ),
    )
    for row in table:
        print(row["pair"], row["arm"], row["peak_closed_rad_s"], row["wall_diff"])
