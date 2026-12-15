"""Independent offline checks of the original, half-depth and fast-return arms."""

from hashlib import sha256
import numpy as np

from tools.bridge_review import digest, require, verify_sources
from tools.harbor_handoff.protocol import raw, save_once
from tools.harbor_next import protocol as p
from tools.harbor_timing.plan import save_table

LOCK = "b7cacbff62bfae1d3147bd65f1c339fcd057b8c5d02c9ff97a24a43a999a7f99"
OUT = p.OUT


def expected(entry, release, arm):
    ramp = 0
    points = {}
    for tick in range(entry, 1000):
        if tick < release:
            ramp = min(12, ramp + 1)
        else:
            ramp = max(0, ramp - (2 if arm == "fast" else 1))
        if ramp == 0:
            break
        u = ramp / 12
        points[tick] = 1 - (0.1 if arm == "half" else 0.2) * u * u * (3 - 2 * u)
    return points


def verify_trace(trial, spec):
    r = trial["child"]
    score = r["score"]
    path = OUT / trial["trace"]
    require(digest(path) == trial["sha256"], "Trace drift")
    with np.load(path, allow_pickle=False) as f:
        z = {k: f[k] for k in f.files}
    t = score["ticks"]
    pose = z.pop("pose")
    require(
        pose.shape == (t + 1, 37)
        and np.isfinite(pose).all()
        and sha256(pose.tobytes()).hexdigest() == score["pose_sha256"]
        and all(x.shape == (t,) and np.isfinite(x).all() for x in z.values()),
        "Invalid recording",
    )
    entry = spec["entry"]
    envelope = expected(entry, r["release"], trial["arm"])
    require(
        list(envelope) == np.flatnonzero(z["hScale"] < 1).tolist()
        and all(abs(z["hScale"][i] - v) < 1e-8 for i, v in envelope.items())
        and r["envelope"] == [[i, z["hScale"][i]] for i in envelope]
        and z["hBlend"][entry] == r["grant_probability"]
        and (z["hBlend"][entry : r["release"]] >= 0.5).all()
        and z["hBlend"][r["release"]] < 0.5,
        "Wrong taper",
    )
    walls = np.flatnonzero((z["left_wall"] > 0) | (z["right_wall"] > 0)).tolist()
    require(
        walls == r["walls"]
        and bool(walls) == score["wall"]
        and (not walls or z[r["first_side"] + "_wall"][walls[0]] > 0),
        "Wall score",
    )
    j = r["jumps"]
    require(
        j == sorted(set(j))
        and len(j) == score["above950"]
        and all(0 <= i < t for i in j),
        "Jump count",
    )
    ix = r["admissions"][0]
    require(
        max(max(z[k + "_support_fz"][ix : ix + 100]) for k in ("left", "right"))
        == r["peak_n"],
        "Load drift",
    )
    return pose, z["packet"]


def stable(r):
    return {key: v for key, v in r.items() if key != "events"}


def losses(base, r):
    a, b = base["score"], r["score"]
    bad = [k for k in ("fall", "stop") if b[k] and not a[k]]
    bad += ["lost_" + k for k in ("passed", "clean_pass") if a[k] and not b[k]]
    bad += [k for k in ("above950", "window_rmse") if b[k] > a[k]]
    if r["peak_n"] > base["peak_n"]:
        bad.append("peak_n")
    return bad


def audit_case(key, cfg):
    history = raw(p.plan.OUT / (key + ".json"))["rows"]
    old = history["hexpire"]
    watch = dict(score=history["hwatch"], peak_n=history["hwatch"]["peak_n"])
    gate = OUT / f"{key}-noop.json"
    baseline = raw(gate)
    base = baseline["normal"]
    require(
        all(old[k] == v for k, v in base["score"].items())
        and old["peak_n"] == base["peak_n"]
        and old["rx"] == base["receipts"]
        and base["release"] == cfg["release"]
        and base["score"]["ticks"] == 3500
        and stable(base) == stable(baseline["child"])
        and not any(baseline["first_change"].values()),
        "Invalid baseline",
    )
    verify_sources(baseline["identity"]["sources"])
    table = []
    for arm in p.ARMS:
        trial = raw(OUT / f"{key}-{arm}.json")
        r = trial["child"]
        actual = r["score"]
        d = trial["first_change"]
        require(
            trial["arm"] == arm
            and trial["identity"] == baseline["identity"]
            and trial["identity"]["seed"] == cfg["seed"]
            and trial["identity"]["key"] == key
            and stable(trial["normal"]) == stable(base)
            and r["pre"] == base["pre"]
            and r["grant_probability"] == base["grant_probability"]
            and not trial["resources"]["other_simulators"]
            and trial["resources"]["idle_fraction"] > 0.5
            and trial["gate"] == (None if arm == "noop" else digest(gate)),
            "Changed input",
        )
        pose, packet = verify_trace(trial, cfg)
        ticks = min(base["score"]["ticks"], actual["ticks"])
        require(trial["matched_ticks"] == ticks - p.EDGE, "Window mismatch")
        if arm == "noop":
            x, seq = pose, packet
            status = "baseline"
        else:
            changes = np.flatnonzero((pose[: ticks + 1] != x[: ticks + 1]).any(axis=1))
            require(
                np.array_equal(seq[:ticks], packet[:ticks])
                and d["changed"] == (cfg["entry"] if arm == "half" else cfg["release"])
                and d["changed"] <= d["tx"] <= d["rx"] <= d["applied"]
                and d["tx"] <= int(packet[d["rx"]]) - 1 <= d["rx"],
                "Wrong onset or link",
            )
            if "diagnostic" in trial:
                check = trial["diagnostic"]
                ev = {r["tick"]: r for r in check["evidence"]}
                require(
                    check["error"] == "Bad intervention order"
                    and check["failed_attempt"]
                    == digest(OUT / f"attempt-{key}-{arm}-01.json")
                    and check["collector"] == digest(p.HERE / "diagnostic.py")
                    and ev[d["rx"]]["packet"] == packet[d["rx"]]
                    and "tx" in ev[int(packet[d["rx"]]) - 1]["different"]
                    and "applied" in ev[d["applied"]]["different"]
                    and all(d[k] is None for k in ("post", "pre", "input", "policy"))
                    and len(changes) == 0
                    and actual == base["score"]
                    and r["audit"] != base["audit"]
                    and r["diag"] != base["diag"],
                    "Unresolved diagnostic",
                )
                status = "command_only"
            else:
                require(
                    len(changes) > 0
                    and int(changes[0]) == d["post"] + 1 == d["pre"]
                    and d["applied"] == d["post"] < d["input"],
                    "Wrong physical onset",
                )
                status = "motion_changed"
        common_delta = sum(i < ticks for i in r["jumps"]) - sum(
            i < ticks for i in base["jumps"]
        )
        problems = losses(base, r)
        if common_delta > 0:
            problems.append("shared_jumps")
        table.append(
            dict(
                gap_mm=key,
                arm="base" if arm == "noop" else arm,
                status=status,
                grant=cfg["entry"],
                release=r["release"],
                taper_ticks=len(r["envelope"]),
                peak_reduction_pct=round(
                    (1 - min(v for _, v in r["envelope"])) * 100, 5
                ),
                first_changed_tx_ms=2 * d["tx"] if d["tx"] else None,
                first_changed_apply_ms=2 * d["applied"] if d["applied"] else None,
                shared_end_ms=ticks * 2,
                base_shared_walls=sum(i < ticks for i in base["walls"]),
                shared_walls=sum(i < ticks for i in r["walls"]),
                first_wall_ms=2 * (r["walls"][0] + 1) if r["walls"] else None,
                side=r["first_side"],
                wall_ticks=len(r["walls"]),
                base_shared_jumps=sum(i < ticks for i in base["jumps"]),
                shared_jumps=sum(i < ticks for i in r["jumps"]),
                jumps=actual["above950"],
                rmse_mrad=actual["window_rmse"],
                peak_n=r["peak_n"],
                passed=actual["passed"],
                clean=actual["clean_pass"],
                fall=actual["fall"],
                stop=actual["stop"],
                end_ms=actual["ticks"] * 2,
                regressions="|".join(problems),
                vs_watch="|".join(losses(watch, r)),
            )
        )
    return table


def report():
    require(digest(OUT / "protocol.json") == LOCK, "Changed protocol")
    spec = p.locked()
    table = [r for key in p.GROUPS for r in audit_case(key, spec["cases"][key])]
    hashes = {}
    solves = []
    for key in p.GROUPS:
        for arm in p.ARMS:
            file = OUT / f"{key}-{arm}.json"
            hashes[file.name] = digest(file)
            data = raw(file)
            a, b = [data[k]["events"] for k in ("normal", "child")]
            require(
                a[0] == b[0]
                and a[0]["tick"] < p.EDGE
                and all(e["tick"] >= p.EDGE for e in a[1:] + b[1:]),
                "Shared solve",
            )
            solves.extend(e["solver_us"] for e in a + b[1:])
    return table, dict(
        protocol=LOCK,
        receipts=hashes,
        solves=len(solves),
        peak_us=max(solves),
        over_budget=sum(c > spec["budget_us"] for c in solves),
        regressions={
            f"{r['gap_mm']}-{r['arm']}": r["regressions"]
            for r in table
            if r["regressions"]
        },
        deployment_change=False,
        scope="Historical SIL pairs only, no independent validation",
    )


if __name__ == "__main__":
    table, data = report()
    save_table(OUT / "scores.csv", table)
    save_once(OUT / "audit.json", data)
    print(data["regressions"])
