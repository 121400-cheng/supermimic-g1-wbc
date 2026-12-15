"""Offline whole-sole measurements on matched poses at the far bank nearest the shared planning pose."""

from pathlib import Path
from statistics import median
from hashlib import sha256
import numpy as np

from tools import eval_strata as ev
from tools.arc_toe import columns, prefix
from tools.foresight_toe import geometry
from tools.step_data import check, sha
from tools.train_step import write_json
from tools.servo_stress import require

OUT = ev.REVIEW / "geometry.json"
ARMS = (
    "landing",
    "phase",
    "body",
    "receive",
    "coupled",
    "strata",
    "adapt",
    "tempo",
    "smooth",
)
PAIRS = (
    ("phase", "landing"),
    ("body", "phase"),
    ("body", "landing"),
    ("receive", "landing"),
    ("coupled", "body"),
    ("coupled", "landing"),
    ("strata", "coupled"),
    ("strata", "landing"),
)
HORIZON = 120


def section(a, b, r):
    """Minimum z at x=0 on the union of balls along each segment (x,z)."""
    x, z = a[..., 0], a[..., 1]
    dx, dz = b[..., 0] - x, b[..., 1] - z
    valid = (np.minimum(x, x + dx) <= r) & (np.maximum(x, x + dx) >= -r)
    # Where dx is zero, choose the lower endpoint of the vertical segment.
    slope = np.hypot(dx, dz)
    optimum = -np.sign(dx) * dz * r / np.maximum(slope, 1e-14)
    t = np.divide(optimum - x, dx, out=(dz < 0).astype(float), where=np.abs(dx) > 1e-13)
    t = np.clip(t, 0.0, 1.0)
    height = z + t * dz - np.sqrt(np.maximum(0.0, r * r - (x + t * dx) ** 2))
    return np.where(valid, height, np.inf)


def sweep(vertices, r):
    """Conservative hull on each 2 ms interval. Compare with unexpanded snapshots."""
    a, b = vertices[:, 0], vertices[:, 1]
    snapshots = section(a, b, r)
    hull = np.minimum(snapshots[:-1], snapshots[1:])
    for start in (a, b):
        for stop in (a, b):
            hull = np.minimum(hull, section(start[:-1], stop[1:], r))
    return snapshots.min(axis=1), hull.min(axis=1)


def evaluate(model, data, ids, pose, lip, eta):
    import mujoco as mj

    radius = model.geom_size[ids, 0]
    length = model.geom_size[ids, 1, None]
    v = np.empty((len(pose), 2, 7, 2))
    for i, s in enumerate(pose):
        data.qpos[:] = s[1:]
        mj.mj_fwdPosition(model, data)
        pos = data.geom_xpos[ids].copy()
        pos[:, 0] -= lip
        axis = data.geom_xmat[ids].reshape(-1, 3, 3)[:, :, 2] * length
        require(
            np.max(abs(pos[:, 1]) + abs(axis[:, 1]) + radius) < 1.5,
            "Outside deck width",
        )
        v[i, 0] = (pos - axis)[:, [0, 2]]
        v[i, 1] = (pos + axis)[:, [0, 2]]
    samples, hull = sweep(v, radius)
    times = np.flatnonzero(np.isfinite(hull))

    def minimum(series):
        return (
            round(float(np.min(series)) * 1000, 5)
            if np.isfinite(series).any()
            else None
        )

    near = (np.arange(len(hull)) * 2 < eta + 24) & (
        np.arange(len(hull)) * 2 + 2 > eta - 24
    )
    z = pose[:, 3]
    return dict(
        section_mm=minimum(samples),
        swept_mm=minimum(hull),
        near_mm=minimum(hull[near]),
        first_ms=int(times[0]) * 2 if times.size else None,
        overlap_ms=2 * len(times),
        below_ms=2 * int((hull < 0).sum()),
        height_change_mm=round(float((z[-1] - z[0]) * 1000), 4),
        pelvis_min_mm=round(float((z.min() - z[0]) * 1000), 4),
        remaining_mm=round(float((-np.max(v[-1, :, :, 0] + radius)) * 1000), 4),
    )


def stats(rows):
    require(len(rows) == len({(r["case"], r["seed"]) for r in rows}) == 50, "Coverage")
    for r in rows:
        require(
            (not r["arms"] and r["tick"] is None) or set(r["arms"]) == set(ARMS),
            "Unmatched geometry",
        )
    pairs = {}
    for a, b in PAIRS:
        shared = [
            (r["arms"][a], r["arms"][b])
            for r in rows
            if r["arms"] and r["arms"][a] and r["arms"][b]
        ]
        out = dict(windows=len(shared))
        for k in (
            "swept_mm",
            "section_mm",
            "near_mm",
            "pelvis_min_mm",
            "height_change_mm",
            "remaining_mm",
        ):
            delta = [
                round(x[k] - y[k], 5)
                for x, y in shared
                if x[k] is not None and y[k] is not None
            ]
            out[k] = dict(
                n=len(delta),
                median=median(delta) if delta else None,
                up=sum(v > 0 for v in delta),
                down=sum(v < 0 for v in delta),
            )
        pairs[a + "_vs_" + b] = out
    scores = {}
    for arm in ARMS:
        items = [r["arms"][arm] for r in rows if r["arms"] and r["arms"][arm]]
        crossed = [x for x in items if x["swept_mm"] is not None]
        scores[arm] = dict(
            windows=len(items),
            overlap=len(crossed),
            below=sum(x["swept_mm"] < 0 for x in crossed),
            below_ms=sum(x["below_ms"] for x in crossed),
            near=sum(x["near_mm"] is not None for x in crossed),
        )
    return dict(scores=scores, pairs=pairs)


def run():
    import mujoco as mj

    doc = ev.read(ev.ROOT / "summary.json")
    check(ev.ROOT / "matrix.json", doc["matrix_sha256"])
    spec = ev.read(ev.ROOT / "matrix.json")
    require(doc["complete"], "Missing episode")
    ix = {(r["actor"], r["case"]): r for r in doc["episodes"]}
    rows = []
    for course in sorted(
        {c["course"] for c in spec["protocol"]["cases"] if c["group"] in ev.GROUPS}
    ):
        scene = spec["scenes"][course]
        path = ev.ROOT / (course + ".mjb")
        check(path, scene["sha256"])
        model = mj.MjModel.from_binary_path(str(path))
        data = mj.MjData(model)
        banks = []
        for j, gap in enumerate(scene["gaps_m"], 1):
            deck = model.geom("gap_deck_" + str(j))
            lip = float(deck.pos[0] - deck.size[0])
            require(
                abs(lip - gap[1]) < 1e-8 and abs(deck.pos[2] + deck.size[2]) < 1e-8,
                "Wrong bank",
            )
            banks.append(lip)
        for c in spec["protocol"]["cases"]:
            if c["course"] != course:
                continue
            for s in ev.SEEDS:
                case = c["case"]

                def read(arm, key):
                    r = ix[arm + "_" + s, case]
                    buf = (ev.ROOT / r[key]).read_bytes()
                    require(
                        sha256(buf).hexdigest() == r[key + "_sha256"],
                        "Pose log changed",
                    )
                    return buf

                d = columns(read("landing", "diag"), "trigger skip leg eta".split())
                alarms = np.flatnonzero((d["trigger"] >= 0) & (d["skip"] == 0))
                row = dict(
                    case=case, seed=s, group=c["group"], tick=None, arms={}, lip_m=None
                )
                rows.append(row)
                if not alarms.size:
                    continue
                t = int(alarms[0])
                row.update(tick=t, side=int(d["leg"][t]), eta_ms=float(d["eta"][t]))
                ids = geometry(model, row["side"])
                orig = None
                seen = {}
                for a in ARMS:
                    buf = read(a, "pose")
                    pose = np.frombuffer(buf, "<f8").reshape(-1, 37)
                    if orig is None:
                        orig = pose
                        lip = min(banks, key=lambda bank: abs(bank - pose[t, 1]))
                        row.update(lip_m=lip, bank=banks.index(lip) + 1)
                    prefix(orig, pose, t)
                    window = pose[t : t + HORIZON + 1]
                    if len(window) != HORIZON + 1:
                        row["arms"][a] = None
                        continue
                    key = sha256(window.tobytes()).hexdigest()
                    if key not in seen:
                        seen[key] = evaluate(
                            model, data, ids, window, lip, row["eta_ms"]
                        )
                    row["arms"][a] = seen[key]
    summary = stats(rows)
    write_json(
        OUT,
        dict(
            rows=rows,
            summary=summary,
            source_sha256=sha(Path(__file__)),
            summary_sha256=sha(ev.ROOT / "summary.json"),
            matrix_sha256=doc["matrix_sha256"],
            scope="New routes. Same first accepted Landing clock, initial pose and foot. Far lip closest to the shared initial pelvis x, at deck height. Seven capsules. No intersection or truncated windows receive no clearance score. 240 ms from plan acceptance. Near restricts to ETA +/-24 ms. 2 ms hull is a conservative linear interpolation diagnostic, not a contact sensor or exact continuous-time bound on curved motion.",
        ),
    )
    print(summary["scores"])
    print(summary["pairs"]["body_vs_landing"])


if __name__ == "__main__":
    run()
