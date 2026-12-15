"""Replay sagittal contact geometry on first matched Relay/Arc gap alerts."""

from __future__ import annotations
from pathlib import Path
import hashlib
import io
import json
import math

import numpy as np
from tools import arc_toe as study
from tools import eval_arc as ev
from tools.servo_stress import require
from tools.step_data import check, sha
from tools.train_step import write_json

OUTPUT = ev.REVIEW / "edge.json"
ZONES = ("heel", "middle", "toe")


def vertical(a, b, r, edge):
    """Exact minimum z where a round capsule intersects an infinite x-plane."""
    x, z = float(a[0] - edge), float(a[2])
    dx, dz = float(b[0] - a[0]), float(b[2] - a[2])
    if min(x, x + dx) > r + 1e-12 or max(x, x + dx) < -r - 1e-12:
        return None
    if abs(dx) < 1e-14:
        u = float(dz < 0)
    else:
        # Minimize z(u) - sqrt(r^2 - x(u)^2) over the station interval [0,1].
        optimum = -r * dz * math.copysign(1, dx) / math.hypot(dx, dz)
        u = min(1.0, max(0.0, (optimum - x) / dx))
    return z + u * dz - math.sqrt(max(0.0, r * r - (x + u * dx) ** 2))


def zone(t):
    return ZONES[min(2, max(0, math.floor(float(t) * 3)))]


def segments(model, d, ids):
    body = model.geom_bodyid[ids[0]]
    center = d.geom_xpos[ids]
    half = d.geom_xmat[ids].reshape(-1, 3, 3)[:, :, 2] * model.geom_size[ids, 1, None]
    axis = d.xmat[body].reshape(3, 3)[:, 0]
    half = np.where((half @ axis)[:, None] >= 0, half, -half)
    return center - half, center + half, model.geom_size[ids, 0], d.xpos[body], axis


def wall_face(nx, index):
    if nx > math.sqrt(0.5) and index in (0, 1):
        return 1
    if nx < -math.sqrt(0.5) and index in (1, 2):
        return -1
    return 0


def setup(model, d, pose):
    import mujoco as mj

    d.qpos[:] = pose[1:]
    mj.mj_fwdPosition(model, d)


def edge(model, d, index, sign):
    deck = model.geom("gap_deck_" + str(index)).id
    origin = d.geom_xpos[deck]
    radius = model.geom_size[deck]
    require(
        np.allclose(d.geom_xmat[deck].reshape(3, 3), np.eye(3), atol=1e-10, rtol=0),
        "Non-axial gap deck",
    )
    return (
        float(origin[0] + sign * radius[0]),
        float(origin[2] + radius[2]),
        float(origin[1]),
        float(radius[1]),
    )


def candidates(model, d, ids, pose):
    setup(model, d, pose)
    ends, front, radii, origin, forward = segments(model, d, ids)
    low = float(np.min((ends - origin) @ forward - radii))
    high = float(np.max((front - origin) @ forward + radii))
    decks = {model.geom("gap_deck_" + str(k)).id: k for k in range(3)}
    entries = []
    for c in d.contact:
        if c.efc_address < 0:
            continue
        g0, g1 = map(int, c.geom)
        if g0 in ids and g1 in decks:
            foot, deck, nx = g0, decks[g1], -float(c.frame[0])
        elif g1 in ids and g0 in decks:
            foot, deck, nx = g1, decks[g0], float(c.frame[0])
        else:
            continue
        sign = wall_face(nx, deck)
        if not sign:
            continue
        x, top, _, _ = edge(model, d, deck, sign)
        k = int(np.flatnonzero(ids == foot)[0])
        point = c.pos.copy()
        local = float((point - origin) @ forward)
        station = (local - low) / (high - low)
        vec = front[k] - ends[k]
        projection = float(np.clip((point - ends[k]) @ vec / (vec @ vec), 0, 1))
        entries.append(
            dict(
                deck=deck,
                sign=sign,
                side="entry" if sign == -1 else "exit",
                edge_x_m=x,
                geom_id=foot,
                normal_x=nx,
                contact_mm=(1000 * point).tolist(),
                below_top_mm=float(1000 * (top - point[2])),
                signed_distance_mm=float(1000 * c.dist),
                foot_station=station,
                capsule_station=projection,
                region=zone(station),
            )
        )
    return sorted(entries, key=lambda e: (e["signed_distance_mm"], e["geom_id"]))


def clearance(model, d, ids, pose, contact):
    setup(model, d, pose)
    x, top, y, extent = edge(model, d, contact["deck"], contact["sign"])
    rear, front, r, _, _ = segments(model, d, ids)
    require(
        np.all(np.maximum(abs(rear[:, 1] - y), abs(front[:, 1] - y)) + r < extent),
        "Foot outside deck width",
    )
    slices = [vertical(a, b, w, x) for a, b, w in zip(rear, front, r, strict=True)]
    finite = [(v, i) for i, v in enumerate(slices) if v is not None]
    height, i = min(finite) if finite else (None, None)
    return dict(
        toe_mm=float(1000 * np.min(front[:, 2] - r - top)),
        sole_mm=float(1000 * np.min(np.minimum(rear[:, 2], front[:, 2]) - r - top)),
        edge_mm=None if height is None else float(1000 * (height - top)),
        lowest_geom=None if i is None else int(ids[i]),
        intersecting_capsules=len(finite),
        shortfall_mm=None if height is None else max(0.0, float(1000 * (top - height))),
    )


def read_log(root, r, foot):
    def checked(key):
        buf = (root / r[key]).read_bytes()
        require(hashlib.sha256(buf).hexdigest() == r[key + "_sha256"], "Changed log")
        return buf

    poses = np.frombuffer(checked("pose"), dtype="<f8").reshape(-1, 37)
    stream = io.BytesIO(checked("csv"))
    names = stream.readline().decode().strip().split(",")
    wall = (
        np.loadtxt(
            stream,
            delimiter=",",
            usecols=names.index(("left_wall", "right_wall")[foot]),
        )
        > 0
    )
    require(
        len(wall) == r["ticks"] == len(poses) - 1
        and np.allclose(poses[:, 0], np.arange(len(poses)) * 0.002, atol=1e-8, rtol=0),
        "Timestamp mismatch",
    )
    return poses, study.contact_events(wall)


def reconstruct(model, d, ids, poses, tick):
    if tick is None:
        return None
    hits = candidates(model, d, ids, poses[tick])
    require(hits, "Logged force-qualified wall has no geometric candidate")
    return dict(
        onset_ms=2 * tick,
        contacts=hits,
        regions=sorted({e["region"] for e in hits}),
        single_face=len({(e["deck"], e["sign"]) for e in hits}) == 1,
        prior=clearance(model, d, ids, poses[tick - 1], hits[0]),
    )


def compare(root, r, index, model, d, ids):
    side = r["foot"]
    relay = r["relay"]["actor"]
    alt = r["arms"]["arc"]
    pulse = r["pulse_ms"] // 2
    a, ea = read_log(root, index[relay, r["case"]], side)
    b, eb = read_log(root, index[alt["actor"], r["case"]], side)
    study.prefix(a, b, pulse)
    onset = study.nearest_event(ea, pulse)[0]
    event = next((start for start, _ in eb if start >= pulse), None)
    require(
        2 * onset == r["onset_ms"]
        and (2 * event if event is not None else None)
        == alt["window"]["next_onset_ms"],
        "Different event",
    )
    left = reconstruct(model, d, ids, a, onset)
    right = reconstruct(model, d, ids, b, event)
    require(left["single_face"], "Multiple possible Relay deck faces")
    same = clearance(model, d, ids, b[onset - 1], left["contacts"][0])
    rise = same["toe_mm"] - left["prior"]["toe_mm"]
    require(abs(rise - alt["before_mm"][0]) < 1e-8, "Toe history mismatch")
    delta = None
    if same["edge_mm"] is not None and left["prior"]["edge_mm"] is not None:
        delta = same["edge_mm"] - left["prior"]["edge_mm"]
    return dict(
        case=r["case"],
        seed=relay[-2:],
        foot=side,
        pulse_ms=2 * pulse,
        relay=left,
        arc=right,
        arc_before_relay=same,
        delta_edge_mm=delta,
        delta_toe_mm=rise,
        same_edge=None
        if not right
        else right["single_face"]
        and abs(right["contacts"][0]["edge_x_m"] - left["contacts"][0]["edge_x_m"])
        < 1e-8,
        nearby=alt["window"]["nearby"],
        delayed=alt["window"]["delayed"],
        offset_ms=alt["window"]["offset_ms"],
        short=r["short"],
        relay_passed=r["relay"]["passed"],
        arc_passed=alt["passed"],
    )


def median(values):
    return float(np.median(values)) if values else None


def contacts_summary(items):
    valid = [v for v in items if v]
    deepest = [v["contacts"][0] for v in valid]
    return dict(
        n=len(valid),
        missing=len(items) - len(valid),
        multiple_candidates=sum(len(v["contacts"]) > 1 for v in valid),
        mixed_regions=sum(len(v["regions"]) > 1 for v in valid),
        deepest_regions={k: sum(c["region"] == k for c in deepest) for k in ZONES},
        unambiguous_regions={k: sum(v["regions"] == [k] for v in valid) for k in ZONES},
        entry=sum(c["side"] == "entry" for c in deepest),
        median_below_top_mm=median([c["below_top_mm"] for c in deepest]),
        median_capsule_station=median([c["capsule_station"] for c in deepest]),
        median_foot_station=median([c["foot_station"] for c in deepest]),
    )


def gaps(items):
    valid = [v for v in items if v["edge_mm"] is not None]
    return dict(
        n=len(items),
        intersect=len(valid),
        not_reached_x=len(items) - len(valid),
        below=sum(v["edge_mm"] < 0 for v in valid),
        toe_above_but_edge_below=sum(v["toe_mm"] > 0 > v["edge_mm"] for v in valid),
        median_shortfall_mm=median([v["shortfall_mm"] for v in valid]),
        median_edge_mm=median([v["edge_mm"] for v in valid]),
        median_toe_mm=median([v["toe_mm"] for v in items]),
    )


def summarize(rows):
    raised = [r for r in rows if r["delta_toe_mm"] >= 1.0]
    near = [r for r in rows if r["nearby"]]
    higher = [r for r in raised if r["nearby"]]
    return dict(
        n=len(rows),
        relay=contacts_summary([v["relay"] for v in rows]),
        arc=contacts_summary([v["arc"] for v in rows]),
        arc_nearby=contacts_summary([v["arc"] for v in near]),
        same_edge=sum(v["same_edge"] is True for v in rows),
        relay_before=gaps([v["relay"]["prior"] for v in rows]),
        arc_before_relay=gaps([v["arc_before_relay"] for v in rows]),
        arc_before_own=gaps([v["arc"]["prior"] for v in rows if v["arc"]]),
        raised=len(raised),
        raised_nearby=len(higher),
        raised_nearby_edge=gaps([v["arc_before_relay"] for v in higher]),
        raised_delayed=sum(v["delayed"] for v in raised),
        raised_nearby_regions=contacts_summary([v["arc"] for v in higher]),
        paired_edge_count=sum(v["delta_edge_mm"] is not None for v in rows),
        median_delta_edge_mm=median(
            [v["delta_edge_mm"] for v in rows if v["delta_edge_mm"] is not None]
        ),
        median_delta_toe_mm=median([v["delta_toe_mm"] for v in rows]),
    )


def run():
    import mujoco as mj

    root = ev.ROOT
    toe_sha = sha(study.REPORT)
    foot = ev.read(study.REPORT)
    check(root / "summary.json", foot["summary_sha256"])
    check(root / "matrix.json", foot["matrix_sha256"])
    check(Path(study.__file__), foot["source_sha256"])
    data = ev.read(root / "summary.json")
    matrix = ev.read(root / "matrix.json")
    require(
        data["complete"]
        and data["matrix_sha256"] == foot["matrix_sha256"]
        and mj.__version__ == foot["mujoco"],
        "Different lineage",
    )
    index = {(r["actor"], r["case"]): r for r in data["episodes"]}
    selected = [
        r for r in foot["rows"] if r["mode"] == "adaptive" and r["onset_ms"] is not None
    ]
    require(
        len(selected)
        == len({(r["case"], r["relay"]["actor"]) for r in selected})
        == 39,
        "Unexpected matched cohort",
    )

    def course(r):
        return index[r["relay"]["actor"], r["case"]]["course"]

    results = []
    for key in dict.fromkeys(map(course, selected)):
        scene = root / (key + ".mjb")
        check(scene, matrix["scenes"][key]["sha256"])
        model = mj.MjModel.from_binary_path(str(scene))
        d = mj.MjData(model)
        ids = [study.toe.geometry(model, side) for side in (0, 1)]
        for r in selected:
            if course(r) == key:
                results.append(compare(root, r, index, model, d, ids[r["foot"]]))
    stats = summarize(results)
    check(study.REPORT, toe_sha)
    write_json(
        OUTPUT,
        dict(
            summary_sha256=foot["summary_sha256"],
            matrix_sha256=foot["matrix_sha256"],
            toe_sha256=toe_sha,
            source_sha256=sha(Path(__file__)),
            mujoco=mj.__version__,
            scope="Post hoc on 39 first adaptive Relay hits. Replay sampled qpos with mj_fwdPosition. "
            "Raw wall flags require positive solver force. Saved poses do not include velocities, applied inputs "
            "or the solver state. Filter geometric candidates with loaded constraint indices and identical deck "
            "normal sign tests. Keep all candidates. The deepest signed distance is a representative geometry, "
            "not proof of peak force or which candidate carried force. Report mixed zones explicitly.",
            stations="Contact midpoint projected on local forward axis over the full seven-capsule foot envelope "
            "including radii. Split into equal heel, middle and toe thirds. Also project onto the contacted "
            "capsule centerline clipped to [0,1] from rear to forward. Positive below_top_mm means below the deck top. "
            "Entry is a negative-x normal facing an approaching foot, exit a positive-x normal.",
            clearance="At onset minus 2 ms, intersect all seven capsule volumes with the vertical plane through the "
            "contacted deck face. Minimum section z minus deck top is edge_mm. Negative means a static vertical "
            "deficit, not motor command or measured penetration. Null means the foot did not span the edge x. "
            "Compare both poses at the same pre-Relay time and face, and separately at each arm's own onset. "
            "Arc uses the first same-foot event on or after the alert. A delay is not a disappearance. "
            "No interpolation between physics ticks, force attribution or ground truth used for policy.",
            stats=stats,
            rows=results,
        ),
    )
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    run()
