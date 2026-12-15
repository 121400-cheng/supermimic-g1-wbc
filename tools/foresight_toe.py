"""Measure physical toe and sole displacement on matched pre-alert poses, without policy input."""

import numpy as np

from tools import eval_foresight as ev
from tools.step_data import check, sha
from tools.servo_stress import require
from tools.train_step import write_json
from pathlib import Path


def geometry(model, side):
    import mujoco as mj

    ankle = model.body(
        "robot/" + ("left" if side == 0 else "right") + "_ankle_roll_link"
    ).id
    ids = np.flatnonzero(
        (model.geom_bodyid == ankle)
        & (model.geom_type == mj.mjtGeom.mjGEOM_CAPSULE)
        & (model.geom_contype > 0)
    )
    require(len(ids) == 7, "Unexpected contact geometry")
    return ids


def heights(model, data, ids, pose):
    import mujoco as mj

    data.qpos[:] = pose[1:]
    mj.mj_fwdPosition(model, data)
    xyz = data.geom_xpos[ids]
    radius = model.geom_size[ids, 0]
    axis = (
        data.geom_xmat[ids].reshape(-1, 3, 3)[:, :, 2] * model.geom_size[ids, 1, None]
    )
    sign = np.where(
        (axis @ data.xmat[model.geom_bodyid[ids[0]]].reshape(3, 3)[:, 0]) >= 0, 1, -1
    )
    toe = xyz + sign[:, None] * axis
    return (
        np.array(
            [
                np.min(toe[:, 2] - radius),
                np.min(xyz[:, 2] - np.abs(axis[:, 2]) - radius),
                np.max(toe[:, 0] + radius),
            ]
        )
        * 1000
    )


def run():
    import mujoco as mj

    root = ev.ROOT
    s = ev.read(ev.REVIEW / "summary.json")
    for key in ("summary", "matrix"):
        check(root / (key + ".json"), s["audit"][key + "_sha256"])
    check(ev.REVIEW / "events.json", s["events_sha256"])
    records = ev.read(root / "summary.json")["episodes"]
    rows = {(r["actor"], r["case"]): r for r in records}
    traces = {
        (r["actor"], r["case"]): r
        for r in ev.read(ev.REVIEW / "events.json")["episodes"]
    }
    scenes = ev.read(root / "matrix.json")["scenes"]
    result = []
    models = {}
    for (actor, case), ref in traces.items():
        if (
            actor[:-3] != "relay"
            or ref["group"] in ("regression", "nongap")
            or not ref["alerts"]
        ):
            continue
        first, side = ref["alerts"][0]
        alt = "predict" + actor[-3:]
        trial = traces[alt, case]
        require(
            trial["alerts"] and trial["alerts"][0] == [first, side],
            "First alert mismatch",
        )
        x, y = rows[actor, case], rows[alt, case]

        def poses(r):
            check(root / r["pose"], r["pose_sha256"])
            return np.fromfile(root / r["pose"], dtype="<f8").reshape(-1, 37)

        a, b = poses(x), poses(y)
        require(
            a[: first // 2 + 1].tobytes() == b[: first // 2 + 1].tobytes(),
            "Prefix divergence",
        )
        onset = next((e for e in ref["events"] if e["send_ms"] == first), None)
        course = x["course"]
        if course not in models:
            path = root / (course + ".mjb")
            check(path, scenes[course]["sha256"])
            model = mj.MjModel.from_binary_path(str(path))
            models[course] = (model, mj.MjData(model))
        model, data = models[course]
        ids = geometry(model, side)

        def diff(t):
            i = t // 2
            if i >= min(len(a), len(b)):
                return None
            return (
                heights(model, data, ids, b[i]) - heights(model, data, ids, a[i])
            ).tolist()

        d = dict(
            actor=actor,
            case=case,
            group=ref["group"],
            pulse_ms=first,
            foot=side,
            baseline_onset_ms=onset["onset_ms"] if onset else None,
            plus_20=diff(first + 20),
            plus_40=diff(first + 40),
            plus_60=diff(first + 60),
            before=diff(onset["onset_ms"] - 2) if onset else None,
            alt_contact_nearby=bool(
                onset
                and any(
                    e["foot"] == side and abs(e["onset_ms"] - onset["onset_ms"]) <= 10
                    for e in trial["events"]
                )
            ),
        )
        result.append(d)

    def summarize(items):
        out = dict(n=len(items))
        for k in ("before", "plus_20", "plus_40", "plus_60"):
            values = np.asarray([r[k] for r in items if r[k] is not None])
            if values.size:
                out[k] = dict(
                    n=len(values),
                    up=int((values[:, 0] > 0).sum()),
                    over_one_mm=int((values[:, 0] >= 1).sum()),
                    median=np.median(values, axis=0).tolist(),
                    min_toe=float(values[:, 0].min()),
                    max_toe=float(values[:, 0].max()),
                )
        return out

    matched = [r for r in result if r["baseline_onset_ms"] is not None]
    stats = dict(
        all=summarize(result),
        matched=summarize(matched),
        nearby=sum(r["alt_contact_nearby"] for r in matched),
    )
    write_json(
        ev.REVIEW / "toe.json",
        dict(
            summary_sha256=s["audit"]["summary_sha256"],
            source_sha256=sha(Path(__file__)),
            stats=stats,
            rows=result,
            scope="Post hoc. First forecast per paired Relay/Predict episode on the five new gap routes across six conditions. Require identical pose history through send. "
            "Differences Predict minus Relay in mm: lowest of seven forward capsule ends minus radius, lowest entire capsule surface, furthest forward x. "
            "Before is two ms before the forecast-matched Relay onset, even if Predict made contact earlier. Nearby counts same-side onsets within +/-10 ms. "
            "No estimate of distance to a specific wall. The first matched events are a subset, not all forecasts.",
        ),
    )
    print(stats)


if __name__ == "__main__":
    run()
