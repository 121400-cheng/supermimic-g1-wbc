"""Vertical displacement at the first causal warning, evaluated on matched traces."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import shutil
import tempfile
from statistics import median, mean
from math import sqrt
import numpy as np

from tools import eval_tide as ev
from tools import span_edge
from tools.servo_stress import require
from tools.step_data import check, sha
from tools.train_step import write_json

PREV = ev.prior_stage
OUT = ev.REVIEW / "transfer.json"
MODES = ("static", "future", "tide")


def at_alarm(file, t, side):
    with file.open() as f:
        names = f.readline().strip().split(",")
        for _ in range(t + 1):
            line = f.readline().strip().split(",")
    data = {k: float(v) for k, v in zip(names, line, strict=True)}
    require(
        data["tick"] == t
        and data["adaptive"] == side
        and 40 <= data["eta"] <= 120
        and all(np.isfinite(v) for v in data.values()),
        "Unaligned alarm",
    )
    return data


def sample(ref, poses, log):
    t = ref["pulse_ms"] // 2
    pre = ref["onset_ms"] // 2 - 1
    row = at_alarm(log, t, ref["foot"])
    eta = row["eta"]
    # The controller predicts at ETA. Score separately against the two-sided
    # interpolated label there and the physical frame just before contact.
    estimated = t + eta / 2
    require(
        0 <= t < pre < len(poses) and estimated <= len(poses) - 1,
        "Truncated height label",
    )
    dz = 1000 * float(poses[pre, 3] - poses[t, 3])
    target = 1000 * (
        float(np.interp(estimated, np.arange(len(poses)), poses[:, 3]))
        - float(poses[t, 3])
    )
    arms = ref["arms"]
    h = arms["relay"]["section"].get("edge_mm")
    sub = None
    if h is not None and h < 0 and arms["span"]["control"]["skip"] == 0:
        face = arms["relay"]["contact"]["deepest"]
        top = face["contact_mm"][2] + face["below_top_mm"]
        # Height-only substitution, with a fixed true lip and true relative foot.
        sub = h - (row["deck"] + float(poses[pre, 3])) * 1000 + top
    return dict(
        case=ref["case"],
        seed=ref["seed"],
        group=ref["group"],
        send_ms=t * 2,
        pre_ms=pre * 2,
        eta_ms=eta,
        target_mm=target,
        pre_dz_mm=dz,
        true_edge_mm=h,
        frozen_edge_mm=sub,
        forecast=dict(static=0.0, future=row["old_dz_mm"], tide=row["dz_mm"]),
    )


def stats(rows):
    out = {}
    for mode in MODES:
        used = [r for r in rows if r["frozen_edge_mm"] is not None]
        corrected = [r["frozen_edge_mm"] + r["forecast"][mode] for r in used]

        def errors(key):
            e = [r["forecast"][mode] - r[key] for r in rows]
            return dict(
                rmse=sqrt(mean(v * v for v in e)),
                mae=mean(abs(v) for v in e),
                bias=mean(e),
            )

        out[mode] = dict(
            n=len(rows),
            eta=errors("target_mm"),
            pre=errors("pre_dz_mm"),
            deficit=len(used),
            recovered=sum(v < 0 for v in corrected),
            median_mm=median(corrected) if corrected else None,
        )
    return out


def historical(tmp):
    spec, _ = ev.freeze(ev.ROOT, ev.BUILD)
    parent = PREV.ROOT
    study = ev.read(parent / "summary.json")
    prior = ev.read(parent / "matrix.json")
    labels = ev.read(PREV.REVIEW / "edge.json")
    expected = ev.read(PREV.REVIEW / "vertical.json")
    check(PREV.REVIEW / "edge.json", expected["edge_sha256"])
    require(labels["summary_sha256"] == ev.PRIOR, "Not Span")
    index = {(r["actor"], r["case"]): r for r in study["episodes"]}
    timing = ev.pv.old.timings()
    cases = {c["case"]: c for c in prior["protocol"]["cases"]}
    (tmp / "g1_span_sim").symlink_to((ev.BUILD / "g1_tide_sim").resolve())
    for seed in ev.SEEDS:
        (tmp / ("span_" + seed)).mkdir()
    for name, h in spec["protocol"]["models"].items():
        dst = tmp / (name + ".onnx")
        shutil.copyfile(
            Path("runs/g1_" + name.split("_")[0]) / "models" / name / "perceptive.onnx",
            dst,
        )
        check(dst, h)
    shutil.copyfile(ev.pv.old.OLD / "relay_s1/meta.txt", tmp / "meta.txt")
    check(tmp / "meta.txt", ev.pv.old.relay.prior.CONTROL_SHA)
    for name, scene in prior["scenes"].items():
        dst = tmp / (name + ".mjb")
        shutil.copyfile(parent / dst.name, dst)
        check(dst, scene["sha256"])

    def replay(ref):
        case = ref["case"]
        actor = "span_" + ref["seed"]
        trial = PREV.execute(tmp, tmp, actor, cases[case], timing, prior["scenes"])
        old = index[actor, case]
        require(
            all(
                trial[key] == old[key]
                for key in ev.HASHES.values()
                if key != "diag_sha256"
            ),
            "Observer changed baseline",
        )
        if ref["onset_ms"] is None:
            return None
        base = index["relay_" + ref["seed"], case]
        check(parent / base["pose"], base["pose_sha256"])
        poses = np.fromfile(parent / base["pose"], dtype="<f8").reshape(-1, 37)
        span_edge.toe.prefix(
            poses,
            np.fromfile(tmp / trial["pose"], dtype="<f8").reshape(-1, 37),
            ref["pulse_ms"] // 2,
        )
        return sample(ref, poses, tmp / trial["diag"])

    with ThreadPoolExecutor(4) as pool:
        rows = [r for r in pool.map(replay, labels["rows"]) if r]
    scores = stats(rows)
    subset = {
        (r["case"], r["seed"]): r["frozen_edge_mm"]
        for r in rows
        if r["frozen_edge_mm"] is not None
    }
    require(
        len(rows) == 40
        and len(subset) == len(expected["rows"]) == 31
        and all(
            abs(subset[r["case"], r["seed"]] - r["frozen_edge_mm"]) < 1e-7
            for r in expected["rows"]
        ),
        "Reference mismatch",
    )
    write_json(
        OUT,
        dict(
            rows=rows,
            stats=scores,
            episodes=len(labels["rows"]),
            matrix_sha256=sha(ev.ROOT / "matrix.json"),
            source_sha256=sha(Path(__file__)),
            prior_sha256=sha(PREV.REVIEW / "vertical.json"),
            scope="Span historical first-alert replay. Four physical hashes per trial checked. Corrected sign holds true foot and lip fixed, changing only the vertical reference. The forecast is made at ETA, never queried at the measured onset.",
        ),
    )
    print(scores)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(prefix="tide-check-") as tmp:
        historical(Path(tmp))
