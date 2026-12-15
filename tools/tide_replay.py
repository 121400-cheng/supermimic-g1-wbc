"""Unmodified Tide controller except for the alternate joint predictor, post hoc."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import shutil
import subprocess
import tempfile
import numpy as np

from tools import (
    eval_tide as ev,
    tide_joint as fit,
    span_edge as edge,
    tide_transfer as height,
)
from tools.step_data import check, sha
from tools.servo_stress import require
from tools.train_step import write_json

OUT = ev.REVIEW / "pose.json"
ROOT = ev.ROOT.parent / "pose"


def patch(name, s):
    if name == "vertical.hpp":
        key = "const auto first=layer(f,w0,b0);"
        require(s.count(key) == 1 and s.count("public:") == 1, "History changed")
        return s.replace(
            "public:", "public:\n    std::array<double,124> input{};"
        ).replace(key, "input=f;" + key)
    require(
        name == "sweep.hpp" and s.count("span::future::predict(x,t)") == 1,
        "Pose hook changed",
    )
    return '#include "../tide_pose/predict.hpp"\n' + s.replace(
        "span::future::predict(x,t)", "tide::pose::predict(z.input,t)"
    )


def build(where):
    source = Path("tools/tide_rt")
    rt = where / source
    rt.mkdir(parents=True)
    for d in (
        "cpp_deploy",
        "tools/pivot_rt",
        "tools/arc_rt",
        "tools/span_future",
        "tools/span_rt",
        "tools/tide_pose",
        "tools/cadence_rt",
        "tools/foresight_rt",
        "tools/rebound_rt",
        "tools/relay_rt",
    ):
        (where / d).symlink_to(Path(d).resolve(), target_is_directory=True)
    for f in source.iterdir():
        if f.is_file():
            shutil.copyfile(f, rt / f.name)
    hashes = {}
    for name in ("vertical.hpp", "sweep.hpp"):
        hdr = rt / name
        hdr.write_bytes(patch(name, hdr.read_text(encoding="utf8")).encode())
        hashes[name] = sha(hdr)
    folder = where / "build"
    subprocess.run(["bash", rt / "build.sh", folder], check=True)
    (folder / "g1_span_sim").symlink_to(folder / "g1_tide_sim")
    return folder, hashes


def collect(temp):
    output = ROOT
    root = ev.ROOT
    doc = ev.read(root / "summary.json")
    check(root / "matrix.json", doc["matrix_sha256"])
    spec = ev.read(root / "matrix.json")
    for k, h in spec["protocol"]["sources"].items():
        check(Path(k), h)
    require(doc["complete"], "Incomplete Tide study")
    cases = [c for c in ev.matrix() if c["group"] not in ("regression", "nongap")]
    folder, header_hash = build(temp)
    for c in cases:
        file = c["course"] + ".mjb"
        shutil.copyfile(root / file, temp / file)
        check(temp / file, spec["scenes"][c["course"]]["sha256"])
    for name, h in spec["protocol"]["models"].items():
        dst = temp / (name + ".onnx")
        shutil.copyfile(
            Path("runs/g1_" + name.split("_")[0]) / "models" / name / "perceptive.onnx",
            dst,
        )
        check(dst, h)
    shutil.copyfile(ev.pv.old.OLD / "relay_s1/meta.txt", temp / "meta.txt")
    check(temp / "meta.txt", ev.pv.old.relay.prior.CONTROL_SHA)
    work = [("tide_" + s, c) for c in cases for s in ev.SEEDS]
    timings = ev.pv.old.timings()

    def execute(item):
        a, c = item
        return ev.prior_stage.execute(folder, temp, a, c, timings, spec["scenes"])

    with ThreadPoolExecutor(6) as pool:
        for s in ev.SEEDS:
            (temp / ("tide_" + s)).mkdir()
        data = list(pool.map(execute, work))
        for s in ev.SEEDS:
            path = temp / ("tide_" + s)
            path.rename(temp / ("repeat_" + s))
            path.mkdir()
        require(data == list(pool.map(execute, work)), "Unstable timing replay")

    output.mkdir(parents=True, exist_ok=True)
    for r in data:
        for k, h in ev.HASHES.items():
            dest = output / r[k]
            dest.parent.mkdir(parents=True, exist_ok=True)
            if not dest.exists():
                shutil.copyfile(temp / r[k], dest)
            check(dest, r[h])
    write_json(
        output / "capture.json",
        dict(
            episodes=data,
            summary_sha256=sha(root / "summary.json"),
            header_sha256=header_hash,
            model_sha256=sha(fit.WEIGHTS),
            predict_sha256=sha(fit.HEADER),
            repeated=len(data),
        ),
    )


def stats(rows):
    actions = [r for r in rows if r["valid"] and not r["skip"]]
    trials = [r for r in rows if r["window"]]
    pairs = [
        (r["tide_mm"], r["edge_mm"])
        for r in rows
        if r["tide_mm"] is not None and r["edge_mm"] is not None
    ]
    return dict(
        n=len(rows),
        passed=sum(r["passed"] for r in rows),
        fall=sum(r["fall"] for r in rows),
        clean=sum(r["clean_pass"] for r in rows),
        gains=sum(r["passed"] and not r["before"] for r in rows),
        losses=sum(not r["passed"] and r["before"] for r in rows),
        hits=len(trials),
        denominator=sum(r["valid"] for r in rows),
        accepted=len(actions),
        predicted=sum(r["shortfall"] > 0 for r in actions),
        clear=sum(r["window"]["clear_since_alert_120ms"] for r in trials),
        paired=len(pairs),
        below=sum(y < 0 for x, y in pairs),
        median_gain_mm=edge.edge.median([y - x for x, y in pairs]),
    )


def report():
    import mujoco as mj

    doc = ev.read(ROOT / "capture.json")
    check(ev.ROOT / "summary.json", doc["summary_sha256"])
    spec = ev.read(ev.ROOT / "matrix.json")
    orig = ev.read(ev.ROOT / "summary.json")
    check(ev.ROOT / "matrix.json", orig["matrix_sha256"])
    main = ev.read(ev.REVIEW / "edge.json")
    require(main["summary_sha256"] == doc["summary_sha256"], "Mismatched matrix")
    index = {(r["actor"], r["case"]): r for r in orig["episodes"]}
    result = {(r["actor"], r["case"]): r for r in doc["episodes"]}
    rows = []
    course = None
    for row in main["rows"]:
        seed, case = row["seed"], row["case"]
        ctrl = index["relay_" + seed, case]
        ref = result["tide_" + seed, case]
        for k, h in ev.HASHES.items():
            check(ROOT / ref[k], ref[h])
        if course != ref["course"]:
            course = ref["course"]
            scene = ev.ROOT / (course + ".mjb")
            check(scene, spec["scenes"][course]["sha256"])
            m = mj.MjModel.from_binary_path(str(scene))
            d = mj.MjData(m)
            ids = [edge.toe.toe.geometry(m, side) for side in range(2)]
        x = edge.load_trial(ROOT, ref)
        check(ev.ROOT / ctrl["pose"], ctrl["pose_sha256"])
        poses = np.fromfile(ev.ROOT / ctrl["pose"], dtype="<f8").reshape(-1, 37)
        side = row["foot"]
        t = None if side is None else row["pulse_ms"] // 2
        edge.toe.prefix(poses, x["poses"], t)
        require(
            edge.toe.first(x["d"]["adaptive"]) == (None if t is None else (t, side)),
            "Wrong first alert",
        )
        item = dict(
            case=case,
            seed=seed,
            group=row["group"],
            before=row["arms"]["tide"]["passed"],
            **{
                k: ref[k]
                for k in ("passed", "clean_pass", "fall", "stop", *ev.HASHES.values())
            },
            tide_mm=None,
            edge_mm=None,
            window=None,
            shortfall=None,
            valid=False,
            skip=None,
        )
        if row["onset_ms"] is not None:
            onset = row["onset_ms"] // 2
            log = height.at_alarm(ROOT / ref["diag"], t, side)
            item.update(
                valid=row["height"]["frozen_edge_mm"] is not None,
                skip=int(log["skip"]),
                shortfall=log["shortfall"],
                window=edge.window(x["wall"][side], x["events"][side], t, onset),
                tide_mm=row["arms"]["tide"]["section"].get("edge_mm"),
                edge_mm=edge.section(
                    m, d, ids[side], x["poses"], onset, row["arms"]["relay"]["contact"]
                ).get("edge_mm"),
            )
        rows.append(item)
    require(len(rows) == len(result) == doc["repeated"] == 60, "Missing pose run")
    scores = stats(rows)
    write_json(
        OUT,
        dict(
            rows=rows,
            stats=scores,
            repeated=60,
            edge_sha256=sha(ev.REVIEW / "edge.json"),
            fit_sha256=sha(fit.OUT),
            source_sha256=sha(Path(__file__)),
            headers=doc["header_sha256"],
            scope="Exploratory replacement of joint extrapolation only on the same 60 conditions. Original screen unchanged.",
        ),
    )
    print(scores)


if __name__ == "__main__":
    study = ev.read(fit.OUT)
    check(fit.WEIGHTS, study["weights_sha256"])
    check(fit.HEADER, study["header_sha256"])
    with tempfile.TemporaryDirectory(prefix="tide-pose-") as tmp:
        collect(Path(tmp))
    report()
