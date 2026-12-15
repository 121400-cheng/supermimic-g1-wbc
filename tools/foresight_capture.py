"""Replay historical Cadence cases and export only deployable 500 Hz inputs."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import shutil
import tempfile
from tools import eval_cadence as old
from tools.step_data import check, sha
from tools.servo_stress import require
from tools.train_step import write_json

ROOT = Path("runs/g1_foresight/capture")
BUILD = Path("/tmp/g1_foresight_capture")
HISTORY = "b12347fa71602cd48f1493e72b68be6ad9089b1be2ed394a7e084876297f5aee"


def collect():
    check(old.ROOT / "summary.json", HISTORY)
    doc = old.read(old.ROOT / "summary.json")
    check(old.ROOT / "matrix.json", doc["matrix_sha256"])
    spec = old.read(old.ROOT / "matrix.json")
    plan = spec["protocol"]
    for k, h in plan["sources"].items():
        check(Path(k), h)
    rows = [
        r for r in doc["episodes"] if r["actor"][:-3] in ("relay", "pivot", "cadence")
    ]
    require(len(rows) == 246, "Missing historical cases")
    timings = old.pv.old.timings()
    cases = {c["case"]: c for c in plan["cases"]}
    with (
        tempfile.TemporaryDirectory(prefix="capture-") as tmp,
        ThreadPoolExecutor(8) as pool,
    ):
        temp = Path(tmp)
        for name, h in plan["models"].items():
            dst = temp / (name + ".onnx")
            shutil.copyfile(
                Path("runs/g1_" + name.split("_")[0])
                / "models"
                / name
                / "perceptive.onnx",
                dst,
            )
            check(dst, h)
        shutil.copyfile(old.pv.old.OLD / "relay_s1/meta.txt", temp / "meta.txt")
        check(temp / "meta.txt", old.pv.old.relay.prior.CONTROL_SHA)
        for name, s in spec["scenes"].items():
            dst = temp / (name + ".mjb")
            shutil.copyfile(old.ROOT / dst.name, dst)
            check(dst, s["sha256"])
        for actor in {r["actor"] for r in rows}:
            (temp / actor).mkdir()
            (ROOT / actor).mkdir(parents=True, exist_ok=True)

        def run(r):
            v = old.execute(
                BUILD, temp, r["actor"], cases[r["case"]], timings, spec["scenes"]
            )
            for k, h in old.HASHES.items():
                require(
                    v[h] == r[h], "Historical replay changed " + r["case"] + " " + k
                )
            src = temp / (v["diag"] + ".f32")
            require(src.stat().st_size == v["ticks"] * 116 * 4, "Incomplete signals")
            path = r["actor"] + "/" + r["case"] + ".f32"
            shutil.copyfile(src, ROOT / path)
            return dict(r, features=path, features_sha256=sha(ROOT / path))

        episodes = []
        for row in pool.map(run, rows):
            episodes.append(row)
            if len(episodes) % 41 == 0:
                print(len(episodes), row["actor"], flush=True)
        sources = {
            f: sha(Path(f))
            for f in (
                "tools/foresight_capture.py",
                "tools/foresight_rt/signals.hpp",
                "tools/foresight_rt/capture.cmake",
                "tools/foresight_rt/capture.sh",
                "tools/foresight_rt/CMakeLists.txt",
            )
        }
        write_json(
            ROOT / "index.json",
            dict(
                episodes=episodes,
                summary_sha256=HISTORY,
                sources=sources,
                shape=["ticks", 116],
                dtype="<f4",
            ),
        )


if __name__ == "__main__":
    collect()
