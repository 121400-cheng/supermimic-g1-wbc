"""Post-hoc local sensitivity. Keep the original seed and perturb geometry only."""

from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from tempfile import TemporaryDirectory
from tools import eval_pulse as ep
from tools.eval_pulse import ev, sha, check, require, write_json


def run():
    source = ep.REVIEW / "routes.json"
    prior = ev.read(source)
    protocol = prior["protocol"]
    native = ep.RUNNER / "g1_pulse_sim"
    check(native, protocol["native"])
    controls = ("defer", "pulse")
    centre = "gap246_offset99"
    original = {(r["case"], r["actor"]): r for r in prior["rows"]}
    weights = ev.pv.old.timings()
    rows = []
    scenes = {}
    with TemporaryDirectory(dir="/dev/shm") as td, ThreadPoolExecutor(7) as pool:
        root = Path(td)
        ep.prepare(root)
        files = [p for p in root.iterdir() if p.is_file() and p.suffix != ".mjb"]
        matrix = []
        for width in (242, 246, 250):
            for offset in (91, 99, 107):
                course = f"gap{width}_offset{offset}"
                for t in protocol["cases"]:
                    if t["course"] != centre or t["group"] not in (
                        "primary",
                        "jitter",
                        "dynamic",
                    ):
                        continue
                    c = dict(
                        t,
                        course=course,
                        width_mm=width,
                        offset_mm=offset,
                        case=t["case"].replace(centre, course),
                    )
                    if course not in scenes:
                        dest = root / (course + ".mjb")
                        if dest.exists():
                            raise RuntimeError("Unexpected reuse of old route")
                        g = ev.pv.old.relay.prior.step.new_scene(dest, c)
                        scenes[course] = dict(
                            gaps_m=[list(x) for x in g], sha256=sha(dest)
                        )
                    ev.pv.old.relay.prior.stride.old.validate_geometry(
                        c, scenes[course]["gaps_m"]
                    )
                    matrix.append(c)
        require(len(matrix) == 27 and len(scenes) == 9, "Grid geometry")
        design = dict(
            source=sha(Path(__file__)),
            parent=sha(source),
            native=sha(native),
            scenes=scenes,
            cases=matrix,
            arms=controls,
            scope="Exploratory adjacent geometries. Includes central replay of 12 prior episodes. Only geometry changes.",
        )
        write_json(ep.ROOT / "local.json", design)
        print("Grid", sha(ep.ROOT / "local.json"), flush=True)

        def trial(k):
            c, a, s = k
            actor = a + "_" + s
            with TemporaryDirectory(dir=root) as sub:
                dst = Path(sub)
                for f in files + [root / (c["course"] + ".mjb")]:
                    (dst / f.name).symlink_to(f)
                (dst / actor).mkdir()
                v = ev.sim.execute(root, dst, actor, c, weights, scenes)
                r = ep.metrics(dst, v, a)
                if c["course"] == centre:
                    base = original[c["case"], actor]
                    require(
                        all(v[k] == base[k] for k in ep.PHYSICAL),
                        "Central replay changed",
                    )
                return r

        rows = list(
            pool.map(
                trial, [(c, a, s) for c in matrix for a in controls for s in ev.SEEDS]
            )
        )
        require(len(rows) == 108, "Missing local trials")
        check(native, design["native"])
        check(source, design["parent"])
        check(Path(__file__), design["source"])
        write_json(ep.REVIEW / "local.json", dict(protocol=design, rows=rows))
        print("Central 12 exact, neighbors 96", flush=True)


if __name__ == "__main__":
    run()
