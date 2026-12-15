"""Exploratory first-plan dose response. Only three historical s1 conditions select the gain."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from tools import eval_tempo as ev, eval_span as sim
from tools.arc_toe import columns
from tools.landing_rt.overlay import replace
from tools.servo_stress import require
from tools.step_data import check, sha
from tools.train_step import write_json

OUT = ev.REVIEW / "dose.json"
CAL = (*ev.LOSSES, "gap244_offset104_v80_combined")
GRID = tuple("mix" + str(n) for n in range(9))
EXTRA = ((224, -108, 79), (238, 99, 82), (254, -90, 80), (265, 116, 81))
LINKS = ("primary", "both", "stress")
KEYS = (
    "passed",
    "fall",
    "stop",
    "clean_pass",
    "max_lateral_m",
    "ticks",
    *ev.HASHES.values(),
)


def cases(spec):
    main = spec["protocol"]["cases"]
    old = main + ev.landing_choice.cases() + ev.prior_stage.anchor_check.cases()
    rows = []
    for i, (w, o, v) in enumerate(EXTRA):
        course = f"gap{w}_offset{o}"
        seed = 399801 + i
        require(
            all(c["course"] != course and c["seed"] != seed for c in old),
            "Repeated course",
        )
        for c in main[8 + i * 5 : 13 + i * 5]:
            if c["group"] in LINKS:
                flags = c["flags"].copy()
                flags[flags.index("--seed") + 1] = str(seed)
                rows.append(
                    dict(
                        c,
                        course=course,
                        case=f"{course}_v{v}_" + c["group"],
                        width_mm=w,
                        offset_mm=o,
                        speed_cm_s=v,
                        seed=seed,
                        flags=flags,
                    )
                )
    require(len(rows) == 12, "Missing transfer")
    return rows


def build(path):
    subprocess.run(
        ["bash", "tools/tempo_rt/build.sh", path], check=True, stdout=subprocess.DEVNULL
    )
    root = path / "landing/anchor/runner"
    h = root / "control_reach.hpp"
    text = replace(
        h.read_text(),
        "const std::string mode_;",
        "const double dose_; const std::string mode_;",
    )
    text = replace(
        text,
        "mode_(name(s)),",
        """dose_(name(s).starts_with("mix") ? (s[3]-'0')/8. : 0.),
        mode_(name(s).starts_with("mix") ? "guard" : name(s)),""",
    )
    text = replace(text, "const auto tau=e.constrained ?", "auto tau=e.constrained ?")
    # Two simulated sender models, blended before the original joint authority checks.
    text = replace(
        text,
        "for(int j=0;j<12;++j){",
        """if(e.held && dose_>0.){
            const auto alternate=inverse_.step(x,cfg,e.actuator,m.q,m.dq,m.ddq,allowed && m.stage,
                                                planner_.path(),m.rise_ms,m.millis);
            for(int i=0;i<12;++i)
                tau[i]=float(std::lerp(double(tau[i]),double(alternate[i]),dose_));
        }
        for(int j=0;j<12;++j){""",
    )
    h.write_bytes(text.encode())
    stamp = sha(h)
    subprocess.run(
        ["cmake", "--build", path, "--target", "g1_reach_sim", "-j", "2"],
        check=True,
        stdout=subprocess.DEVNULL,
    )
    check(h, stamp)
    (path / "g1_span_sim").symlink_to(root / "g1_tempo_sim")
    return dict(header_sha256=stamp, binary_sha256=sha(root / "g1_tempo_sim"))


def rank(rows):
    # Score every eighth. Prefer a region whose immediate neighbours also avoid falls.
    by = {a: [r for r in rows if r["arm"] == a] for a in GRID}
    for batch in by.values():
        require(
            len(batch) == 3
            and {r["case"] for r in batch} == set(CAL)
            and all(
                r["seed"] == "s1" and r["held"] == 1 and not r["stop"] for r in batch
            ),
            "Calibration coverage",
        )

    def score(i):
        group = by[GRID[i]]
        adjacent = [r for j in (max(0, i - 1), min(8, i + 1)) for r in by[GRID[j]]]
        return (
            sum(r["fall"] for r in group),
            -sum(r["passed"] for r in group),
            sum(r["fall"] for r in adjacent),
            -sum(r["passed"] for r in adjacent),
            max(r["max_lateral_m"] for r in group),
            i,
        )

    return GRID[min(range(9), key=score)]


def stats(rows, chosen, jobs):
    arms = ["landing", "guard", chosen, "tide"]
    require(
        len(rows) == 96
        and {(r["arm"], r["case"], r["seed"]) for r in rows}
        == {(a, c["case"], s) for c in jobs for s in ev.SEEDS for a in arms},
        "Unmatched follow-up",
    )
    scores = {}
    for a in arms:
        same = [r for r in rows if r["arm"] == a]
        scores[a] = {
            k: sum(r[k] for r in same)
            for k in ("passed", "fall", "clean_pass", "stop", "held")
        }
    return scores


def run():
    spec = ev.read(ev.ROOT / "matrix.json")
    plan = spec["protocol"]
    for k, h in plan["sources"].items():
        check(Path(k), h)
    with TemporaryDirectory(prefix="dose-") as tmp, ThreadPoolExecutor(6) as pool:
        root = Path(tmp)
        binary = pool.submit(build, root / "trial")
        jobs = cases(spec)
        back = [c for c in plan["cases"] if c["group"] == "regression"]
        protocol = dict(
            matrix_sha256=sha(ev.ROOT / "matrix.json"),
            source_sha256=sha(Path(__file__)),
            cases=jobs,
            cal=list(CAL),
            grid=list(GRID),
            criteria="Min falls / max passes, then same for adjacent gains, min worst lateral, min dose. Sim only.",
        )
        stamp = ev.ROOT.parent / "dose_grid_protocol.json"
        if not stamp.exists():
            write_json(stamp, protocol)
        require(ev.read(stamp) == protocol, "Dose protocol changed")
        files = {}
        scenes = {}
        for k, h in plan["models"].items():
            files[k + ".onnx"] = (
                Path("runs/g1_" + k.split("_")[0]) / "models" / k / "perceptive.onnx",
                h,
            )
        files["meta.txt"] = (
            ev.pv.old.OLD / "relay_s1/meta.txt",
            ev.pv.old.relay.prior.CONTROL_SHA,
        )
        for name, c in {c["course"]: c for c in back + jobs}.items():
            if c["group"] == "regression":
                f = ev.ROOT / (name + ".mjb")
                scenes[name] = spec["scenes"][name]
            else:
                f = root / (name + ".mjb")
                gaps = ev.pv.old.relay.prior.step.new_scene(f, c)
                scenes[name] = dict(sha256=sha(f), gaps_m=[list(x) for x in gaps])
                ev.pv.old.relay.prior.stride.old.validate_geometry(
                    c, scenes[name]["gaps_m"]
                )
            files[f.name] = (f, scenes[name]["sha256"])
        timing = ev.pv.old.timings()
        executable = binary.result()
        check(
            root / "trial/landing/anchor/runner/base/libg1_controller.so",
            plan["native"]["libg1_controller.so"],
        )

        def run_block(label, tasks):
            dst = root / label
            dst.mkdir()
            for name, (f, h) in files.items():
                check(f, h)
                (dst / name).symlink_to(f.resolve())

            def collect(a, s, c):
                actor = a + "_" + s
                r = sim.execute(root / "trial", dst, actor, c, timing, scenes)
                d = columns(
                    (dst / r["diag"]).read_bytes(), "held stage elapsed ff".split()
                )
                starts = (d["stage"] > 0) & (d["elapsed"] == 0)
                require(d["ff"].max() <= 4.00001, "FF cap")
                return dict(
                    arm=a,
                    seed=s,
                    case=c["case"],
                    group=c["group"],
                    held=int(d["held"][starts].sum()),
                    **{k: r[k] for k in KEYS},
                )

            for a, s, _ in tasks:
                (dst / (a + "_" + s)).mkdir(exist_ok=True)
            return [f.result() for f in [pool.submit(collect, *job) for job in tasks]]

        calibration = [(a, "s1", c) for a in GRID for c in back if c["case"] in CAL]
        table = run_block("cal", calibration)
        choice = rank(table)
        print(
            "chosen",
            choice,
            [
                (r["arm"], r["case"], r["passed"], r["fall"])
                for r in table
                if r["arm"] == choice
            ],
            flush=True,
        )
        tasks = [
            (a, s, c)
            for a in ("landing", "guard", choice, "tide")
            for c in jobs
            for s in ev.SEEDS
        ]
        tests = [(choice, s, c) for c in back for s in ev.SEEDS]
        group = run_block("transfer", tasks + tests)
        report = stats(group[: len(tasks)], choice, jobs)
        print(report, flush=True)
        require(
            table == run_block("repeat_cal", calibration)
            and group == run_block("repeat", tasks + tests),
            "Non-reproducible",
        )
        write_json(
            OUT,
            dict(
                protocol=protocol,
                build=executable,
                scenes=scenes,
                calibration=table,
                selected=choice,
                rows=group[: len(tasks)],
                regression=group[len(tasks) :],
                scores=report,
                repeated=True,
                promote=False,
            ),
        )


if __name__ == "__main__":
    run()
