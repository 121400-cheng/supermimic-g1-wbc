"""Post-hoc trial. Select the trajectory AND the link at admission, then latch until release."""

from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from tools import eval_accord as ev, accord_contact as ac
from tools.step_data import check, sha
from tools.train_step import write_json
from tools.pact_rt.overlay import change
from tools.servo_stress import require

OUT = ev.REVIEW / "switch.json"
KEYS = ("passed", "fall", "clean_pass", "stop", "ticks", *ev.HASHES.values())


def build(root):
    # The experimental runner is isolated. Reuse the "accord" process argument
    # locally; the report stores distinct names and does not touch primary outputs.
    folder = root / "build"
    configure = Path("tools/accord_rt/build.sh").read_text().split("cmake --build")[0]
    script = root / "prepare.sh"
    script.write_text(
        configure.replace(
            'src="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"',
            'src="$PWD/tools/accord_rt"',
        )
    )
    subprocess.run(["bash", script, folder], check=True)
    runner = folder / "pact/strata/tempo/landing/anchor/runner"
    plan = runner / "anchor_plan.hpp"
    ctrl = runner / "control_reach.hpp"
    p = change(
        plan.read_text(),
        "double lowest=1.e9,baseUse=0.;",
        "double lowest=1.e9,baseUse=0.; int winner=tr.ends;",
    )
    p = change(p, "lowest=objective;", "lowest=objective;winner=tr.ends;")
    p = change(
        p,
        "    run(initial.rise,0);",
        """    const int alternatives=tr.ends && tr.installOn ? 2:1;
    for(int arm=0;arm<alternatives;arm++){
        if(alternatives==2)tr.ends=arm;
        run(initial.rise,0);""",
    )
    p = change(
        p,
        "    // Common-state diagnostic,",
        """    }
    tr.ends=winner;
    // Common-state diagnostic,""",
    )
    c = change(
        ctrl.read_text(),
        "const bool ends_,predict_;",
        "const bool ends_,predict_; bool link_{};",
    )
    c = change(c, "newSender_.reset();", "newSender_.reset();link_=false;")
    c = change(
        c,
        "if(m.stage)e.used_ms=scheduled_;",
        """if(m.stage)e.used_ms=scheduled_;
        if(ends_ && predict_){
            if(!m.stage)link_=false;
            else if(m.millis==0)link_=e.ends;
            e.ends=e.newRx=link_;
        }""",
    )
    c = change(
        c,
        "const bool shaped=tx_ &&",
        "const bool shaped=tx_ && (!(ends_&&predict_) || link_) &&",
    )
    plan.write_bytes(p.encode())
    ctrl.write_bytes(c.encode())
    hashes = {f.name: sha(f) for f in (ctrl, plan)}
    subprocess.run(
        ["cmake", "--build", folder, "--target", "g1_reach_sim", "-j", "2"], check=True
    )
    for f in ctrl, plan:
        check(f, hashes[f.name])
    (root / "g1_span_sim").symlink_to(runner / "g1_accord_sim")
    return hashes


def summarize(rows):
    require(
        len({(r["case"], r["seed"]) for r in rows}) == len(rows) == 80,
        "Switch coverage",
    )
    result = {}
    for group in ("gaps", "regression", "nongap", *ev.GROUPS):
        sub = [
            r
            for r in rows
            if (r["group"] in ev.GROUPS if group == "gaps" else r["group"] == group)
        ]
        bits = [i for r in sub for i in r["choices"]]
        result[group] = dict(
            n=len(sub),
            plans=len(bits),
            dual=sum(bits),
            mixed=sum(len(set(r["choices"])) > 1 for r in sub),
            **{
                k: sum(r["switch"][k] for r in sub)
                for k in (
                    "passed",
                    "fall",
                    "clean_pass",
                    "stop",
                    "above950",
                    "forced600",
                )
            },
            pairs={
                k: ac.paired(
                    [dict(arms=dict(switch=r["switch"], other=r[k])) for r in sub],
                    "switch",
                    "other",
                )
                for k in ("release", "forecast", "accord")
            },
        )
    return result


def run():
    spec = ev.read(ev.ROOT / "matrix.json")
    plan = spec["protocol"]
    for k, h in plan["sources"].items():
        check(Path(k), h)
    data = ev.read(ev.ROOT / "summary.json")
    check(ev.ROOT / "matrix.json", data["matrix_sha256"])
    ref = {(r["case"], r["actor"]): r for r in data["episodes"]}
    cases = plan["cases"]
    schedule = ev.pv.old.timings()
    with (
        TemporaryDirectory(prefix="accord-switch-") as tmp,
        ThreadPoolExecutor(5) as pool,
    ):
        root = Path(tmp)
        hashes = build(root)
        files = {
            "meta.txt": (
                ev.pv.old.OLD / "relay_s1/meta.txt",
                ev.pv.old.relay.prior.CONTROL_SHA,
            )
        }
        for k, h in plan["models"].items():
            files[k + ".onnx"] = (
                Path("runs/g1_" + k.split("_")[0]) / "models" / k / "perceptive.onnx",
                h,
            )
        for c in cases:
            k = c["course"]
            files[k + ".mjb"] = (ev.ROOT / (k + ".mjb"), spec["scenes"][k]["sha256"])
        for name, (src, h) in files.items():
            check(src, h)
            if src.is_absolute():
                (root / name).symlink_to(src)
            else:
                ev.stream(src, root / name)

        def batch(name):
            dst = root / name
            dst.mkdir()
            for f in files:
                (dst / f).symlink_to(root / f)
            for seed in ev.SEEDS:
                (dst / ("accord_" + seed)).mkdir()

            def trial(c, seed):
                actor = "accord_" + seed
                v = ev.sim.execute(root, dst, actor, c, schedule, spec["scenes"])
                d = ac.columns((dst / v["diag"]).read_bytes(), ac.DIAG)
                obs = ac.columns((dst / v["csv"]).read_bytes(), ac.OBS)
                idx = np.flatnonzero(ac.previous_stage.validate(d, "strata"))
                choices = d["ends"][idx].astype(int).tolist()
                active = d["stage"] > 0
                require(
                    np.array_equal(d["txActive"] > 0, active & (d["ends"] > 0)),
                    "Link enable",
                )
                for i, t in enumerate(idx, 1):
                    use = active & (d["ordinal"] == i)
                    require(
                        np.all(d["ends"][use] == choices[i - 1])
                        and np.all(d["newRx"][use] == choices[i - 1]),
                        "Mid-plan switch",
                    )
                ac.previous_stage.receiver_metrics(obs, d, "strata")
                scores = ac.pc.slew.count(
                    ac.pc.slew.channels(d, "in"), ac.pc.slew.channels(d, "out")
                )
                row = dict(case=c["case"], seed=seed, group=c["group"], choices=choices)
                for a in ("release", "accord", "forecast"):
                    row[a] = {k: ref[c["case"], a + "_" + seed][k] for k in KEYS}
                if len(set(choices)) <= 1:
                    control = "accord" if any(choices) else "forecast"
                    require(
                        all(
                            v[k] == row[control][k]
                            for k in (
                                "csv_sha256",
                                "pose_sha256",
                                "servo_sha256",
                                "drive_sha256",
                            )
                        ),
                        "Fixed action does not match " + v["case"],
                    )
                row["switch"] = dict(
                    **{k: v[k] for k in KEYS},
                    above950=scores["above950"],
                    forced600=scores["forced600"],
                )
                return row

            return [
                j.result()
                for j in [pool.submit(trial, c, s) for c in cases for s in ev.SEEDS]
            ]

        rows = batch("first")
        stats = summarize(rows)
        print(stats["gaps"], flush=True)
        require(rows == batch("second"), "Switch changed")
        write_json(
            OUT,
            dict(
                rows=rows,
                stats=stats,
                source_sha256=sha(Path(__file__)),
                matrix_sha256=data["matrix_sha256"],
                summary_sha256=sha(ev.ROOT / "summary.json"),
                patched=hashes,
                repeated=True,
                promote=False,
            ),
        )


if __name__ == "__main__":
    run()
