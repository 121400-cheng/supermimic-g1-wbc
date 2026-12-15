"""Post-hoc switched support model. Keep frozen parent trajectories as matched controls."""

from concurrent.futures import ThreadPoolExecutor
import numpy as np
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from tools import eval_pact as ev, pact_contact as pc
from tools.pact_rt.overlay import change
from tools.servo_stress import require
from tools.step_data import check, sha
from tools.train_step import write_json

OUT = ev.REVIEW / "release.json"
ARMS = ("strata", "contact", "release")
PATCH = Path("tools/pact_release.inc")
KEYS = (
    "passed",
    "fall",
    "clean_pass",
    "stop",
    "ticks",
    "csv_sha256",
    "pose_sha256",
    "servo_sha256",
    "drive_sha256",
)


def build(root):
    with (root / "build.log").open("wb") as log:
        subprocess.run(
            ["bash", "tools/pact_rt/build.sh", root / "build"], check=True, stdout=log
        )
        runner = root / "build/strata/tempo/landing/anchor/runner"
        header = runner / "contact.hpp"
        h = Path("tools/pact_rt/contact.hpp").read_text()
        h = change(h, "double utilization{}", "double duty{},utilization{}")
        h = change(
            h,
            "    bool prepare(",
            "    std::array<double,51> schedule{}; std::array<double,9> freeBlock{};\n    bool prepare(",
        )
        h = change(
            h,
            "return mju_cholFactor(schur.data()",
            """for(int i=0;i<3;i++)for(int j=0;j<3;j++)freeBlock[i*3+j]=schur[(i+5)*L+j+5];
        if(mju_cholFactor(freeBlock.data(),3,1e-10)!=3)return false;
        return mju_cholFactor(schur.data()""",
        )
        h = change(
            h, "double pitch,double load)", "double pitch,double load,bool transient)"
        )
        h = change(
            h,
            "Rollout result;",
            "Rollout result; Constraint anchor{};bool bearing=!transient || schedule[0]>=.50;",
        )
        h = change(
            h,
            "mju_cholSolve(lambda.data(),schur.data(),rhs.data(),L);",
            PATCH.read_text(),
        )
        h = change(
            h,
            "const double error=dot(J[j],x)-(j<5?0.:command[j-5]);",
            "if(j<5 && !bearing){continue;} const double error=dot(J[j],x)-(j<5?anchor[j]:command[j-5]);",
        )
        plan = runner / "anchor_plan.hpp"
        p = change(
            plan.read_text(), '#include "contact.hpp"', '#include "./contact.hpp"'
        )
        p = change(p, "int txActive{},", "bool transient{};int txActive{},")
        p = change(
            p,
            "pact::Linearization linear;",
            """pact::Linearization linear;
        for(int i=0;i<=50;i++)linear.schedule[i]=tr.motion->support(1-side,.004*i);""",
        )
        p = change(p, "ext,roll,pitch,load);", "ext,roll,pitch,load,tr.transient);")
        p = change(p, "tr.rot_r,tr.rot_p,load);", "tr.rot_r,tr.rot_p,load,true);")
        p = change(p, "1000.*std::clamp((load-.35)/.55,0.,1.)*test.at", "1000.*test.at")
        p = change(p, "tr.shadowForce=test.force;", "tr.shadowForce=test.duty;")
        p = p.replace(
            "confidence*response.at", "(tr.transient?1.:confidence)*response.at"
        )
        cfile = runner / "control_reach.hpp"
        c = change(
            cfile.read_text(),
            'whole_(mode_=="contact"',
            'whole_(mode_=="release" || mode_=="contact"',
        )
        c = change(
            c, "e.wrenchOn=whole_;", 'e.transient=mode_=="release";e.wrenchOn=whole_;'
        )
        main = runner / "main.cpp"
        m = change(
            main.read_text(),
            'if(opt.response.starts_with("strata@")',
            'if(opt.response.starts_with("release@") || opt.response.starts_with("strata@")',
        )
        for path, text in ((header, h), (plan, p), (cfile, c), (main, m)):
            path.write_bytes(text.encode())
        hashes = {f.name: sha(f) for f in (header, plan, cfile, main)}
        subprocess.run(
            ["cmake", "--build", root / "build", "--target", "g1_reach_sim", "-j", "2"],
            stdout=log,
            check=True,
        )
        for f in (header, plan, cfile, main):
            check(f, hashes[f.name])
        (root / "g1_span_sim").symlink_to(runner / "g1_pact_sim")
        return hashes


def summarize(rows):
    require(
        len(rows) == len({(r["case"], r["seed"]) for r in rows}) == 50, "Switch sample"
    )
    result = {
        a: {
            k: sum(r[a][k] for r in rows)
            for k in ("passed", "fall", "clean_pass", "stop")
        }
        for a in ARMS
    }
    for name in ("contact", "release"):
        items = []
        for row in rows:
            x = row[name]["start"]
            y = row["strata"]["start"]
            if not x or not y:
                continue
            require(
                x["tick"] == y["tick"]
                and x["eta"] == y["eta"]
                and x["side"] == y["side"],
                "Unmatched start",
            )
            if x["signature"] == y["signature"]:
                continue
            items.append((x["height"] - y["height"], x["lift"] - y["lift"], x["duty"]))
        require(len(items) > 0, "No changed trials")
        a, b, d = np.array(items).T
        result[name].update(
            changed=len(items),
            nonzero=int((abs(b) > 1e-5).sum()),
            direction=int((a * b > 0).sum()),
            mean_duty=float(d.mean()),
            zero_mae=float(abs(a).mean()),
            mae=float(abs(a - b).mean()),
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
    cases = [c for c in plan["cases"] if c["group"] in ev.GROUPS]
    schedule = ev.pv.old.timings()
    with (
        TemporaryDirectory(prefix="pact-release-") as tmp,
        ThreadPoolExecutor(4) as pool,
    ):
        root = Path(tmp)
        buildlog = pool.submit(build, root)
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
        for name, (src, digest) in files.items():
            ev.stream(src, root / name)
            check(root / name, digest)
        hashes = buildlog.result()
        check(
            root / "build/strata/tempo/landing/anchor/runner/base/libg1_controller.so",
            plan["native"]["libg1_controller.so"],
        )

        def batch(repeat):
            dst = root / repeat
            dst.mkdir()
            for name in files:
                (dst / name).symlink_to(root / name)
            for a in ARMS:
                for seed in ev.SEEDS:
                    (dst / (a + "_" + seed)).mkdir()

            def collect(c, seed):
                row = dict(case=c["case"], seed=seed, group=c["group"])
                for a in ARMS:
                    actor = a + "_" + seed
                    r = ev.sim.execute(root, dst, actor, c, schedule, spec["scenes"])
                    if a != "release":
                        require(
                            all(r[k] == ref[c["case"], actor][k] for k in KEYS),
                            "Parent trajectory changed",
                        )
                    row[a] = {k: r[k] for k in KEYS}
                    log = pc.columns((dst / r["diag"]).read_bytes(), pc.DIAG)
                    ok = pc.previous_stage.validate(log, "strata")
                    require(
                        np.all(log["maxResidual"][ok] < 1e-7)
                        and np.all(log["shadowValid"][ok] == 1),
                        "Projection failed",
                    )
                    pose = np.fromfile(dst / r["pose"], "<f8").reshape(-1, 37)
                    ticks = np.flatnonzero(ok)
                    row[a]["start"] = None
                    if not len(ticks):
                        continue
                    tick = int(ticks[0])
                    eta = float(log["eta"][tick])
                    if len(pose) <= tick + 120:
                        continue
                    window = pose[tick : tick + 121]
                    row[a]["start"] = dict(
                        tick=tick,
                        side=int(log["leg"][tick]),
                        eta=eta,
                        height=1000.0
                        * float(
                            np.interp(eta / 2, np.arange(121), window[:, 3])
                            - window[0, 3]
                        ),
                        signature=pc.sha256(window.tobytes()).hexdigest(),
                        duty=float(log["shadowForce"][tick]),
                        lift=float(log["shadowLift"][tick]),
                    )
                return row

            return [
                j.result()
                for j in [pool.submit(collect, c, s) for c in cases for s in ev.SEEDS]
            ]

        rows = batch("first")
        stats = summarize(rows)
        print(stats, flush=True)
        require(rows == batch("second"), "Switched replay changed")
        write_json(
            OUT,
            dict(
                arms=ARMS,
                matrix_sha256=data["matrix_sha256"],
                source_sha256=sha(Path(__file__)),
                patch_sha256=sha(PATCH),
                patched_sources=hashes,
                rows=rows,
                stats=stats,
                repeated=True,
                promote=False,
            ),
        )


if __name__ == "__main__":
    run()
