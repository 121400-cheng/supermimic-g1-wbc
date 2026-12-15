"""Receiver-only intervention after the primary screen. Reuse frozen terrain and policies."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import numpy as np
from tools import eval_strata as ev, strata_contact as contact
from tools.arc_toe import prefix
from tools.landing_rt.overlay import replace
from tools.step_data import check, sha
from tools.train_step import write_json
from tools.servo_stress import require

OUT = ev.REVIEW / "slew.json"
KEYS = ("passed", "fall", "stop", "clean_pass", "ticks", *ev.HASHES.values())
SOURCE = Path("tools/strata_rt/receiver.hpp")


def projected():
    # Retain the unilateral amplitude envelope and zero crossover. Only
    # tighten the intended slew. The sender can still revoke immediately.
    return replace(
        SOURCE.read_text(),
        "previous-tuning[9],previous+tuning[9]",
        "previous-.60,previous+.60",
    )


def build(folder):
    subprocess.run(
        ["bash", "tools/strata_rt/build.sh", folder],
        check=True,
        stdout=subprocess.DEVNULL,
    )
    runner = folder / "tempo/landing/anchor/runner"
    header = runner / "receiver.hpp"
    require(not header.exists(), "Receiver shadow")
    header.write_bytes(projected().encode())
    control = runner / "control.hpp"
    control.write_bytes(
        replace(
            control.read_text(), '#include "receiver.hpp"', '#include "./receiver.hpp"'
        ).encode()
    )
    subprocess.run(
        ["cmake", "--build", folder, "--target", "g1_reach_sim", "-j", "2"],
        check=True,
        stdout=subprocess.DEVNULL,
    )
    (folder / "g1_span_sim").symlink_to(runner / "g1_strata_sim")
    return sha(header)


def channels(d, label):
    seq = d["packet"].astype(int)
    at = np.maximum(0, seq - 1)
    out = np.zeros((len(at), 6))
    for index in (0, 1):
        keep = (d["receiving"] > 0) & (d["leg"][at] == index)
        out[keep, index * 3 : index * 3 + 3] = np.stack(
            [d[label + "_" + a][keep] for a in "hka"], axis=1
        )
    return out


def count(raw, sent):
    """Lower bound conditioned on the previous output and current signed authority."""
    prior = np.vstack((np.zeros((1, 6)), sent[:-1]))
    permitted = np.clip(prior, np.minimum(raw, 0.0), np.maximum(raw, 0.0))
    gap = np.abs(permitted - prior).max(axis=1)
    step = np.abs(sent - prior).max(axis=1)
    require(np.all(step + 1e-6 >= gap), "Outside sender envelope")
    return dict(
        above600=int((step > 0.60001).sum()),
        above950=int((step > 0.95001).sum()),
        forced600=int((gap > 0.60001).sum()),
        peak=float(step.max()),
    )


def stats(rows):
    require(
        len(rows) == len({(r["case"], r["seed"]) for r in rows}) == 80, "Slew coverage"
    )
    out = {}
    for g in ("gaps", *ev.GROUPS, "regression", "nongap"):
        records = [
            r
            for r in rows
            if (r["group"] in ev.GROUPS if g == "gaps" else r["group"] == g)
        ]
        require(records, "Missing block")
        out[g] = {}
        for name in ("strata", "slew"):
            out[g][name] = dict(
                n=len(records),
                **{
                    k: sum(r[name][k] for r in records)
                    for k in (
                        "passed",
                        "fall",
                        "clean_pass",
                        "stop",
                        "above600",
                        "above950",
                        "forced600",
                        "before_high",
                    )
                },
                peak=max(r[name]["peak"] for r in records),
            )
    return out


def run():
    spec = ev.read(ev.ROOT / "matrix.json")
    data = ev.read(ev.ROOT / "summary.json")
    check(ev.ROOT / "matrix.json", data["matrix_sha256"])
    plan = spec["protocol"]
    for f, h in plan["sources"].items():
        check(Path(f), h)
    jobs = [r for r in data["episodes"] if r["actor"].startswith("strata_")]
    timing = ev.pv.old.timings()
    with (
        TemporaryDirectory(prefix="strata-slew-") as tmp,
        ThreadPoolExecutor(9) as pool,
    ):
        root = Path(tmp)
        binary = pool.submit(build, root / "bin")
        files = {
            name + ".mjb": (ev.ROOT / (name + ".mjb"), v["sha256"])
            for name, v in spec["scenes"].items()
        }
        for k, h in plan["models"].items():
            files[k + ".onnx"] = (
                Path("runs/g1_" + k.split("_")[0]) / "models" / k / "perceptive.onnx",
                h,
            )
        files["meta.txt"] = (
            ev.pv.old.OLD / "relay_s1/meta.txt",
            ev.pv.old.relay.prior.CONTROL_SHA,
        )
        for name, (f, h) in files.items():
            check(f, h)
        header = binary.result()
        check(
            root / "bin/tempo/landing/anchor/runner/base/libg1_controller.so",
            plan["native"]["libg1_controller.so"],
        )
        cases = {c["case"]: c for c in plan["cases"]}

        def collect(dst, base):
            c = cases[base["case"]]
            actor = base["actor"]
            r = ev.sim.execute(root / "bin", dst, actor, c, timing, spec["scenes"])
            p = contact.columns((dst / r["csv"]).read_bytes(), contact.OBS)
            d = contact.columns((dst / r["diag"]).read_bytes(), contact.DIAG)
            p0, d0, pose0 = contact.load(base)
            check(dst / r["pose"], r["pose_sha256"])
            pose = np.fromfile(dst / r["pose"], "<f8").reshape(-1, 37)
            record = dict(case=c["case"], seed=actor[-2:], group=c["group"])
            streams = []
            for name, item, measurement, signals in [
                ("strata", base, p0, d0),
                ("slew", r, p, d),
            ]:
                contact.validate(signals, "strata")
                rx = contact.receiver_metrics(measurement, signals, "strata")
                raw = channels(signals, "in")
                value = channels(signals, "out")
                streams.append(value)
                metrics = count(raw, value)
                require(
                    metrics["above600"] == rx["after_high"]
                    and metrics["peak"] == rx["after_max"],
                    "Changed channel accounting",
                )
                record[name] = dict(
                    **{k: item[k] for k in KEYS},
                    **metrics,
                    before_high=rx["before_high"],
                )
            n = min(map(len, streams))
            changed = np.flatnonzero(np.any(streams[0][:n] != streams[1][:n], axis=1))
            t = int(changed[0]) if len(changed) else None
            prefix(pose0, pose, t)
            if t is not None:
                require(
                    channels(d0, "in")[: t + 1].tobytes()
                    == channels(d, "in")[: t + 1].tobytes(),
                    "Sender diverged first",
                )
            record["first_change_ms"] = None if t is None else 2 * t
            return record

        def batch(index):
            dst = root / index
            dst.mkdir()
            for name, (f, _) in files.items():
                (dst / name).symlink_to(f.resolve())
            for s in ev.SEEDS:
                (dst / ("strata_" + s)).mkdir()
            return [
                job.result() for job in [pool.submit(collect, dst, r) for r in jobs]
            ]

        rows = batch("first")
        result = stats(rows)
        print(result["gaps"], flush=True)
        require(rows == batch("second"), "Slew replay changed")
        write_json(
            OUT,
            dict(
                rows=rows,
                stats=result,
                matrix_sha256=data["matrix_sha256"],
                source_sha256=sha(Path(__file__)),
                header_sha256=header,
                repeated=True,
                promote=False,
            ),
        )


if __name__ == "__main__":
    run()
