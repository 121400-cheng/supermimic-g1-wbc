"""Paired, same-process-policy SIL in an isolated Harbor contact build."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
import argparse
import json

import numpy as np
from tools import (
    bridge_contact_data as bd,
    confluence_review as cr,
    eval_confluence as ec,
)
from tools import harbor_eval as he, pulse_contact_data as raw
from tools.eval_bridge import ev, ep, ac, sha, check, require, write_json
from tools.harbor_contact.overlay import AUDIT, MODES

ROOT = Path("/tmp/g1_harbor_contact")
OUT = Path("review/g1-harbor")
BIN = (
    ROOT
    / "build/bridge/guard/pulse/accord/pact/strata/tempo/landing/anchor/runner/g1_harbor_contact_sim"
)
DIAG = list(
    dict.fromkeys(
        raw.DIAG
        + bd.COLUMNS
        + AUDIT
        + "planPost planAdmit planAge adaptive elapsed stance waist chosen_eta".split()
    )
)
OBS = raw.FORCE + ["pelvis_tilt_deg"]
CONTRACT = (
    "Primary hblend vs hwatch on each cohort. Require actual interventions, no new fall/stop "
    "or lost pass/clean pass, no more >0.95 Nm jumps, no worse paired tracking error "
    "or increased first-transfer peak load. hshort and hlong are secondary."
)


def regression():
    targets, known = [], {}
    for tag in ("counter", "routes"):
        data = cr.read(tag)
        rows = cr.group(data["rows"])
        for key, ref in rows["cfbase"].items():
            if not any(
                (r[key]["fall"] and not ref["fall"])
                or (ref["clean_pass"] and not r[key]["clean_pass"])
                for r in rows.values()
            ):
                continue
            c = data["protocol"]["cases"][ref["case"]]
            k = c["case"], ref["actor"][-2:]
            targets.append((c, k[1]))
            known[k] = ref
    require(len(targets) == len(known) == 8, "Regression panel")
    return targets, known


def run(smoke=False, jobs=4):
    require(1 <= jobs <= 4, "Worker limit")
    targets, known = regression()
    if smoke:
        targets = targets[:2]
    else:
        targets.extend(he.designs())
    dest = ROOT / ("smoke" if smoke else "evidence")
    dest.mkdir(exist_ok=True)
    schedule = ev.pv.old.timings()
    with (
        TemporaryDirectory(dir="/dev/shm", prefix="harbor-contact-") as work,
        ThreadPoolExecutor(jobs) as pool,
    ):
        root = Path(work)
        _, files, scenes = ec.prepare(root, targets)
        build = root / "contact"
        build.mkdir()
        (build / "g1_span_sim").symlink_to(BIN)
        paths = [
            Path(__file__).relative_to(Path.cwd()),
            Path("tools/confluence_contact_kernel.cpp"),
            Path("tools/bridge_contact_data.py"),
            Path("tools/pulse_contact_data.py"),
            Path("review/g1-confluence/contact-model.json"),
            Path("review/g1-bridge/contact-model.json"),
            *sorted(Path("tools/harbor_contact").glob("*.*")),
        ]
        protocol = dict(
            native=sha(BIN),
            pack=sha(BIN.with_name("harbor_pack.inc")),
            sources={str(k): sha(k) for k in paths if k.is_file()},
            scenes=scenes,
            cases={c["case"]: c for c, s in targets},
            pairs=[[c["case"], s] for c, s in targets],
            arms=list(MODES),
            contract=CONTRACT,
        )
        receipt = dest / "protocol.json"
        if receipt.exists() and not smoke:
            require(ev.read(receipt) == protocol, "Changed protocol")
        else:
            write_json(receipt, protocol)
        print("Locked", sha(receipt), len(targets), flush=True)

        def trial(job):
            i, c, seed, mode = job
            actor = mode + "_" + seed
            record = dest / f"{i:03}_{mode}.npz"
            if not smoke and record.exists():
                with np.load(record, allow_pickle=False) as data:
                    return json.loads(str(data["row"]))
            with TemporaryDirectory(dir=root) as tmp:
                d = Path(tmp)
                (d / actor).mkdir()
                for f in files + [root / (c["course"] + ".mjb")]:
                    (d / f.name).symlink_to(f)
                v = ev.sim.execute(build, d, actor, c, schedule, scenes)
                row = ep.metrics(d, v, "pulse")
                key = c["case"], seed
                if key in known and mode == "hwatch":
                    require(
                        all(row[k] == known[key][k] for k in ep.PHYSICAL),
                        "Shadow drift",
                    )
                obs = ac.columns((d / v["csv"]).read_bytes(), OBS)
                diag = ac.columns((d / v["diag"]).read_bytes(), DIAG)
                np.savez_compressed(record, row=json.dumps(row), **obs, **diag)
                if smoke or diag["hReject"].any():
                    print(
                        key,
                        mode,
                        row["plans"],
                        "rejected",
                        diag["hReject"].sum(),
                        "scored",
                        (diag["hLocal"] >= 0).sum(),
                        "latched",
                        diag["hLatch"].sum(),
                        "acted",
                        diag["hApplied"].sum(),
                        "peak",
                        diag["hBlend"].max(),
                        "stance",
                        diag["stance"].max(),
                        flush=True,
                    )
                require(not diag["hReject"].any(), "Rejected window")
                return row

        tasks = [(i, c, s, a) for i, (c, s) in enumerate(targets) for a in MODES]
        for n, row in enumerate(pool.map(trial, tasks), 1):
            if n % 20 == 0:
                print("Done", n, flush=True)
        check(BIN, protocol["native"])
        cr.verify_sources(protocol["sources"])
        print("Complete", len(tasks))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--smoke", action="store_true")
    cli.add_argument("--jobs", type=int, default=4)
    run(**vars(cli.parse_args()))
