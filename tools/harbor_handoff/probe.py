"""Fixed, separate follow-up after six new-geometry pairs yielded zero actions."""

import argparse
from pathlib import Path
from tools.harbor_handoff import review as rr, protocol as pr
from tools.bridge_review import digest, require, verify_sources, group, key

OUT = pr.OUT
CONFIG = OUT / "probe-protocol.json"
PROBES = {"jitter": (7, 262, 109, 80, 983211), "early": (26, 244, 100, 82, 983212)}


def design():
    base = pr.locked()
    main = pr.raw(OUT / "summary.json")
    require(
        main["cohorts"]["new"]["hpersist"]["acted_ticks"] == 0,
        "Different trigger coverage",
    )
    original = pr.parent.verify()["protocol"]
    cases = {}
    for mode, (i, width, offset, speed, seed) in PROBES.items():
        old = original["cases"][original["pairs"][i][0]]
        course = f"gap{width}_offset{offset}"
        for data in (base, original):
            require(
                all(
                    c["seed"] != seed and c["course"] != course
                    for c in data["cases"].values()
                ),
                "Overlap",
            )
        flags = list(old["flags"])
        flags[flags.index("--seed") + 1] = str(seed)
        require(old["group"] == mode, "Profile")
        cases[mode] = dict(
            old,
            course=course,
            case=f"{course}_v{speed}_{mode}_r{seed}",
            flags=flags,
            speed_cm_s=speed,
            width_mm=width,
            offset_mm=offset,
            seed=seed,
        )
    return dict(
        main=digest(OUT / "summary.json"),
        build=digest(OUT / "build.json"),
        script=digest(Path(__file__)),
        rules="Same prespecified screens. Trigger-enriched diagnostic only. Keep both policies, even if no grant. No further sampling.",
        arms=list(pr.ARMS),
        policies=["s1", "s2"],
        cases=cases,
    )


def simulate(mode):
    from tempfile import TemporaryDirectory
    import fcntl
    from tools.harbor_handoff import run as native

    spec = pr.raw(CONFIG)
    require(spec == design(), "Probe lock")
    build = pr.raw(OUT / "build.json")
    verify_sources(build["sources"])
    require(build["native"] == digest(native.BIN), "Different executable")
    path = OUT / ("probe-" + mode + ".json")
    require(not path.exists(), "Completed probe")
    with (native.WORK / "handoff.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        state = native.check_resources()
        schedule = native.ev.pv.old.timings()
        c = spec["cases"][mode]
        rows = []
        with TemporaryDirectory(dir="/dev/shm", prefix="harbor-probe-") as tmp:
            root = Path(tmp)
            loader = root / "handoff"
            loader.mkdir()
            (loader / "g1_span_sim").symlink_to(native.BIN)
            _, files, scenes = native.hc.ec.prepare(
                root, [(c, s) for s in spec["policies"]]
            )
            for seed in spec["policies"]:
                item = dict(key=c["case"] + "/" + seed, arms=spec["arms"])
                rows.extend(
                    native.simulate_pair(loader, root, files, scenes, schedule, item, c)
                )
        require(build["native"] == digest(native.BIN) and spec == design(), "Drift")
        pr.save_once(
            path, dict(lock=digest(CONFIG), resources=state, rows=rows, scenes=scenes)
        )


def load():
    spec = pr.raw(CONFIG)
    require(spec == design(), "Changed probe")
    pairs = {}
    receipts = {}
    for mode, c in spec["cases"].items():
        path = OUT / ("probe-" + mode + ".json")
        doc = pr.raw(path)
        receipts[mode] = digest(path)
        state = doc["resources"]
        require(
            doc["lock"] == digest(CONFIG)
            and set(doc["scenes"]) == {c["course"]}
            and not state["other_simulators"]
            and state["idle_fraction"] > 0.50
            and state["shm_bytes"] > 2 * 1024**3
            and state["available_kib"] > 3 * 1024**2,
            "Preflight",
        )
        table = group(doc["rows"])
        require(
            list(table) == spec["arms"]
            and set(table["hwatch"]) == {c["case"] + "/" + s for s in spec["policies"]},
            "Probe pairing",
        )
        for ref in table["hwatch"].values():
            k = key(ref)
            records = {a: v[k] for a, v in table.items()}
            pairs[k] = dict(
                cohort="probe",
                records=records,
                audit={a: rr.verify_row(r, a, ref) for a, r in records.items()},
            )
    return pairs, receipts


def report():
    pairs, receipts = load()
    return dict(
        receipts=receipts,
        summary=rr.score(pairs),
        vs_old=rr.contrasts(pairs),
        timing=rr.timing_report(
            [r for p in pairs.values() for r in p["records"].values()]
        ),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("step", choices=["freeze", "jitter", "early", "summary"])
    step = cli.parse_args().step
    if step == "freeze":
        pr.save_once(CONFIG, design())
        print("Probe lock", digest(CONFIG))
    elif step == "summary":
        pr.save_once(OUT / "probe-summary.json", report())
    else:
        simulate(step)
