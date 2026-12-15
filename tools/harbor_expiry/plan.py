"""Separate, predeclared contrast for the lifetime of an existing authorization."""

from pathlib import Path
from tools.harbor_handoff import review as rr, probe, protocol as pr
from tools.bridge_review import digest, require

OUT = pr.OUT / "expiry"
HERE = Path(__file__).resolve().parent
CASES = ((7, 258, 111, 80, 983301), (26, 264, 110, 80, 983302))


def originals():
    main, _ = rr.load()
    extra, _ = probe.load()
    return {**main, **extra}


def design():
    require(
        pr.raw(pr.OUT / "summary.json") == rr.report()
        and pr.raw(pr.OUT / "probe-summary.json") == probe.report(),
        "Parent changed",
    )
    old = originals()
    archive = pr.locked()["cases"].copy()
    archive.update({v["case"]: v for v in probe.design()["cases"].values()})
    active = [
        k
        for k, d in old.items()
        if any(w["grant"] for w in d["records"]["hpersist"]["windows"])
    ]
    require(len(active) == 10, "Unexpected eligible population")
    selected = {}
    pairs = []
    for i, key in enumerate(active):
        name = key.split("/")[0]
        selected[name] = archive[name]
        pairs.append(
            dict(
                key=key,
                batch="old" + str(i // 2 + 1),
                cohort="retrospective",
                arms=["hpersist", "hexpire"],
            )
        )
    prev = pr.parent.verify()["protocol"]
    for i, (index, width, shift, speed, seed) in enumerate(CASES):
        c = prev["cases"][prev["pairs"][index][0]]
        course = f"gap{width}_offset{shift}"
        require(
            all(
                s["seed"] != seed and s["course"] != course
                for s in [*prev["cases"].values(), *archive.values()]
            ),
            "Overlap",
        )
        flags = list(c["flags"])
        flags[flags.index("--seed") + 1] = str(seed)
        name = f"{course}_v{speed}_{c['group']}_r{seed}"
        selected[name] = dict(
            c,
            case=name,
            course=course,
            width_mm=width,
            offset_mm=shift,
            speed_cm_s=speed,
            seed=seed,
            flags=flags,
            split="holdout",
        )
        for seed_name in ["s1", "s2"]:
            pairs.append(
                dict(
                    key=name + "/" + seed_name,
                    batch="test" + str(i + 1),
                    cohort="prospective",
                    arms=["hwatch", "hpersist", "hexpire"],
                )
            )
    return dict(
        parent=digest(pr.OUT / "summary.json"),
        probe=digest(pr.OUT / "probe-summary.json"),
        pack=prev["pack"],
        cases=selected,
        pairs=pairs,
        deadline_us=10000,
        scope="Same walking SIL, no support fixture or hardware. No change to policy, receiver, prediction, entry or deadlines.",
        intervention="Only after 13-vote authorization. First p<0.50 or end of 96 outputs ends permission permanently for the plan. Reverse the existing cubic by one phase step per tick until zero, no relatch.",
        contract="Compare expiry vs persistent latch and watch separately in each panel. Keep original no-regression gates including peak, RMSE and jumps. No action is inconclusive. Keep all failures. Historical outcomes known, two new geometries with both policies fixed before this build.",
    )


def locked():
    spec = pr.raw(OUT / "protocol.json")
    require(spec == design(), "Follow-up drift")
    return spec


if __name__ == "__main__":
    spec = design()
    pr.save_once(OUT / "protocol.json", spec)
    print(
        len(spec["pairs"]),
        sum(len(s["arms"]) for s in spec["pairs"]),
        digest(OUT / "protocol.json"),
    )
