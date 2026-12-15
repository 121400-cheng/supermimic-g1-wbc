"""One prospective change to Harbor's support handoff. No simulator imports."""

from pathlib import Path
import json
from tools import harbor_contact_review as parent
from tools.bridge_review import ROOT, require, digest

HERE = Path(__file__).resolve().parent
OUT = ROOT / "review/g1-harbor-handoff"
ARMS = ("hwatch", "hblend", "hpersist")
DELAY = "hwait"
HISTORY = (3, 4, 7, 8, 48, 0, 10, 26)
# First three retain geometry and change the perturbation. The last three
# change both. A source index identifies only the original test conditions.
HELD = (
    (3, 245, 113, 82),
    (4, 250, 99, 82),
    (7, 267, 110, 80),
    (8, 223, 105, 81),
    (26, 240, -98, 82),
    (38, 263, 111, 80),
)
VOTES = 13


def raw(path):
    return json.loads(path.read_bytes())


def save_once(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    content = (
        json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
    ).encode()
    if path.exists():
        require(content == path.read_bytes(), "Immutable receipt differs: " + path.name)
    else:
        with path.open("xb") as f:
            f.write(content)


def compose():
    old = parent.verify()
    p = old["protocol"]
    original = p["cases"]
    groups = parent.group(old["rows"])
    base = groups["hwatch"]
    flags = groups["hblend"]
    bad = {
        k
        for k, v in base.items()
        if (not v["fall"] and flags[k]["fall"])
        or (v["passed"] and not flags[k]["passed"])
        or (v["clean_pass"] and not flags[k]["clean_pass"])
    }
    cases = {}
    pairs = []

    def add(case, policy, cohort, batch):
        key = case["case"] + "/" + policy
        cases[case["case"]] = case
        pairs.append(
            dict(
                key=key,
                cohort=cohort,
                batch=batch,
                arms=list(ARMS) + ([DELAY] if key in bad else []),
            )
        )

    for j, i in enumerate(HISTORY):
        k, policy = p["pairs"][i]
        add(
            original[k],
            policy,
            "failure" if j < 5 else "boundary",
            ("failure1" if j < 3 else "failure2" if j < 5 else "boundary"),
        )
    require({r["key"] for r in pairs[:5]} == bad, "Missed original failure")
    for j, (i, w, shift, speed) in enumerate(HELD):
        seed = 983201 + j
        src = original[p["pairs"][i][0]]
        course = f"gap{w}_offset{shift}"
        require((src["course"] == course) == (j < 3), "Geometry stratum")
        require(
            not any(
                c["seed"] == seed or (j >= 3 and c["course"] == course)
                for c in original.values()
            ),
            "Holdout overlap",
        )
        args = list(src["flags"])
        args[args.index("--seed") + 1] = str(seed)
        name = f"{course}_v{speed}_{src['group']}_r{seed}"
        case = dict(
            src,
            case=name,
            course=course,
            width_mm=w,
            offset_mm=shift,
            speed_cm_s=speed,
            seed=seed,
            flags=args,
            split="holdout",
        )
        for policy in ("s1", "s2"):
            add(case, policy, "reseed" if j < 3 else "new", "hold" + str(j + 1))
    require(len(pairs) == len({r["key"] for r in pairs}) == 20, "Coverage")
    return dict(
        parent_sha256=digest(parent.FILE),
        parent_native=p["native"],
        pack=p["pack"],
        forecast="Frozen 25/75 blend, +10 ms. Three consecutive votes >=0.5 remain the warning.",
        treatment="First run of 13 consecutive votes (24 ms span), then unchanged 12 tick smoothstep to 0.80. Never begin after the 96th vote.",
        comparator="Only five historical failures also wait 10 ticks after the original warning, ignoring intervening votes.",
        primary="hpersist vs hwatch in each cohort. Also compare hblend and distinguish delay from qualification.",
        requirements="No new fall/stop/lost pass/lost clean pass. Non-increasing jumps >0.95 Nm, paired 160 ms mean tracking RMSE and paired first 200 ms single-foot peak. Count no interventions as inconclusive.",
        timing="2 ms control. 6 ms logical read. Report every solve above 10000 us and prediction above 2000 us separately. No hard real-time claim even if zero misses.",
        scope="Walking SIL only. No seat or fixture. Prior seated recovery requires preregistered external support. No inference about unsupported safety, hardware or power loss.",
        deadline_us=10000,
        controller_us=2000,
        admit_ms=6,
        consecutive=VOTES,
        policy_unchanged=True,
        cases=cases,
        pairs=pairs,
    )


def locked():
    d = raw(OUT / "protocol.json")
    require(d == compose(), "Protocol drift")
    return d


if __name__ == "__main__":
    plan = compose()
    save_once(OUT / "protocol.json", plan)
    print(
        len(plan["pairs"]),
        sum(len(p["arms"]) for p in plan["pairs"]),
        digest(OUT / "protocol.json"),
    )
