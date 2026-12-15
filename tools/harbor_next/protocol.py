"""Freeze an offline same-state test plan before viewing outcomes."""

from pathlib import Path

from tools.bridge_review import ROOT, digest, require, verify_sources
from tools.harbor_handoff.protocol import raw, save_once
from tools.harbor_wall import plan

HERE = Path(__file__).resolve().parent
BASE = ROOT / "review/g1-harbor-next"
OUT = BASE / "01-intervention"
DYNAMICS = BASE / "02-dynamics"
GROUPS = ("267", "262", "271")
ARMS = ("noop", "half", "fast")
EDGE = 900


def configuration():
    old = plan.locked()
    refs = [
        plan.OUT / name
        for name in ("protocol.json", "build.json", "267.json", "262.json", "271.json")
    ]
    hashes = {p.relative_to(ROOT).as_posix(): digest(p) for p in refs}
    cases = {}
    for key in GROUPS:
        g = old["groups"][key]
        prior = raw(plan.OUT / (key + ".json"))["rows"]["hexpire"]
        require(
            not g["case"]["timed"]
            and not g["case"]["dynamic"]
            and not {"--async", "--durations", "--fallback"}.intersection(
                g["case"]["flags"]
            )
            and prior["admissions"][0] < EDGE < g["entry"] < prior["release"] < 980,
            "Wrong case",
        )
        cases[key] = dict(
            name=g["case"]["case"],
            seed=g["case"]["seed"],
            entry=g["entry"],
            release=prior["release"],
            role="historical regression" if key == "271" else "diagnostic",
        )
    return dict(
        sources=hashes,
        cases=cases,
        split=EDGE,
        actor="hexpire_s2",
        tick_us=2000,
        max_ticks=3500,
        budget_us=10000,
        scope="Single-task process-local Linux MuJoCo, serialized continuations, no asynchronous or hardware claim.",
        exposures={
            "noop": "No change, require exact normal replays before intervention.",
            "half": "First window only, scale deviation from unity multiplied by 0.5. Same causal release rule.",
            "fast": "First window only, advance two return steps after the first withdrawal instead of one. Preserve attack and peak.",
        },
        controls="First window ends before tick 1000. No future trajectory forced. Keep other plans and receiver intact. Compare against original expire and archived watch.",
        primary="No added fall, stop, lost pass or clean pass per case. Seek 267 clean without losing 262 completion. No increased >0.95001 Nm count, 160 ms tracking RMSE or first 200 ms peak per arm on each subset. No action is insufficient.",
        diagnostics="2 ms wall-positive samples and torque jumps on shared and full durations. Use measured contact flags; edge geometry is diagnostic only. Report new falls and truncation.",
        dynamics="Post-step COM, pelvis, velocities and centroidal angular momentum from pose differences. Compare fixed times and shared stable-support events strictly before the earlier impact, detect substep sensitivity only near the far edge.",
        boundary="All three geometries already seen. Neither statistical independence nor deployment certification. Do not promote a candidate on these data.",
    )


def locked():
    p = OUT / "protocol.json"
    spec = raw(p)
    require(spec == configuration(), "Protocol or baseline drift")
    verify_sources(spec["sources"])
    return spec


if __name__ == "__main__":
    save_once(OUT / "protocol.json", configuration())
    print(digest(OUT / "protocol.json"))
