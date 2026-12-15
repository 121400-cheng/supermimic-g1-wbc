"""Freeze three existing Harbor runs before any branch ablation."""

from pathlib import Path

from tools.bridge_review import PHYSICAL, digest, require
from tools.harbor_expiry import review as parent
from tools.harbor_handoff.protocol import raw

HERE = Path(__file__).resolve().parent
OUT = parent.OUT.parent / "wall"
ARMS = ("hexpire", "hwatch", "hlegoff", "hwaistoff")
CASES = {
    "267": "gap267_offset110_v80_jitter/s2",
    "262": "gap262_offset109_v80_jitter_r983211/s2",
    "271": "gap271_offset108_v80_jitter/s2",
}
SCORES = (
    "ticks passed clean_pass fall stop wall pit end_x_m window_rmse above950".split()
)


def design():
    history, _, _ = parent.load()
    protocol = raw(parent.OUT / "protocol.json")
    groups = {}
    for batch, key in CASES.items():
        case = protocol["cases"][key.split("/")[0]]
        ref = history[key]["records"]
        old = ref["hexpire"]
        entry = old["prefix"]["tick"]
        release = old["until_release"]["tick"]
        windows = old["windows"]
        require(
            old["wall"]
            and windows[0]["grant"]
            and not any(w["grant"] for w in windows[1:])
            and ref["hwatch"]["wall"] == (batch != "267"),
            "Contrast changed",
        )
        saved = "old5" if batch == "262" else "old1"
        scene = raw(parent.OUT / (saved + ".json"))["scenes"][case["course"]]
        groups[batch] = dict(
            key=key,
            case=case,
            scene=scene,
            entry=entry,
            release=release,
            prefix=old["prefix"]["watch"],
            envelope=[
                [w["t"] + j, v]
                for w in windows
                for j, v in enumerate(w["scale"])
                if v < 1
            ],
            references={
                a: {k: ref[a][k] for k in [*SCORES, *PHYSICAL]} for a in ARMS[:2]
            },
        )
    return dict(
        plan_sha=digest(Path(__file__)),
        parent=digest(parent.OUT / "summary.json"),
        pack=protocol["pack"],
        arms=list(ARMS),
        groups=groups,
        design="Historical paired SIL. 267 primary. 262 and 271 already had walls without taper; negative controls for a new wall, not independent generalization.",
        ablation="Keep original support. Restore the untapered gain on either stance or waist only during expiry. Check equal first vote, release and full taper train. No force or future labels fed back.",
        measurement="First positive-force wall in original post-step CSV at 2*(tick+1) ms. Match all arms to same hexpire foot, deck face and time, including previous frame. Seven-capsule lowest sole vs deck and plane intersection separately. Log stage and loaded feet, first relevant received packet.",
        decision="Require exactly one ablation to restore 267 clean pass with higher preceding matched sole and a reproduced wall in the other. No earlier wall, new failure or lower preceding sole in either informative post-reception control. Require at least one informative neighbor, equal taper clocks, no aggregate increase in jumps, RMSE or first transfer peak vs hexpire. Otherwise no candidate. Missing comparisons are inconclusive.",
        scope="Fixed-clock walking only. No hardware or seat. 10000 us solver budget, 2000 us control tick, 6 ms logical adoption. Prior 9.393 ms is solver-only, not an asynchronous deadline guarantee.",
    )


def locked():
    # This is the original freeze, including the digest of its design script.
    # The build receipt binds the current collector and verifier separately.
    path = OUT / "protocol.json"
    require(
        digest(path)
        == "4212b7664f77c2286b74aaf7b3aa460834bdb0dae4d88d5cdb81265b38b603cc",
        "Protocol changed",
    )
    spec = raw(path)
    current = design()
    require(spec == dict(current, plan_sha=spec["plan_sha"]), "Design changed")
    return spec


if __name__ == "__main__":
    print(list(locked()["groups"]))
