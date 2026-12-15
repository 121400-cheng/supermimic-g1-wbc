"""Frozen local diagnostic. Imports neither physics backend."""

from pathlib import Path

from tools.bridge_review import ROOT, digest, require
from tools.harbor_handoff.protocol import raw, save_once
from tools.harbor_response import records

HERE = Path(__file__).resolve().parent
OUT = ROOT / "review/g1-harbor-edge"
BASE = records.LOOP
AT = 19
DT = 0.002
TARGET = 34
DECK = 2
FEET = (TARGET, 35)
JOINT = "right_ankle_pitch_joint"
PAIRS = ("267-half", "262-half")
STARTS = ("open", "closed", "native")
INPUTS = ("open", "closed")
VARIANTS = {
    "original": 0,
    "sham": 0,
    "omit34": 0,
    "down2": -2,
    "down1": -1,
    "up1": 1,
    "up2": 2,
}
LIMIT = 0.01
BAND_M = 1e-6


def sources():
    return [
        BASE / "restart.json",
        records.HERE / "worker.py",
        records.HERE / "isolate.py",
        records.HERE / "records.py",
        records.old.plan.OUT / "protocol.json",
        *(records.old.plan.OUT / (p[:3] + ".json") for p in PAIRS),
        *(
            folder / (p + ext)
            for folder in (BASE, records.DRIVE)
            for p in PAIRS
            for ext in (".npz", ".json")
        ),
    ]


def design():
    return dict(
        baseline="9d8340ae30960ef5122a023a2c168ac34e6cba7f",
        parents={p.relative_to(ROOT).as_posix(): digest(p) for p in sources()},
        dt_s=DT,
        step=AT + 1,
        pre_ms=4442,
        post_ms=4444,
        joint=JOINT,
        starts=list(STARTS),
        inputs=list(INPUTS),
        variants_root_z_ulps=VARIANTS,
        contacts=[[f, DECK] for f in FEET],
        selection="Known discrepancy in 267-half. Other two starts and the 262 mm windows are historical controls, not new routes.",
        counterfactual="First reproduce six original restarts. In private model copies change only collision bits. Sham preserves every eligible pair. Omission changes only 34/2. Other candidate positions, normals and distances must match. No change to inertia, q, v, warm starts or external inputs.",
        criterion="For both load records require a loaded extra 34/2 on Warp only, original ankle discrepancy >0.69 rad/s, identical sham, and matched step <0.01 rad/s after omission. Open must be unchanged. Native-start omission must affect both backends. Never deploy omission.",
        windows=dict(
            pairs=list(PAIRS),
            sides=["normal", "child"],
            steps=40,
            contract="Reproduce each mixed Warp continuation exactly. At each step compare independent native restart with that same Warp pre-state, warm start and rounded input. No feedback from the restart.",
        ),
        shadow_band_m=BAND_M,
        shadow="Flag if either right capsule is within 1 micrometre of zero analytical gap against deck 2 at the native pre-pose. Fixed before scan. Count misses and extra flags against any joint step disagreement above the diagnostic limit. Offline only.",
        max_joint_step_rad_s=LIMIT,
        eligibility="All four archived closed-loop windows and all matched steps must stay within the limit, with matching active right contacts. Fail closed on missing or altered data. A pass would only cover this local diagnostic.",
    )


def frozen():
    plan = raw(OUT / "protocol.json")
    require(plan == design(), "Evidence or protocol changed")
    restart = raw(BASE / "restart.json")
    require(
        restart["source"] == digest(records.HERE / "isolate.py")
        and restart["parent"] == digest(BASE / "267-half.json")
        and restart["pre_ms"] == plan["pre_ms"]
        and restart["local_step"] == AT + 1
        and restart["joint"] == JOINT,
        "Wrong restart",
    )
    for key in PAIRS:
        meta = raw(BASE / (key + ".json"))
        require(
            meta["reference"] == digest(records.DRIVE / (key + ".npz"))
            and meta["sha256"] == digest(BASE / (key + ".npz"))
            and meta["worker"] == digest(records.HERE / "worker.py"),
            "Wrong tapes",
        )
    return plan


if __name__ == "__main__":
    save_once(OUT / "protocol.json", design())
    frozen()
    print(digest(OUT / "protocol.json"))
