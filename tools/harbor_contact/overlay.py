"""Harbor SIL. Generate a separate Bridge runner and frozen inference constants."""

from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent))
from tools.pact_rt.overlay import change  # noqa: E402

MODES = ("hwatch", "hblend", "hshort", "hlong")
AUDIT = "hLocal hLong hShort hBlend hLatch hScale hCost hReject hApplied".split()


def predictor():
    from tools import confluence_contact_native as cn

    lib = cn.pc.Library(*cn.pc.take(cn.bc.data.read("pact", True)[:3], cn.cm.N))
    k = cn.Kernel(None, lib, cn.bc.load()["weights"]["bus"], cn.cm.load())
    if k.bank.shape != (619, 118) or k.h != 0.2 or k.cut[4] != 0.50:
        raise ValueError("Different contact calibration")
    return k


def constants(k):
    # Use exact literals. No runtime file system access or model deserialization.
    lines = [f"constexpr double width={k.h};", f"constexpr double cut={k.cut[4]};"]
    for key in ("scales", "bank", "pack"):
        flat = getattr(k, key).ravel()
        tp = "float" if key == "pack" else "double"
        lines.append(f"constexpr {tp} {key}[]={{")
        for i in range(0, len(flat), 16):
            lines.append(",".join(str(float(x)) for x in flat[i : i + 16]) + ",")
        lines.append("};")
    return ("\n".join(lines) + "\n").encode()


def generate(out):
    def patch(file, *edits):
        f = out / file
        s = f.read_text()
        for mark, expr in edits:
            s = change(s, mark, expr)
        f.write_bytes(s.encode())

    (out / "harbor_pack.inc").write_bytes(constants(predictor()))
    mark = 'opt.response.starts_with("brtrim@")'
    patch(
        "main.cpp",
        (
            mark,
            " || ".join([f'opt.response.starts_with("{v}@")' for v in MODES] + [mark]),
        ),
    )
    active = " || ".join(f's=="{v}"' for v in MODES)
    patch(
        "guarded.hpp",
        ('s=="pulse" || s=="stall"', active + ' || s=="pulse" || s=="stall"'),
        ('s=="pulse" || s=="tail"', active + ' || s=="pulse" || s=="tail"'),
    )
    patch(
        "control_reach.hpp",
        (
            '#include "./guarded.hpp"',
            '#include "./guarded.hpp"\n#include "../harbor_contact/feedback.hpp"',
        ),
        (
            "arc::HorizonResult early{};",
            "arc::HorizonResult early{};harbor::Audit h{};",
        ),
        ("Support stance_;", "Support stance_; harbor::Window window_;"),
        (
            "feedbackTx_.reset();base_.reset();",
            "feedbackTx_.reset();window_.reset();base_.reset();",
        ),
        (
            "if(flags_.coordinate && allowed)",
            """if(mode_=="hwatch" || mode_=="hblend" || mode_=="hlong" || mode_=="hshort"){
            window_.step(mode_,tick,allowed && !out.estop_active && out.policy_seq,e);
        }
        if(flags_.coordinate && allowed)""",
        ),
        (
            "const double gain=f[0].p+.72*f[1].p;",
            """const double original=f[0].p+.72*f[1].p;
        const double gain=original*e.h.hScale;""",
        ),
        (
            "e.support=1000.*gain*extend_",
            """e.h.hApplied=e.h.hScale<1. && (e.stance>0. || e.waist>0.);
        e.support=1000.*gain*extend_""",
        ),
    )
    patch(
        "control.hpp",
        (",activeAlternate,raw_h", ",activeAlternate," + ",".join(AUDIT) + ",raw_h"),
        (
            " << e.activeAlternate;",
            " << e.activeAlternate"
            + "".join(" << ',' << e.h." + v for v in AUDIT)
            + ";",
        ),
    )


if __name__ == "__main__":
    generate(Path(sys.argv[1]))
