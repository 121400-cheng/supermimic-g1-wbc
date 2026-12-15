"""Second build, preserving the first 560 guarded-by-epoch trials for attribution."""

from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent))
from tools.pact_rt.overlay import change  # noqa: E402


def generate(out):
    def patch(name, old, new):
        f = out / name
        f.write_bytes(change(f.read_text(), old, new).encode())

    patch(
        "control_reach.hpp",
        '#include "../pulse_rt/dispatch.hpp"',
        '#include "./guarded.hpp"',
    )
    patch(
        "anchor_plan.hpp",
        '#include "./installed.hpp"',
        '#include "./installed.hpp"\n#include "../pulse_guard/check.hpp"',
    )
    patch(
        "anchor_plan.hpp",
        "    bool adopt(const Planner& other)",
        """    int mismatch(const Planner& other,const Packet& now,const Packet& snapshot,double travel) const noexcept {
        return pulse::mismatch(terrain_,other.terrain_,now,snapshot,travel);
    }
    bool adopt(const Planner& other)""",
    )
    d = (HERE.parent / "pulse_rt/dispatch.hpp").read_text()
    d = change(
        d,
        "double solveUs{},planLead{};",
        "double solveUs{},planLead{},wallMs{};int mismatch{};",
    )
    d = change(d, "float eta_{};", "float eta_{};double travel_{};")
    d = change(
        d,
        "if(tick==sent_)expected_=planner.epoch();",
        """if(tick==sent_){expected_=planner.epoch();travel_=0.;}
        else travel_+=.002*std::clamp(double(x[42]),0.,1.2);""",
    )
    d = change(
        d,
        "if(cancelled_)log.planDrop=1;",
        "log.wallMs=wall;\n        if(cancelled_)log.planDrop=1;",
    )
    d = change(
        d,
        "} else if(e.plan.stage || !planner.adopt(job->planner))",
        """} else if((log.mismatch=planner.mismatch(job->planner,x,job->x,travel_)) ||
                  e.plan.stage || !planner.adopt(job->planner))""",
    )
    (out / "guarded.hpp").write_bytes(d.encode())
    patch("control.hpp", ",planLead,raw_h", ",planLead,wallMs,mismatch,raw_h")
    patch(
        "control.hpp",
        " << e.planLead;",
        " << e.planLead << ',' << e.wallMs << ',' << e.mismatch;",
    )


if __name__ == "__main__":
    generate(Path(sys.argv[1]))
