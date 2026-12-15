"""Generate an isolated Confluence binary from the unchanged Bridge build."""

from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent))
from tools.pact_rt.overlay import change  # noqa: E402

MODES = "cfbase cfzero cfhalf cfnom cfjoint cfworker".split()
SHARED = "valid edge support height tilt duty rise".split()
TRIAL = "clearance rms capture wrench work peak delta".split()
AUDIT = {
    "cfActive": "evaluated",
    "cfLead": "advance",
    "cfSignature": "signature",
    "cfMean": "decision.average",
    "cfWorst": "decision.worst",
    "cfLoss": "decision.clearLoss",
    "cfWrench": "decision.supportLoss",
    "cfAccept": "decision.accept",
}
for prefix in ("reference", "alternate"):
    for name in SHARED:
        AUDIT[prefix + name] = prefix + "." + name
    for j in range(3):
        for name in TRIAL:
            AUDIT[prefix + str(j) + name] = f"{prefix}.trial[{j}].{name}"


def generate(out, drive=False):
    def patch(file, *edits):
        f = out / file
        s = f.read_text()
        for mark, expr in edits:
            s = change(s, mark, expr)
        f.write_bytes(s.encode())

    mark = 'opt.response.starts_with("brtrim@")'
    modes = MODES + (["cfdrive", "cfboth"] if drive else [])
    patch(
        "main.cpp",
        (
            mark,
            " || ".join([f'opt.response.starts_with("{v}@")' for v in modes] + [mark]),
        ),
    )
    patch(
        "anchor_plan.hpp",
        (
            "namespace reach {",
            '#include "../confluence_rt/joint.hpp"\nnamespace reach {',
        ),
        (
            "int installOn{},",
            """bridge::Estimate echo{};confluence::Projection projection{};
    bool evaluatePair{};float fixedBus{};
    int installOn{},""",
        ),
        (
            "    if(tr.variant){",
            (HERE / "project.inc").read_text() + "\n    if(tr.variant){",
        ),
    )
    patch(
        "guarded.hpp",
        (
            "struct PlanJob {",
            """struct Audit {
    confluence::Projection reference{},alternate{};
    confluence::Decision decision{};
    int advance{6};bool evaluated{};uint32_t signature{};
};
struct PlanJob {
    confluence::Mode strategy{};
    Audit audit{};""",
        ),
        (
            "void solve() noexcept {\n        const auto start=Clock::now();",
            "void solveOne() noexcept {",
        ),
        (
            "        micros=std::chrono",
            """    }
    void solve() noexcept {
        using M=confluence::Mode;
        const auto start=Clock::now();
        audit={};
        if(!trace.evaluatePair){
            solveOne();
        } else {
            PlanJob other=*this;
            solveOne();
            const int test=strategy==M::zero?0:3;
            other.lag=trace.fixedBus+test;
            other.solveOne();
            audit.evaluated=true;
            audit.reference=trace.projection;
            audit.alternate=other.trace.projection;
            audit.reference.valid&=result.stage && !result.rejected;
            audit.alternate.valid&=other.result.stage && !other.result.rejected;
            audit.decision=confluence::compare(audit.reference,audit.alternate,trace.echo,strategy==M::nominal);
            const bool forced=strategy==M::zero || strategy==M::half;
            const bool use=forced || (strategy!=M::reference && strategy!=M::drive && audit.decision.accept);
            if(use){
                audit.advance=test;
                planner=other.planner;result=other.result;trace=other.trace;lip=other.lip;
            }
        }
        // Diagnostic only. No route name, clock, seed or future contact signal.
        uint32_t hash=2166136261u;
        for(float f:x)hash=(hash^std::bit_cast<uint32_t>(f))*16777619u;
        for(float f:q)hash=(hash^std::bit_cast<uint32_t>(f))*16777619u;
        audit.signature=hash;
        micros=std::chrono""",
        ),
        ("struct DispatchLog {", "struct DispatchLog { Audit audit{};"),
        (
            "const bridge::Mode mode;",
            "const confluence::Mode strategy;bool first{true}; const bridge::Mode mode;",
        ),
        ('return s=="brworker"', 'return s=="cfworker" || s=="brworker"'),
        (
            "mode(bridge::mode(s))",
            "strategy(confluence::mode(s)),mode(strategy==confluence::Mode::off?bridge::mode(s):bridge::Mode::trim)",
        ),
        ("history.reset();", "history.reset();first=true;"),
        (
            "            request=bridge::choose(mode,historyAtSend,lead,nominal);",
            """            job.strategy=strategy;
            job.trace.echo=historyAtSend;job.trace.fixedBus=e.lag_ms;
            job.trace.evaluatePair=strategy!=confluence::Mode::off && first &&
                e.lag_ms<=14 && confluence::active(historyAtSend);
            first=false;
            if(strategy==confluence::Mode::off)request=bridge::choose(mode,historyAtSend,lead,nominal);
            else if(!historyAtSend.valid())request={};
            else request={6,true,strategy==confluence::Mode::drive || strategy==confluence::Mode::both};""",
        ),
        ("log.planAge=ms;", "log.audit=job->audit;log.planAge=ms;"),
    )
    edits = [
        (",activeAlternate,raw_h", ",activeAlternate," + ",".join(AUDIT) + ",raw_h"),
        (
            " << e.activeAlternate;",
            " << e.activeAlternate"
            + "".join(" << ',' << e.audit." + v for v in AUDIT.values())
            + ";",
        ),
    ]
    if drive:
        edits.extend(
            [
                ("bridge::Receiver upgraded_;", "confluence::Receiver upgraded_;"),
                (
                    '#include "control_reach.hpp"',
                    '#include "control_reach.hpp"\n#include "../confluence_drive/link.hpp"',
                ),
            ]
        )
    patch("control.hpp", *edits)


if __name__ == "__main__":
    generate(Path(sys.argv[1]), len(sys.argv) > 2)
