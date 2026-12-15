"""Race two independent bounded mailboxes; admission never waits on the alternate."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.confluence_rt.overlay import generate  # noqa: E402
from tools.pact_rt.overlay import change  # noqa: E402


def build(out):
    generate(out, True)
    f = out / "guarded.hpp"
    s = f.read_text()
    for a, b in [
        (
            "if(!trace.evaluatePair){",
            "if(!trace.evaluatePair || strategy==M::worker || strategy==M::joint){",
        ),
        (
            "pulse::Mailbox<PlanJob> box_;",
            "pulse::Mailbox<PlanJob> box_,secondary_;bool racing_{},orphan_{};",
        ),
        (
            "box_.start([model]{pact::robot.clone(model);});",
            """box_.start([model]{pact::robot.clone(model);});
            if(strategy==confluence::Mode::worker)
                secondary_.start([model]{pact::robot.clone(model);});""",
        ),
        (
            "struct DispatchLog { Audit audit{};",
            "struct DispatchLog { Audit audit{}; int raced{},ready{};double alternateUs{};",
        ),
        (
            "const int hit=e.applied_hit;",
            """// A late result belongs to the previous request. Never let a reader
        // observe its data after release, or let it enter a subsequent comparison.
        if(orphan_ && secondary_.read()){secondary_.release();orphan_=false;}
        const int hit=e.applied_hit;""",
        ),
        (
            "            box_.post(live);",
            """            // Both slots are copied before either thread uses the cached state.
            racing_=job.trace.evaluatePair && !orphan_ &&
                (strategy==confluence::Mode::worker || strategy==confluence::Mode::joint);
            if(racing_){
                auto* alt=secondary_.writable();
                *alt=job;alt->lag=job.trace.fixedBus+3;
                secondary_.post(live);
            }
            box_.post(live);""",
        ),
        (
            "log.audit=job->audit;log.planAge=ms;",
            """log.audit=job->audit;
        const auto* primary=job;
        const auto* alt=racing_ ? secondary_.read():nullptr;
        log.raced=racing_;log.ready=alt!=nullptr;
        if(alt){
            log.alternateUs=live?alt->micros:0.;
            log.audit.evaluated=true;
            log.audit.reference=primary->trace.projection;
            log.audit.alternate=alt->trace.projection;
            log.audit.reference.valid&=primary->result.stage && !primary->result.rejected;
            log.audit.alternate.valid&=alt->result.stage && !alt->result.rejected;
            log.audit.decision=confluence::compare(log.audit.reference,log.audit.alternate,primary->trace.echo,false);
            if(log.audit.decision.accept){job=alt;log.audit.advance=3;}
        }
        log.planAge=ms;""",
        ),
        ("if(live)log.solveUs=job->micros;", "if(live)log.solveUs=primary->micros;"),
        (
            "box_.release();pending_=false;",
            """if(alt)secondary_.release();
        else if(racing_)orphan_=true;
        racing_=false;box_.release();pending_=false;""",
        ),
    ]:
        s = change(s, a, b)
    f.write_bytes(s.encode())
    f = out / "control.hpp"
    s = change(
        f.read_text(), ",cfActive,cfLead", ",raced,ready,alternateUs,cfActive,cfLead"
    )
    s = change(
        s,
        " << e.audit.evaluated",
        " << e.raced << ',' << e.ready << ',' << e.alternateUs << ',' << e.audit.evaluated",
    )
    f.write_bytes(s.encode())


if __name__ == "__main__":
    build(Path(sys.argv[1]))
