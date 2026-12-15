"""Add a delayed installation history to an isolated Pulse guard build."""

from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent))
from tools.pact_rt.overlay import change  # noqa: E402

ARMS = ("brtrim", "brgate", "brcap", "bridge", "brmix", "brdrive", "brworker")
FIELDS = "ackLo ackHi ackHolds ackRecent ackLast useFeedback useAlternate activeAlternate".split()


def generate(out):
    def patch(name, *changes):
        f = out / name
        src = f.read_text()
        for before, after in changes:
            src = change(src, before, after)
        f.write_bytes(src.encode())

    start = 'opt.response.starts_with("worker")'
    patch(
        "main.cpp",
        (
            start,
            " || ".join([f'opt.response.starts_with("{a}@")' for a in ARMS] + [start]),
        ),
    )
    patch(
        "guarded.hpp",
        (
            '#include "../pulse_rt/link.hpp"',
            '''#include "../pulse_rt/link.hpp"
#include "../bridge_rt/return.hpp"
#include "../bridge_drive/link.hpp"''',
        ),
        (
            "int mismatch{};",
            "int mismatch{}; int " + ",".join(k + "{}" for k in FIELDS) + ";",
        ),
        ('return s=="worker"', 'return s=="brworker" || s=="worker"'),
        (
            "const bool live,enabled,feedback;",
            """bridge::History history{};
    bridge::Choice request{};
    const bridge::Mode mode;
    const bool live,enabled,nominal;
    bool feedback{},alternate{};""",
        ),
        ("live(async(s)),", "mode(bridge::mode(s)),live(async(s)),"),
        ("enabled(live ||", "enabled(mode!=bridge::Mode::base || live ||"),
        ('feedback(s=="worker"', 'nominal(mode!=bridge::Mode::base || s=="worker"'),
        (
            "cancelled_=pending_;",
            "cancelled_=pending_;history.reset();feedback=alternate=false;",
        ),
        (
            "log.feedbackOn=feedback;",
            "log.feedbackOn=feedback;log.activeAlternate=alternate;",
        ),
        (
            "job.lag=std::min(20.f,e.lag_ms+lead);",
            """const auto historyAtSend=history.read(tick);
            request=bridge::choose(mode,historyAtSend,lead,nominal);
            log.ackLo=historyAtSend.lo;log.ackHi=historyAtSend.hi;
            log.ackHolds=historyAtSend.holds;log.ackRecent=historyAtSend.recent;
            log.ackLast=historyAtSend.last;log.useFeedback=request.feedback;
            log.useAlternate=request.alternate;
            job.lag=std::min(20.f,e.lag_ms+request.lead);""",
        ),
        (
            "log.planAdmit=1;",
            """feedback=request.feedback;alternate=request.alternate;
            log.feedbackOn=feedback;log.activeAlternate=alternate;
            log.planAdmit=1;""",
        ),
    )
    patch(
        "control_reach.hpp",
        (
            "    explicit Control(",
            """    void acknowledge(uint64_t tick,uint64_t seq,int age) noexcept {
        dispatch_.history.receive(tick,seq,age);
    }
    explicit Control(""",
        ),
        (
            "        const auto next=dispatch_.feedback?",
            """        if(!shaped){feedbackTx_.reset();newSender_.reset();}
        const auto next=dispatch_.feedback?""",
        ),
    )
    patch(
        "control.hpp",
        (
            "pulse::Receiver sensed_;",
            "pulse::Receiver sensed_;bridge::Receiver upgraded_;",
        ),
        ("reflex_.reset();current_", "reflex_.reset();upgraded_.reset();current_"),
        ("feedback{};", "feedback{},alternate{};"),
        ("bool(e.feedbackOn)};", "bool(e.feedbackOn),bool(e.activeAlternate)};"),
        (
            "if(!active){current_",
            """reflex_.acknowledge(now/2000,seq,age);
        if(!active){upgraded_.reset();current_""",
        ),
        (
            "if(active && p.feedback)sensed_",
            """if(active && p.alternate)upgraded_.observe(s.q,s.dq,original.q_des);
        if(active && p.feedback && !p.alternate)sensed_""",
        ),
        (
            "const auto next=p.feedback?",
            """const auto next=p.alternate?upgraded_.step(p.bias,ff,p.side,p.elapsed,p.rise,age,fresh,active):p.feedback?""",
        ),
        (
            "if(p.feedback)sensed_.commit",
            "if(p.alternate)upgraded_.commit(actual);else if(p.feedback)sensed_.commit",
        ),
        (",mismatch,raw_h", ",mismatch," + ",".join(FIELDS) + ",raw_h"),
        (
            " << e.mismatch;",
            " << e.mismatch" + "".join(" << ',' << e." + k for k in FIELDS) + ";",
        ),
    )


if __name__ == "__main__":
    generate(Path(sys.argv[1]))
